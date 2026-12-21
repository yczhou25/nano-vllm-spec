"""Time one layer's decode attention three ways on random KV caches, per batch size, context length
and query-row layout: flash_attn_with_kvcache on rows padded to the longest sequence (the "pad"
ragged mode, and the uniform decode path), flash_attn_varlen_func on the packed rows (the "varlen"
ragged mode, run without CUDA graphs), and paged_attention (nanovllm/layers/paged_attention.py) on
the packed rows, in one pass and in splits, eager and replayed from a CUDA graph. Prints
microseconds per call (CUDA events) and the largest difference of each output from the varlen one
on the rows that exist.

    python bench_attention.py --batch-sizes 1 8 32 --contexts 1024 4096 --k 4

Layouts: "decode" (one row per sequence), "uniform" (1 + k rows each), "ragged" (1 + k_i rows,
k_i drawn from 0..k). Contexts are drawn per sequence from [context - page, context], so blocks
end at different slots. The heads default to Qwen3-8B's (32 query, 8 KV, 128 wide); --heads 16
gives Qwen3-0.6B's.
"""
import argparse

import torch
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

from nanovllm.layers.paged_attention import num_splits_for, paged_attention


def microseconds(fn, iters: int = 100) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000


def graphed(fn):
    """fn captured in a CUDA graph (after a warmup that compiles its kernels); returns the replay."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay


def make_batch(batch_size, context, q_lens, num_heads, num_kv_heads, head_dim, page, dtype, generator):
    context_lens = context - torch.randint(0, page, (batch_size,), generator=generator)
    context_lens = torch.maximum(context_lens, torch.tensor(q_lens))
    blocks_per_seq = (context_lens + page - 1) // page
    num_blocks = int(blocks_per_seq.sum()) + 4
    max_blocks = int(blocks_per_seq.max())
    order = torch.randperm(num_blocks, generator=generator)
    block_tables = torch.zeros(batch_size, max_blocks, dtype=torch.int32)
    taken = 0
    for i, n in enumerate(blocks_per_seq.tolist()):
        block_tables[i, :n] = order[taken:taken + n]
        taken += n
    k_cache = torch.randn(num_blocks, page, num_kv_heads, head_dim, generator=generator).to(dtype)
    v_cache = torch.randn(num_blocks, page, num_kv_heads, head_dim, generator=generator).to(dtype)
    q = torch.randn(sum(q_lens), num_heads, head_dim, generator=generator).to(dtype)
    cu_seqlens_q = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    cu_seqlens_k = torch.cat([torch.zeros(1, dtype=torch.int32), context_lens.cumsum(0).to(torch.int32)])
    tensors = q, k_cache, v_cache, block_tables, context_lens.to(torch.int32), cu_seqlens_q, cu_seqlens_k
    return [t.cuda() for t in tensors]


def padded(q, q_lens, max_q):
    """Packed rows -> (sequences, max_q, heads, dim), each sequence's rows last (the positions the
    padded rows would have taken are earlier ones: the pad path's cost, not its outputs)."""
    out = torch.zeros(len(q_lens), max_q, *q.shape[1:], device=q.device, dtype=q.dtype)
    start = 0
    for i, n in enumerate(q_lens):
        out[i, max_q - n:] = q[start:start + n]
        start += n
    return out


def unpadded(o, q_lens, max_q):
    return torch.cat([o[i, max_q - n:] for i, n in enumerate(q_lens)])


def run_case(batch_size, context, layout, args, dtype, generator):
    k = args.k
    if layout == "decode":
        q_lens = [1] * batch_size
    elif layout == "uniform":
        q_lens = [k + 1] * batch_size
    else:
        q_lens = (1 + torch.randint(0, k + 1, (batch_size,), generator=generator)).tolist()
    max_q, rows = max(q_lens), sum(q_lens)
    q, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q, cu_seqlens_k = make_batch(
        batch_size, context, q_lens, args.heads, args.kv_heads, args.head_dim, args.page, dtype, generator)
    scale = args.head_dim ** -0.5
    max_context = int(context_lens.max())
    varlen = lambda: flash_attn_varlen_func(q, k_cache, v_cache, max_seqlen_q=max_q, cu_seqlens_q=cu_seqlens_q, max_seqlen_k=max_context,
                                            cu_seqlens_k=cu_seqlens_k, softmax_scale=scale, causal=True, block_table=block_tables)
    q_padded = padded(q, q_lens, max_q)
    # The pad path attends from every padded row; its sequences' contexts end at their last row.
    pad = lambda: flash_attn_with_kvcache(q_padded, k_cache, v_cache, cache_seqlens=context_lens, block_table=block_tables,
                                          softmax_scale=scale, causal=True)
    # Our rows padded to the bucket a CUDA graph would be captured for (batch * (1 + k) rows).
    bucket = batch_size * (k + 1)
    q_bucket = torch.zeros(bucket, *q.shape[1:], device=q.device, dtype=q.dtype)
    q_bucket[:rows] = q
    out = torch.zeros_like(q_bucket)
    splits = num_splits_for(batch_size, args.kv_heads, max_context)
    ours = {"paged_attention 1 split": lambda: paged_attention(q_bucket, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q, scale, k + 1, out=out)}
    if splits > 1:
        ours[f"paged_attention {splits} splits"] = lambda: paged_attention(q_bucket, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q, scale, k + 1,
                                                                           num_splits=splits, out=out)
    reference = varlen().float()
    results = [("flash varlen (packed, eager)", microseconds(varlen), 0.0)]
    pad_out = unpadded(pad(), q_lens, max_q).float()
    results.append((f"flash kvcache (padded to {max_q} rows)", microseconds(pad), (pad_out - reference).abs().max().item()))
    results.append(("flash kvcache, graph", microseconds(graphed(pad)), float("nan")))
    for name, fn in ours.items():
        out.zero_()
        fn()
        error = (out[:rows].float() - reference).abs().max().item()
        results.append((name, microseconds(fn), error))
        results.append((name + ", graph", microseconds(graphed(fn)), float("nan")))
    for name, us, error in results:
        print(f"{batch_size:>4} {context:>6} {layout:<8} {rows:>5} {name:<40} {us:>8.1f} {error:>10.2e}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096])
    parser.add_argument("--layouts", nargs="+", default=["decode", "uniform", "ragged"])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page", type=int, default=256)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(0)
    print(f"heads {args.heads}/{args.kv_heads} x {args.head_dim}, page {args.page}, k {args.k}, {args.dtype}")
    print(f"{'bs':>4} {'ctx':>6} {'layout':<8} {'rows':>5} {'path':<40} {'us/call':>8} {'max|diff|':>10}")
    with torch.inference_mode():
        for batch_size in args.batch_sizes:
            for context in args.contexts:
                for layout in args.layouts:
                    run_case(batch_size, context, layout, args, getattr(torch, args.dtype), generator)


if __name__ == "__main__":
    main()
