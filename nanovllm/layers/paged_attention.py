"""Paged attention for decode steps whose sequences have different numbers of query rows.

A decode step with per-sequence k (speculative_per_sequence) gives sequence i 1 + k_i query rows.
flash_attn_with_kvcache takes one query length for the whole batch, so the model runner either
pads every sequence to the longest (the "pad" ragged mode: the padded rows go through every layer)
or packs the rows and calls flash_attn_varlen_func (the "varlen" mode), whose launch depends on
the batch's lengths and so runs without CUDA graphs. A40 jobs 233573 / 233732 / 234187: per-sequence
k won nowhere against the batch-wide k, and the two layouts' costs were why.

This kernel reads the rows of each sequence from a packed (rows, heads, head_dim) query tensor
through cu_seqlens_q, the KV cache through the block tables, and writes the packed output; every
size it depends on is a tensor or a constant, so the same launch serves any mix of lengths up to
max_query_rows per sequence and the packed rows can be padded to a bucket and captured in a graph.

One program per (sequence, KV head, split of the keys): the query rows of the sequence for every
query head that shares the KV head (GQA), up to max_query_rows * group rows, attend to their keys
with an online softmax, so each key tile is read once for all of them. Row j of a sequence with q
query rows and a context of c tokens (its query rows included, as their KV is written before the
attention) sits at position c - q + j and sees keys 0..c - q + j. With more than one split (long
contexts at small batches, where sequences * KV heads programs leave the GPU idle: flash-decoding)
each split keeps its running max, sum and output, and a second kernel combines them; with one, the
first kernel writes the output itself."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:    # CPU-only install
    triton = None


if triton is not None:

    @triton.jit
    def _paged_attention_kernel(q_ptr, k_cache_ptr, v_cache_ptr, block_tables_ptr, context_lens_ptr, cu_seqlens_q_ptr, out_ptr,
                                max_ptr, sum_ptr, acc_ptr, scale, block_table_stride, num_splits,
                                q_stride_row, q_stride_head, out_stride_row, out_stride_head, cache_stride_block, cache_stride_slot, cache_stride_head,
                                NUM_KV_HEADS: tl.constexpr, GROUP: tl.constexpr, HEAD_DIM: tl.constexpr, PAGE: tl.constexpr,
                                QUERY_ROWS: tl.constexpr, M: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT: tl.constexpr):
        """Program (sequence, KV head, split): the M = (query rows x group) padded rows of this
        sequence and KV head against the split's keys. Writes the output (SPLIT false) or the
        split's running max, sum and unnormalized output (SPLIT true)."""
        seq = tl.program_id(0)
        kv_head = tl.program_id(1)
        split = tl.program_id(2)
        q_start = tl.load(cu_seqlens_q_ptr + seq)
        q_len = tl.load(cu_seqlens_q_ptr + seq + 1) - q_start
        context_len = tl.load(context_lens_ptr + seq)
        rows = tl.arange(0, M)
        query_row = rows // GROUP
        head = kv_head * GROUP + rows % GROUP
        valid = (query_row < q_len) & (rows < QUERY_ROWS * GROUP)
        position = context_len - q_len + query_row    # the row sees keys 0..position
        dims = tl.arange(0, HEAD_DIM)
        q_offsets = (q_start + query_row).to(tl.int64)[:, None] * q_stride_row + head[:, None] * q_stride_head + dims[None, :]
        q = tl.load(q_ptr + q_offsets, mask=valid[:, None], other=0.0)
        # This split's keys: the context in num_splits chunks of whole key tiles.
        per_split = tl.cdiv(tl.cdiv(context_len, num_splits), BLOCK_N) * BLOCK_N
        lo = split * per_split
        hi = tl.minimum(lo + per_split, context_len)
        running_max = tl.full([M], float("-inf"), tl.float32)
        running_sum = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, HEAD_DIM], tl.float32)
        for start in range(lo, hi, BLOCK_N):
            keys = start + tl.arange(0, BLOCK_N)
            in_range = keys < hi
            block = tl.load(block_tables_ptr + seq * block_table_stride + keys // PAGE, mask=in_range, other=0)
            kv_offsets = block.to(tl.int64) * cache_stride_block + (keys % PAGE) * cache_stride_slot + kv_head * cache_stride_head
            k = tl.load(k_cache_ptr + kv_offsets[:, None] + dims[None, :], mask=in_range[:, None], other=0.0)
            v = tl.load(v_cache_ptr + kv_offsets[:, None] + dims[None, :], mask=in_range[:, None], other=0.0)
            scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale    # ieee: float32 inputs without TF32; bf16 ignores it
            scores = tl.where(valid[:, None] & in_range[None, :] & (keys[None, :] <= position[:, None]), scores, float("-inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=1))
            safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)    # a row with no key yet: exp(-inf) = 0, not nan
            p = tl.exp(scores - safe_max[:, None])
            alpha = tl.exp(running_max - safe_max)
            running_sum = running_sum * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            running_max = new_max
        if SPLIT:
            partial = ((seq * NUM_KV_HEADS + kv_head) * num_splits + split) * M + rows
            tl.store(max_ptr + partial, running_max)
            tl.store(sum_ptr + partial, running_sum)
            tl.store(acc_ptr + partial.to(tl.int64)[:, None] * HEAD_DIM + dims[None, :], acc)
        else:
            out = acc / tl.where(running_sum > 0, running_sum, 1.0)[:, None]
            out_offsets = (q_start + query_row).to(tl.int64)[:, None] * out_stride_row + head[:, None] * out_stride_head + dims[None, :]
            tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=valid[:, None])

    @triton.jit
    def _paged_attention_combine_kernel(cu_seqlens_q_ptr, out_ptr, max_ptr, sum_ptr, acc_ptr, num_splits, out_stride_row, out_stride_head,
                                        NUM_KV_HEADS: tl.constexpr, GROUP: tl.constexpr, HEAD_DIM: tl.constexpr,
                                        QUERY_ROWS: tl.constexpr, M: tl.constexpr):
        """Program (sequence, KV head): the splits' running max, sum and output, combined."""
        seq = tl.program_id(0)
        kv_head = tl.program_id(1)
        q_start = tl.load(cu_seqlens_q_ptr + seq)
        q_len = tl.load(cu_seqlens_q_ptr + seq + 1) - q_start
        rows = tl.arange(0, M)
        query_row = rows // GROUP
        head = kv_head * GROUP + rows % GROUP
        valid = (query_row < q_len) & (rows < QUERY_ROWS * GROUP)
        dims = tl.arange(0, HEAD_DIM)
        total_max = tl.full([M], float("-inf"), tl.float32)
        total_sum = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, HEAD_DIM], tl.float32)
        for split in range(num_splits):
            partial = ((seq * NUM_KV_HEADS + kv_head) * num_splits + split) * M + rows
            split_max = tl.load(max_ptr + partial)
            new_max = tl.maximum(total_max, split_max)
            safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
            alpha = tl.exp(total_max - safe_max)
            beta = tl.exp(split_max - safe_max)
            total_sum = total_sum * alpha + tl.load(sum_ptr + partial) * beta
            acc = acc * alpha[:, None] + tl.load(acc_ptr + partial.to(tl.int64)[:, None] * HEAD_DIM + dims[None, :]) * beta[:, None]
            total_max = new_max
        out = acc / tl.where(total_sum > 0, total_sum, 1.0)[:, None]
        out_offsets = (q_start + query_row).to(tl.int64)[:, None] * out_stride_row + head[:, None] * out_stride_head + dims[None, :]
        tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=valid[:, None])


def num_splits_for(batch_size: int, num_kv_heads: int, max_context_len: int, block_n: int = 64, programs: int = 64) -> int:
    """Splits of the keys that give about `programs` programs when the batch's sequences and KV
    heads alone give fewer, each split at least a few key tiles long. On the A40 (job 1809659,
    Qwen3-8B's 32/8 heads, bf16) 64 programs already read the cache at the memory's speed: 8
    sequences of 4096 tokens took 203 us in one split (660 GB/s) and 242 us in the 3 splits that
    a target of 168 programs gave (1024 tokens: 54 against 65-68 us); one sequence needs them
    (4096 tokens: 164 us in one split, 47 us in 15, replayed from CUDA graphs)."""
    wanted = -(-programs // (batch_size * num_kv_heads))
    return max(1, min(wanted, max_context_len // (4 * block_n), 16))


def paged_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_tables: torch.Tensor, context_lens: torch.Tensor,
                    cu_seqlens_q: torch.Tensor, scale: float, max_query_rows: int, num_splits: int = 1, block_n: int = 64,
                    out: torch.Tensor | None = None) -> torch.Tensor:
    """Causal attention of packed query rows q (rows, heads, head_dim), sequence i's rows being
    cu_seqlens_q[i]..cu_seqlens_q[i + 1] (at most max_query_rows; none is fine), to the KV cache
    (num_blocks, page, kv_heads, head_dim) through block_tables (sequences, max_blocks), sequence
    i having context_lens[i] tokens, its query rows the last of them. Rows that belong to no
    sequence (padding up to a bucket) keep out's values: zeros when out is not given."""
    _, num_heads, head_dim = q.shape
    _, page, num_kv_heads, _ = k_cache.shape
    batch_size = context_lens.size(0)
    group = num_heads // num_kv_heads
    assert num_heads == group * num_kv_heads and q.stride(-1) == 1 and k_cache.stride(-1) == 1 and k_cache.stride() == v_cache.stride()
    assert block_tables.stride(-1) == 1 and max_query_rows >= 1
    m = max(16, triton.next_power_of_2(max_query_rows * group))    # tl.dot needs 16 rows
    if out is None:
        out = torch.zeros(q.shape, device=q.device, dtype=q.dtype)
    assert out.shape == q.shape and out.stride(-1) == 1
    common = {"NUM_KV_HEADS": num_kv_heads, "GROUP": group, "HEAD_DIM": head_dim, "QUERY_ROWS": max_query_rows, "M": m}
    strides = (q.stride(0), q.stride(1), out.stride(0), out.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2))
    if num_splits == 1:
        _paged_attention_kernel[(batch_size, num_kv_heads, 1)](q, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q, out, out, out, out,
                                                                scale, block_tables.stride(0), 1, *strides, PAGE=page, BLOCK_N=block_n, SPLIT=False, **common)
        return out
    partials = batch_size * num_kv_heads * num_splits * m
    split_max = torch.empty(partials, device=q.device, dtype=torch.float32)
    split_sum = torch.empty(partials, device=q.device, dtype=torch.float32)
    split_acc = torch.empty(partials, head_dim, device=q.device, dtype=torch.float32)
    _paged_attention_kernel[(batch_size, num_kv_heads, num_splits)](q, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q, out,
                                                                     split_max, split_sum, split_acc, scale, block_tables.stride(0), num_splits, *strides,
                                                                     PAGE=page, BLOCK_N=block_n, SPLIT=True, **common)
    _paged_attention_combine_kernel[(batch_size, num_kv_heads)](cu_seqlens_q, out, split_max, split_sum, split_acc, num_splits, out.stride(0), out.stride(1),
                                                                 **common)
    return out
