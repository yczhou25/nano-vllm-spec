"""paged_attention, the Triton kernel for decode steps whose sequences have different numbers of
query rows, against a float64 reference that gathers each sequence's keys through its block table.
Without a GPU it runs in Triton's interpreter, so the sizes stay small: head_dim 16 and key tiles of
16 (tl.dot's smallest), pages of 8 so a key tile spans pages, a few sequences."""
import math

import pytest
import torch

from nanovllm.layers.paged_attention import num_splits_for, paged_attention

pytest.importorskip("triton")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HEAD_DIM, PAGE, BLOCK_N = 16, 8, 16


def make_case(q_lens, context_lens, num_heads, num_kv_heads, dtype=torch.float32, seed=0, padding_rows=0):
    """Packed query rows (plus padding_rows at the end), a KV cache whose blocks are handed out
    shuffled, and block tables wider than any sequence needs."""
    generator = torch.Generator().manual_seed(seed)
    blocks_per_seq = [math.ceil(c / PAGE) for c in context_lens]
    max_blocks = max(blocks_per_seq) + 2
    num_blocks = sum(blocks_per_seq) + 3
    order = torch.randperm(num_blocks, generator=generator)
    block_tables = torch.full((len(context_lens), max_blocks), -1, dtype=torch.int32)
    taken = 0
    for i, n in enumerate(blocks_per_seq):
        block_tables[i, :n] = order[taken:taken + n]
        taken += n
    k_cache = torch.randn(num_blocks, PAGE, num_kv_heads, HEAD_DIM, generator=generator)
    v_cache = torch.randn(num_blocks, PAGE, num_kv_heads, HEAD_DIM, generator=generator)
    rows = sum(q_lens) + padding_rows
    q = torch.randn(rows, num_heads, HEAD_DIM, generator=generator)
    cu_seqlens_q = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    tensors = (q.to(dtype), k_cache.to(dtype), v_cache.to(dtype), block_tables, torch.tensor(context_lens, dtype=torch.int32), cu_seqlens_q)
    return [t.to(DEVICE) for t in tensors]


def reference(q, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q, scale):
    """float64 causal attention, sequence by sequence; rows of no sequence stay zero."""
    q, k_cache, v_cache = (t.double().cpu() for t in (q, k_cache, v_cache))
    block_tables, context_lens, cu_seqlens_q = (t.long().cpu() for t in (block_tables, context_lens, cu_seqlens_q))
    group = q.size(1) // k_cache.size(2)
    out = torch.zeros_like(q)
    for i, context_len in enumerate(context_lens.tolist()):
        start, end = cu_seqlens_q[i].item(), cu_seqlens_q[i + 1].item()
        if start == end:
            continue
        positions = torch.arange(context_len)
        slots = block_tables[i, positions // PAGE], positions % PAGE
        keys = k_cache[slots].repeat_interleave(group, dim=1)       # (context, heads, dim)
        values = v_cache[slots].repeat_interleave(group, dim=1)
        rows = q[start:end]
        scores = torch.einsum("rhd,khd->hrk", rows, keys) * scale
        row_positions = context_len - (end - start) + torch.arange(end - start)
        scores.masked_fill_(positions[None, None, :] > row_positions[None, :, None], float("-inf"))
        out[start:end] = torch.einsum("hrk,khd->rhd", scores.softmax(dim=-1), values)
    return out


CASES = {
    # q_lens, context_lens: one query row each (plain decode), contexts not multiples of the page or the tile
    "decode": ([1, 1, 1], [5, 37, 16]),
    # per-sequence k: 1 + k_i rows, one sequence with none this step, the longest at max_query_rows
    "ragged": ([3, 1, 0, 4, 2], [9, 40, 23, 4, 33]),
    # a sequence whose context is just its query rows (the first row sees one key)
    "only query rows": ([4, 2], [4, 50]),
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("num_heads, num_kv_heads", [(2, 2), (4, 2), (3, 1)])
@pytest.mark.parametrize("num_splits", [1, 3])
def test_matches_the_float64_reference(case, num_heads, num_kv_heads, num_splits):
    q_lens, context_lens = CASES[case]
    tensors = make_case(q_lens, context_lens, num_heads, num_kv_heads, seed=len(q_lens) * 10 + num_heads, padding_rows=3)
    scale = HEAD_DIM ** -0.5
    out = paged_attention(*tensors, scale=scale, max_query_rows=4, num_splits=num_splits, block_n=BLOCK_N)
    expected = reference(*tensors, scale)
    assert out.shape == tensors[0].shape and out.dtype == torch.float32
    torch.testing.assert_close(out.double().cpu(), expected, rtol=1e-4, atol=1e-5)
    assert (out[sum(q_lens):] == 0).all()    # padding rows untouched


def test_padding_rows_keep_the_values_of_out():
    tensors = make_case([2, 1], [12, 20], 2, 2, padding_rows=2)
    out = torch.full_like(tensors[0], 7.0)
    result = paged_attention(*tensors, scale=0.3, max_query_rows=2, block_n=BLOCK_N, out=out)
    assert result is out
    assert (out[3:] == 7.0).all() and not (out[:3] == 7.0).any()


@pytest.mark.parametrize("num_splits", [1, 2, 5])
def test_bf16_matches_within_its_precision(num_splits):
    # More splits than the short context has key tiles: the empty splits must not count.
    tensors = make_case([2, 3, 1], [70, 19, 3], 4, 2, dtype=torch.bfloat16, seed=5)
    out = paged_attention(*tensors, scale=0.25, max_query_rows=3, num_splits=num_splits, block_n=BLOCK_N)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.double().cpu(), reference(*tensors, 0.25), rtol=2e-2, atol=2e-2)


def test_splits_agree_with_one_pass():
    tensors = make_case([1, 2, 4], [100, 64, 81], 4, 4, seed=7)
    one = paged_attention(*tensors, scale=0.2, max_query_rows=4, num_splits=1, block_n=BLOCK_N)
    for num_splits in (2, 4):
        torch.testing.assert_close(paged_attention(*tensors, scale=0.2, max_query_rows=4, num_splits=num_splits, block_n=BLOCK_N), one, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("num_splits", [1, 2])
def test_query_and_output_are_read_and_written_through_their_strides(num_splits):
    # q as a slice of a fused qkv projection, out as a slice of a wider buffer: rows further apart
    # than heads * head_dim, and not the same distance apart in the two.
    q, *rest = make_case([2, 1], [15, 30], 2, 1, seed=9)
    fused = torch.randn(q.size(0), 3 * q.size(1), HEAD_DIM, device=DEVICE)
    fused[:, :2] = q
    buffer = torch.full((q.size(0), 2 * q.size(1), HEAD_DIM), 5.0, device=DEVICE)
    out = buffer[:, 1:3]
    assert not fused[:, :2].is_contiguous() and not out.is_contiguous()
    paged_attention(fused[:, :2], *rest, scale=0.25, max_query_rows=2, num_splits=num_splits, block_n=BLOCK_N, out=out)
    torch.testing.assert_close(out.double().cpu(), reference(q, *rest, 0.25), rtol=1e-4, atol=1e-5)
    assert (buffer[:, [0, 3]] == 5.0).all()


def test_num_splits_fills_the_gpu_only_when_the_batch_does_not():
    assert num_splits_for(1, 8, 4096) == 8       # 8 programs -> 8 splits, 64 programs
    assert num_splits_for(4, 8, 4096) == 2       # 32 programs -> 2 splits
    assert num_splits_for(8, 8, 4096) == 1       # 64 programs already (A40: 3 splits cost 19% more)
    assert num_splits_for(32, 8, 4096) == 1      # 256 programs
    assert num_splits_for(1, 8, 300) == 1        # one key tile per split would cost more than it gives
    assert num_splits_for(2, 8, 1024) == 4       # capped by the context: 4 tiles per split
