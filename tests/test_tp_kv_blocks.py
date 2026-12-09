"""With tensor parallelism every rank sizes its KV cache from its own GPU's free memory, but the
scheduler hands out block ids by rank 0's count, to every rank. ModelRunner.allocate_kv_cache makes
the ranks agree on the smallest count first (upstream nano-vllm issue #312: a rank with less free
memory got block ids past the end of its cache). Each rank runs in its own spawned process, over a
gloo process group, with its GPU's memory figures made up."""
import multiprocessing as mp
import queue
import socket
import types

import pytest
import torch

import cpu_shims  # noqa: F401  (before nanovllm, also in the spawned workers)
from engine_sim import make_runner

GiB = 2**30
HF_CONFIG = types.SimpleNamespace(num_key_value_heads=8, num_hidden_layers=4, head_dim=128, hidden_size=1024, num_attention_heads=16, dtype=torch.bfloat16)
DRAFT_HF_CONFIG = types.SimpleNamespace(num_key_value_heads=8, num_hidden_layers=2, head_dim=64, hidden_size=512, num_attention_heads=8, dtype=torch.bfloat16)


def _rank(rank, world_size, port, free_gib, peak_gib, draft_model, results):
    import torch.distributed as dist
    dist.init_process_group("gloo", f"tcp://127.0.0.1:{port}", world_size=world_size, rank=rank)
    try:
        runner = make_runner(16, world_size=world_size, rank=rank)
        runner.config = types.SimpleNamespace(hf_config=HF_CONFIG, draft_hf_config=DRAFT_HF_CONFIG, gpu_memory_utilization=0.9, num_kvcache_blocks=None)
        runner.model = "target"
        runner.draft_model = "draft" if draft_model else None
        total = 48 * GiB
        torch.cuda.mem_get_info = lambda: (int(free_gib[rank] * GiB), total)
        torch.cuda.memory_stats = lambda: {"allocated_bytes.all.peak": int(peak_gib[rank] * GiB), "allocated_bytes.all.current": 16 * GiB}
        bound = []
        runner.bind_kv_cache = lambda model, hf_config, num_blocks: bound.append((model, num_blocks))
        try:
            runner.allocate_kv_cache()
            results.put((rank, runner.config.num_kvcache_blocks, bound))
        except AssertionError as e:
            results.put((rank, "error", str(e)))
    finally:
        dist.destroy_process_group()


def allocate(free_gib, peak_gib, draft_model=False):
    """Runs allocate_kv_cache on len(free_gib) ranks; returns each rank's (count, bound caches) or error."""
    world_size = len(free_gib)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    workers = [ctx.Process(target=_rank, args=(rank, world_size, port, free_gib, peak_gib, draft_model, results)) for rank in range(world_size)]
    for worker in workers:
        worker.start()
    try:
        out = {}
        for _ in range(world_size):
            try:
                rank, *rest = results.get(timeout=60)
            except queue.Empty:
                pytest.fail(f"ranks {sorted(set(range(world_size)) - set(out))} never finished allocate_kv_cache (waiting for the others?)")
            out[rank] = tuple(rest)
        return [out[rank] for rank in range(world_size)]
    finally:
        for worker in workers:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()


def blocks(free_gib, peak_gib, block_bytes):
    # A single rank's count: 90% of 48 GiB, less what the GPU has in use and the warmup's peak above
    # what this process still holds (16 GiB).
    return int(0.9 * 48 * GiB - (48 - free_gib) * GiB - (peak_gib - 16) * GiB) // block_bytes


def block_bytes(world_size, draft_model=False):
    # K and V, every layer, 16 tokens a block, this rank's share of the KV heads, bf16.
    target = 2 * 4 * 16 * (8 // world_size) * 128 * 2
    return target + (2 * 2 * 16 * (8 // world_size) * 64 * 2 if draft_model else 0)


def test_every_rank_takes_the_smallest_count():
    # Rank 1 shares its GPU with another process (6 GiB less free), rank 2 peaked higher in its warmup.
    free, peak = [30, 24, 30], [18, 18, 21]
    expected = min(blocks(f, p, block_bytes(3)) for f, p in zip(free, peak))
    assert blocks(30, 18, block_bytes(3)) > expected    # rank 0 alone would hand out more
    assert allocate(free, peak) == [(expected, [("target", expected)])] * 3


def test_the_draft_cache_takes_the_same_count():
    free, peak = [20, 31], [17, 17]
    expected = min(blocks(f, p, block_bytes(2, draft_model=True)) for f, p in zip(free, peak))
    assert allocate(free, peak, draft_model=True) == [(expected, [("target", expected), ("draft", expected)])] * 2


def test_a_rank_without_room_fails_every_rank():
    # Rank 1's GPU is nearly full: it has no room for a cache, and rank 0, which has, must not wait for it.
    out = allocate([30, 4], [18, 18])
    assert [o[0] for o in out] == ["error", "error"]
    assert "another rank" in out[0][1] and "this rank" in out[1][1]
    # Room for less than one block (0.8 bytes over the budget's floor) is no room either.
    out = allocate([30, 8], [18, 19.2])
    assert [o[0] for o in out] == ["error", "error"]
    assert "another rank" in out[0][1] and "this rank" in out[1][1]
