"""The samplers' Triton kernels compiled for the A40 (sm_86) on the CPU, down to a cubin: Triton's
interpreter, which runs the kernels in the other CPU tests, accepts code the compiler rejects (the
two sides of a branch giving values of different types, an operation the backend lacks), and the
A40 is reached only through the cluster. Triton ships its own ptxas, so no GPU or CUDA install is
needed. The kernels are compiled with the argument types and constants of real launches: the
launches of fused_sample, fused_reject and paged_attention on small inputs (every layout and draft
kind, two models' attention heads) are recorded, not run, and each distinct one compiled, and its
shared memory checked against what an A40 block may use. The interpreter patches triton.language for good
once it has run a kernel, so the compiling runs in a process of its own, without it."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("triton")

SAMPLER_KERNELS = ["_sample_tiles_kernel", "_sample_rows_kernel", "_reject_tiles_kernel", "_reject_accept_kernel", "_residual_tiles_kernel", "_residual_rows_kernel"]
ATTENTION_KERNELS = ["_paged_attention_kernel", "_paged_attention_combine_kernel"]
KERNELS = SAMPLER_KERNELS + ATTENTION_KERNELS
SHARED_MEMORY = 101376    # bytes of shared memory one block may use on sm_86 (99 KB)


def record_launches():
    """(kernel name, kernel, args, kwargs) of every launch fused_sample and fused_reject make on
    Qwen3's vocabulary with their default tiles, bf16 and float logits, one-hot and sampled drafts,
    grid and ragged layouts, and paged_attention makes for Qwen3-8B and Qwen3-0.6B decode steps of
    up to 1 + 4 query rows per sequence, in one pass and in splits, bf16 and float32 (nothing runs, so the inputs only
    need their shapes and types)."""
    import torch

    from nanovllm.layers import paged_attention, sampler

    launches = []

    class Recorded:
        def __init__(self, module, name):
            self.name, self.kernel = name, getattr(module, name)

        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((self.name, self.kernel, args, kwargs))

    for module, names in ((sampler, SAMPLER_KERNELS), (paged_attention, ATTENTION_KERNELS)):
        for name in names:
            setattr(module, name, Recorded(module, name))
    vocab, k = 151936, 2
    temperatures = torch.tensor([0.0, 0.8])
    for dtype in (torch.float32, torch.bfloat16):
        sampler.fused_sample(torch.randn(2, vocab).to(dtype), temperatures)
        logits = torch.randn(2 * (k + 1), vocab).to(dtype)
        drafts = torch.randint(0, vocab, (2, k))
        q = {"draft_logits": torch.randn(2, k, vocab).to(dtype), "draft_log_norms": torch.randn(2, k)}
        ragged = {"token_index": torch.tensor([[0, 1, 2], [3, 4, 5]]), "num_drafts": torch.tensor([2, 1], dtype=torch.int32)}
        for layout in ({}, ragged):
            for drafts_from in ({}, q):
                sampler.fused_reject(logits, temperatures, drafts, **layout, **drafts_from)
    page, head_dim, query_rows = 256, 128, 5
    block_tables = torch.zeros(2, 16, dtype=torch.int32)
    context_lens = torch.tensor([300, 2000], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 2, 7], dtype=torch.int32)
    for num_heads, num_kv_heads in ((32, 8), (16, 8)):    # Qwen3-8B, Qwen3-0.6B
        q = torch.randn(7, num_heads, head_dim).bfloat16()
        cache = torch.randn(4, page, num_kv_heads, head_dim).bfloat16()
        for num_splits in (1, 4):
            paged_attention.paged_attention(q, cache, cache, block_tables, context_lens, cu_seqlens_q, head_dim ** -0.5, query_rows, num_splits=num_splits)
    # float32, as the GPU tests run it (exact float32 dots, no TF32)
    paged_attention.paged_attention(q.float(), cache.float(), cache.float(), block_tables, context_lens, cu_seqlens_q, head_dim ** -0.5, query_rows)
    return launches


def signature(kernel, args, kwargs):
    """The kernel's signature and constants as Triton's compiler takes them, and the launch's num_warps."""
    import torch
    types_of = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16", torch.int64: "i64", torch.int32: "i32", torch.bool: "i1"}
    kwargs = dict(kwargs)
    num_warps = kwargs.pop("num_warps", 4)
    types, constants = {}, {}
    positional = iter(args)
    for param in kernel.params:
        if param.is_constexpr:
            types[param.name], constants[param.name] = "constexpr", kwargs.pop(param.name)
            continue
        value = next(positional)
        if isinstance(value, torch.Tensor):
            types[param.name] = "*" + types_of[value.dtype]
        elif isinstance(value, bool):
            types[param.name] = "i1"
        elif isinstance(value, int):
            types[param.name] = "i32" if -2 ** 31 <= value < 2 ** 31 else "i64"
        else:
            types[param.name] = "fp32"
    assert next(positional, None) is None and not kwargs, (kernel, kwargs)
    return types, constants, num_warps


def compile_all():
    """Compiles every distinct launch for sm_86; prints one line per kernel variant."""
    import warnings

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    warnings.filterwarnings("ignore", category=UserWarning)    # Triton's notice about its fp-fusion default
    compiled = set()
    for name, kernel, args, kwargs in record_launches():
        types, constants, num_warps = signature(kernel, args, kwargs)
        key = (name, tuple(types.items()), tuple(constants.items()), num_warps)
        if key in compiled:
            continue
        binary = triton.compile(ASTSource(fn=kernel, signature=types, constexprs=constants), target=GPUTarget("cuda", 86, 32), options={"num_warps": num_warps})
        assert binary.asm["cubin"], key
        assert binary.metadata.shared <= SHARED_MEMORY, (key, binary.metadata.shared)
        compiled.add(key)
        print("compiled", name, " ".join(f"{n}={v}" for n, v in constants.items()), types[next(iter(types))], f"shared={binary.metadata.shared}", flush=True)


def test_every_kernel_compiles_for_the_a40():
    env = {name: value for name, value in os.environ.items() if name != "TRITON_INTERPRET"}
    run = subprocess.run([sys.executable, os.path.abspath(__file__)], env=env, capture_output=True, text=True, timeout=600, check=False)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    lines = [line.split() for line in run.stdout.splitlines() if line.startswith("compiled ")]
    assert {line[1] for line in lines} == set(KERNELS)
    # bf16 and float logits, one-hot and sampled drafts, grid and ragged layouts; two models' heads,
    # one pass and splits.
    assert len([line for line in lines if line[1] in SAMPLER_KERNELS]) >= 16, run.stdout
    assert len([line for line in lines if line[1] in ATTENTION_KERNELS]) >= 7, run.stdout


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [os.path.dirname(here), here]
    import cpu_shims  # noqa: F401  (stubs the GPU-only imports without a GPU)
    compile_all()
