"""Without a GPU, stub the GPU-only imports and the host-to-device copies so that the scheduler,
block manager and input preparation can still run. Imported by conftest.py, and first by any test
module whose functions run in a spawned process."""
import os
import sys
import types

import torch

HAS_CUDA = torch.cuda.is_available()


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


if not HAS_CUDA:
    import torch._dynamo
    torch._dynamo.config.disable = True

    try:
        import flash_attn, triton  # noqa: F401
    except ImportError:
        # layers/attention.py is the only module that needs them, for the GPU kernels.
        _stub_module("nanovllm.layers.attention", Attention=None)

    _tensor = torch.tensor

    def _tensor_no_pin(*args, pin_memory=False, **kwargs):
        return _tensor(*args, **kwargs)

    torch.tensor = _tensor_no_pin
    torch.Tensor.cuda = lambda self, *args, **kwargs: self

    if os.environ.get("TRITON_INTERPRET") == "1":
        # Triton's interpreter keeps bf16 values as their uint16 bits and its tl.dot multiplies
        # those bits as integers (Triton 3.9); widen bf16 operands to float32 first, as the GPU's
        # bf16 dot does (products exact, float32 accumulator).
        try:
            import numpy as np
            import triton.language as tl
            from triton.runtime.interpreter import InterpreterBuilder, TensorHandle
        except ImportError:
            pass
        else:
            _create_dot = InterpreterBuilder.create_dot

            def _widened(handle):
                if handle.dtype.scalar != tl.bfloat16:
                    return handle
                return TensorHandle((handle.data.astype(np.uint32) << 16).view(np.float32), tl.float32)

            def _create_dot_bf16(self, a, b, d, input_precision, max_num_imprecise_acc):
                return _create_dot(self, _widened(a), _widened(b), d, input_precision, max_num_imprecise_acc)

            InterpreterBuilder.create_dot = _create_dot_bf16
