from functools import lru_cache
from pathlib import Path
import threading

import torch


OPERATORS = (
    "dsv41_int8_quantize_out", "dsv41_int8_gemm_out", "dsv41_int8_scale_out",
    "dsv41_int8_prepare", "dsv41_int8_gemm_packed", "dsv41_int8_scale_packed",
    "dsv41_int8_scale_scheduled",
)
_lock = threading.Lock()


def _registered():
    return [name for name in OPERATORS if hasattr(torch.ops.sgl_kernel, name)]


@lru_cache(maxsize=1)
def load_native():
    with _lock:
        present = _registered()
        if len(present) == len(OPERATORS):
            return torch.ops.sgl_kernel
        if present:
            raise RuntimeError("Partial DSV4.1 INT8 native ABI; install matching adapter: "
                               + ", ".join(sorted(set(OPERATORS) - set(present))))
        if torch.version.hip is None:
            raise RuntimeError("DSV4.1 INT8 native projection requires HIP")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up DSV4.1 INT8 native projection before graph capture")
        from sgl_kernel._native import native_available

        native_available()
        present = _registered()
        if len(present) == len(OPERATORS):
            return torch.ops.sgl_kernel
        if present:
            raise RuntimeError("Partial DSV4.1 INT8 native ABI in adapter native_ops")
        from torch.utils.cpp_extension import load

        load(
            name="hcu_dsv41_int8",
            sources=[str(Path(__file__).with_name("csrc") / "dsv41_int8.cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_ldflags=["-lhipblaslt"],
            is_python_module=False,
        )
        if len(_registered()) != len(OPERATORS):
            raise RuntimeError("DSV4.1 INT8 native build did not register the complete ABI")
        return torch.ops.sgl_kernel
