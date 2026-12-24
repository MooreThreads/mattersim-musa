# -*- coding: utf-8 -*-
"""Device detection and backend compatibility utilities (CUDA / MUSA / MPS / CPU)."""

from __future__ import annotations

import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    torch_musa = None


def is_musa_available() -> bool:
    """Return True if MUSA GPU is available via torch_musa."""
    return hasattr(torch, "musa") and bool(torch.musa.is_available())


def is_cuda_available() -> bool:
    """Return True if CUDA GPU is available."""
    return bool(torch.cuda.is_available())


def is_mps_available() -> bool:
    """Return True if Apple MPS is available."""
    return hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available())


def get_default_device() -> str:
    """Return the default accelerator device string ('cuda', 'musa', or 'cpu')."""
    if is_cuda_available():
        return "cuda"
    if is_musa_available():
        return "musa"
    return "cpu"


def get_available_devices() -> list[str]:
    """Return all available torch device strings including 'cpu'."""
    devices = ["cpu"]
    if is_cuda_available():
        devices.append("cuda")
    if is_musa_available():
        devices.append("musa")
    if is_mps_available():
        devices.append("mps")
    return devices


def is_gpu_device(device: str | torch.device) -> bool:
    """Return True if device refers to a CUDA or MUSA GPU."""
    return torch.device(device).type in ("cuda", "musa")


def empty_cache(device: str | torch.device | None = None) -> None:
    """Release cached GPU memory for the active CUDA/MUSA backend."""
    if device is not None:
        dev_type = torch.device(device).type
    else:
        dev_type = get_default_device()
    if dev_type == "cuda" and is_cuda_available():
        torch.cuda.empty_cache()
    elif dev_type == "musa" and is_musa_available():
        torch.musa.empty_cache()


def set_device(local_rank: int, device: str | torch.device | None = None) -> None:
    """Bind current process to local_rank on CUDA or MUSA."""
    dev_type = torch.device(device).type if device is not None else get_default_device()
    if dev_type == "cuda" and is_cuda_available():
        torch.cuda.set_device(local_rank)
    elif dev_type == "musa" and is_musa_available():
        torch.musa.set_device(local_rank)


def get_distributed_backend(device: str | torch.device) -> str:
    """Return the distributed process group backend for the given device."""
    dev_type = torch.device(device).type
    if dev_type == "cuda":
        return "nccl"
    if dev_type == "musa":
        return "mccl"
    return "gloo"


def musa_safe_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched matrix multiply (B, M, K) @ (B, K, N) -> (B, M, N).

    muDNN's BatchMatMul does not support FP64 (DOUBLE) on MUSA 5.3.0; for FP64
    tensors on MUSA we compute the exact contraction via broadcast multiply +
    sum directly on the MUSA GPU (preserving autograd and full FP64 precision).
    """
    if a.device.type == "musa" and a.dtype == torch.float64:
        return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)
    return torch.bmm(a, b)


def musa_safe_matvec(vec: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Batched row-vector by matrix multiply: einsum('bi,bij->bj', vec, mat).

    Avoids muDNN BatchMatMul FP64 unsupported error on MUSA while staying on GPU.
    """
    if vec.device.type == "musa" and (
        vec.dtype == torch.float64 or mat.dtype == torch.float64
    ):
        return (vec.unsqueeze(-1) * mat).sum(dim=-2)
    return torch.einsum("bi,bij->bj", vec, mat)


try:
    from mattersim.utils import _musa_fp64_ops as _fp64_ops
except ImportError:
    _fp64_ops = None


class _MusaFP64Sigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        y = _fp64_ops.fp64_sigmoid_forward(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (y,) = ctx.saved_tensors
        return _fp64_ops.fp64_sigmoid_backward(grad_out, y)


class _MusaFP64Acos(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return _fp64_ops.fp64_acos_forward(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return _fp64_ops.fp64_acos_backward(grad_out, x)


class _MusaFP64Sqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        y = _fp64_ops.fp64_sqrt_forward(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (y,) = ctx.saved_tensors
        return _fp64_ops.fp64_sqrt_backward(grad_out, y)


class _MusaFP64Clamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lo: float, hi: float, has_lo: bool, has_hi: bool) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.lo = lo
        ctx.hi = hi
        ctx.has_lo = has_lo
        ctx.has_hi = has_hi
        return _fp64_ops.fp64_clamp_forward(x, lo, hi, has_lo, has_hi)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        grad_x = _fp64_ops.fp64_clamp_backward(
            grad_out, x, ctx.lo, ctx.hi, ctx.has_lo, ctx.has_hi
        )
        return grad_x, None, None, None, None


class _MusaFP64Linear(torch.autograd.Function):
    """FP64 linear layer using muBLAS GEMM (torch.mm) instead of muDNN addmm.

    Ensures contiguous grad_output in backward so muBLAS never sees a 0-stride
    expanded tensor (lda=0 error).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        out = torch.mm(x_2d, weight.t())
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        go_2d = grad_out.reshape(-1, weight.shape[0]).contiguous()
        grad_x = (
            torch.mm(go_2d, weight).reshape(ctx.orig_shape)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_w = torch.mm(go_2d.t(), x_2d) if ctx.needs_input_grad[1] else None
        grad_b = go_2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return grad_x, grad_w, grad_b


def musa_safe_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linear layer on GPU, bypassing muDNN FP64 addmm gap via muBLAS torch.mm."""
    if x.device.type == "musa" and x.dtype == torch.float64:
        return _MusaFP64Linear.apply(x, weight, bias)
    return torch.nn.functional.linear(x, weight, bias)


def musa_safe_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Sigmoid on GPU, using custom MUSA FP64 kernel when muDNN lacks DOUBLE support."""
    if x.device.type == "musa" and x.dtype == torch.float64 and _fp64_ops is not None:
        return _MusaFP64Sigmoid.apply(x)
    return torch.sigmoid(x)


def musa_safe_acos(x: torch.Tensor) -> torch.Tensor:
    """Acos on GPU, using custom MUSA FP64 kernel when muDNN lacks DOUBLE support."""
    if x.device.type == "musa" and x.dtype == torch.float64 and _fp64_ops is not None:
        return _MusaFP64Acos.apply(x)
    return torch.acos(x)


def musa_safe_sqrt(x: torch.Tensor) -> torch.Tensor:
    """Sqrt on GPU, using custom MUSA FP64 kernel when muDNN lacks DOUBLE support."""
    if x.device.type == "musa" and x.dtype == torch.float64 and _fp64_ops is not None:
        return _MusaFP64Sqrt.apply(x)
    return torch.sqrt(x)


def musa_safe_clamp(
    x: torch.Tensor,
    min_val: float | None = None,
    max_val: float | None = None,
) -> torch.Tensor:
    """Clamp tensor values on GPU, working around missing FP64 ClampScalar on MUSA."""
    if x.device.type == "musa" and x.dtype == torch.float64:
        if _fp64_ops is not None:
            return _MusaFP64Clamp.apply(
                x,
                float(min_val) if min_val is not None else 0.0,
                float(max_val) if max_val is not None else 0.0,
                min_val is not None,
                max_val is not None,
            )
        if min_val is not None and max_val is not None:
            in_range = ((x >= min_val) & (x <= max_val)).to(x.dtype)
            below = (x < min_val).to(x.dtype)
            above = (x > max_val).to(x.dtype)
            return x * in_range + min_val * below + max_val * above
        if min_val is not None:
            ge = (x >= min_val).to(x.dtype)
            lt = (x < min_val).to(x.dtype)
            return x * ge + min_val * lt
        if max_val is not None:
            le = (x <= max_val).to(x.dtype)
            gt = (x > max_val).to(x.dtype)
            return x * le + max_val * gt
        return x
    return torch.clamp(x, min=min_val, max=max_val)


