#include <torch/extension.h>
#include <musa_runtime.h>
#include <cmath>
#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace {

constexpr int BLOCK_SIZE = 256;

__global__ void fp64_sigmoid_fwd_kernel(const double* __restrict__ x,
                                        double* __restrict__ out,
                                        int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        double v = x[idx];
        out[idx] = (v >= 0.0) ? (1.0 / (1.0 + exp(-v)))
                              : (exp(v) / (1.0 + exp(v)));
    }
}

__global__ void fp64_sigmoid_bwd_kernel(const double* __restrict__ grad_out,
                                        const double* __restrict__ y,
                                        double* __restrict__ grad_x,
                                        int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        double yi = y[idx];
        grad_x[idx] = grad_out[idx] * yi * (1.0 - yi);
    }
}

__global__ void fp64_acos_fwd_kernel(const double* __restrict__ x,
                                     double* __restrict__ out,
                                     int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = acos(x[idx]);
    }
}

__global__ void fp64_acos_bwd_kernel(const double* __restrict__ grad_out,
                                     const double* __restrict__ x,
                                     double* __restrict__ grad_x,
                                     int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        double xi = x[idx];
        grad_x[idx] = -grad_out[idx] / sqrt(1.0 - xi * xi);
    }
}

__global__ void fp64_sqrt_fwd_kernel(const double* __restrict__ x,
                                     double* __restrict__ out,
                                     int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = sqrt(x[idx]);
    }
}

__global__ void fp64_sqrt_bwd_kernel(const double* __restrict__ grad_out,
                                     const double* __restrict__ y,
                                     double* __restrict__ grad_x,
                                     int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        grad_x[idx] = grad_out[idx] / (2.0 * y[idx]);
    }
}

__global__ void fp64_clamp_fwd_kernel(const double* __restrict__ x,
                                      double* __restrict__ out,
                                      double lo,
                                      double hi,
                                      bool has_lo,
                                      bool has_hi,
                                      int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        double v = x[idx];
        if (has_lo && v < lo) v = lo;
        if (has_hi && v > hi) v = hi;
        out[idx] = v;
    }
}

__global__ void fp64_clamp_bwd_kernel(const double* __restrict__ grad_out,
                                      const double* __restrict__ x,
                                      double* __restrict__ grad_x,
                                      double lo,
                                      double hi,
                                      bool has_lo,
                                      bool has_hi,
                                      int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        double v = x[idx];
        bool ok = (!has_lo || v >= lo) && (!has_hi || v <= hi);
        grad_x[idx] = ok ? grad_out[idx] : 0.0;
    }
}

inline int64_t num_blocks(int64_t n) {
    return (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

}  // namespace

torch::Tensor fp64_sigmoid_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == torch::kFloat64,
                "fp64_sigmoid_forward expects a MUSA float64 tensor");
    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(xc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_sigmoid_fwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            xc.data_ptr<double>(), out.data_ptr<double>(), n);
    }
    return out;
}

torch::Tensor fp64_sigmoid_backward(torch::Tensor grad_out, torch::Tensor y) {
    TORCH_CHECK(grad_out.is_privateuseone() && grad_out.scalar_type() == torch::kFloat64,
                "fp64_sigmoid_backward expects MUSA float64 tensors");
    auto gc = grad_out.contiguous();
    auto yc = y.contiguous();
    auto grad_x = torch::empty_like(yc);
    int64_t n = yc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(yc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_sigmoid_bwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            gc.data_ptr<double>(), yc.data_ptr<double>(), grad_x.data_ptr<double>(), n);
    }
    return grad_x;
}

torch::Tensor fp64_acos_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == torch::kFloat64,
                "fp64_acos_forward expects a MUSA float64 tensor");
    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(xc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_acos_fwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            xc.data_ptr<double>(), out.data_ptr<double>(), n);
    }
    return out;
}

torch::Tensor fp64_acos_backward(torch::Tensor grad_out, torch::Tensor x) {
    TORCH_CHECK(grad_out.is_privateuseone() && grad_out.scalar_type() == torch::kFloat64,
                "fp64_acos_backward expects MUSA float64 tensors");
    auto gc = grad_out.contiguous();
    auto xc = x.contiguous();
    auto grad_x = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(xc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_acos_bwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            gc.data_ptr<double>(), xc.data_ptr<double>(), grad_x.data_ptr<double>(), n);
    }
    return grad_x;
}

torch::Tensor fp64_sqrt_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == torch::kFloat64,
                "fp64_sqrt_forward expects a MUSA float64 tensor");
    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(xc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_sqrt_fwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            xc.data_ptr<double>(), out.data_ptr<double>(), n);
    }
    return out;
}

torch::Tensor fp64_sqrt_backward(torch::Tensor grad_out, torch::Tensor y) {
    TORCH_CHECK(grad_out.is_privateuseone() && grad_out.scalar_type() == torch::kFloat64,
                "fp64_sqrt_backward expects MUSA float64 tensors");
    auto gc = grad_out.contiguous();
    auto yc = y.contiguous();
    auto grad_x = torch::empty_like(yc);
    int64_t n = yc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(yc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_sqrt_bwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            gc.data_ptr<double>(), yc.data_ptr<double>(), grad_x.data_ptr<double>(), n);
    }
    return grad_x;
}

torch::Tensor fp64_clamp_forward(torch::Tensor x,
                                 double lo,
                                 double hi,
                                 bool has_lo,
                                 bool has_hi) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == torch::kFloat64,
                "fp64_clamp_forward expects a MUSA float64 tensor");
    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(xc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_clamp_fwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            xc.data_ptr<double>(), out.data_ptr<double>(), lo, hi, has_lo, has_hi, n);
    }
    return out;
}

torch::Tensor fp64_clamp_backward(torch::Tensor grad_out,
                                  torch::Tensor x,
                                  double lo,
                                  double hi,
                                  bool has_lo,
                                  bool has_hi) {
    TORCH_CHECK(grad_out.is_privateuseone() && grad_out.scalar_type() == torch::kFloat64,
                "fp64_clamp_backward expects MUSA float64 tensors");
    auto gc = grad_out.contiguous();
    auto xc = x.contiguous();
    auto grad_x = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n > 0) {
        c10::musa::MUSAGuard guard(xc.device());
        auto stream = c10::musa::getCurrentMUSAStream();
        fp64_clamp_bwd_kernel<<<num_blocks(n), BLOCK_SIZE, 0, stream>>>(
            gc.data_ptr<double>(), xc.data_ptr<double>(), grad_x.data_ptr<double>(),
            lo, hi, has_lo, has_hi, n);
    }
    return grad_x;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fp64_sigmoid_forward", &fp64_sigmoid_forward, "FP64 sigmoid forward on MUSA");
    m.def("fp64_sigmoid_backward", &fp64_sigmoid_backward, "FP64 sigmoid backward on MUSA");
    m.def("fp64_acos_forward", &fp64_acos_forward, "FP64 acos forward on MUSA");
    m.def("fp64_acos_backward", &fp64_acos_backward, "FP64 acos backward on MUSA");
    m.def("fp64_sqrt_forward", &fp64_sqrt_forward, "FP64 sqrt forward on MUSA");
    m.def("fp64_sqrt_backward", &fp64_sqrt_backward, "FP64 sqrt backward on MUSA");
    m.def("fp64_clamp_forward", &fp64_clamp_forward, "FP64 clamp forward on MUSA");
    m.def("fp64_clamp_backward", &fp64_clamp_backward, "FP64 clamp backward on MUSA");
}
