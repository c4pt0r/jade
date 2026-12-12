"""Hand-written CUDA kernel: dequantization of GGUF quantized formats.

There is a single kernel: gather rows by index and dequantize them to bf16.
  - dense weights are dequantized once in full at load time and kept resident as bf16;
  - routed experts (~90% of the weights) stay resident in VRAM as quantized bytes and are dequantized on the fly when used;
  - token embeddings dequantize only the rows for the current input.

Each thread computes one output element; formulas mirror dequantize_row_* in ggml-quants.c for readability.
Not optimal (a block's scales are decoded redundantly by 256 threads), but it is fully bandwidth-bound, so good enough.
"""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.4")   # system nvcc 12.0 does not know sm_120 (must be set before importing torch)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float h2f(const uint8_t* p) {           // little-endian fp16
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__constant__ int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Q4_K/Q5_K 6-bit scales/mins packed into 12 bytes
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// i-th element (relative to its block start b)
__device__ float deq_q8_0(const uint8_t* b, int i) {            // [d:f16][qs:int8 x32]
    return h2f(b) * (float)reinterpret_cast<const int8_t*>(b + 2)[i];
}
__device__ float deq_iq4_nl(const uint8_t* b, int i) {          // [d:f16][qs:u8 x16]  non-uniform 4-bit codebook
    uint8_t q = b[2 + (i & 15)];
    return h2f(b) * (float)kvalues_iq4nl[i < 16 ? (q & 0xF) : (q >> 4)];
}
__device__ float deq_q4_k(const uint8_t* b, int i) {            // [d][dmin][scales x12][qs x128]
    int j64 = i >> 6, w = i & 63, is = 2 * j64 + (w >= 32), l = w & 31;
    int sc, m; scale_min_k4(is, b + 4, sc, m);
    uint8_t q = b[16 + 32 * j64 + l];
    int nib = w < 32 ? (q & 0xF) : (q >> 4);
    return h2f(b) * sc * nib - h2f(b + 2) * m;
}
__device__ float deq_q5_k(const uint8_t* b, int i) {            // [d][dmin][scales x12][qh x32][qs x128]
    int j64 = i >> 6, w = i & 63, is = 2 * j64 + (w >= 32), l = w & 31;
    int sc, m; scale_min_k4(is, b + 4, sc, m);
    uint8_t q = b[48 + 32 * j64 + l];
    int nib = (w < 32 ? (q & 0xF) : (q >> 4)) + (((b[16 + l] >> is) & 1) << 4);
    return h2f(b) * sc * nib - h2f(b + 2) * m;
}
__device__ float deq_q6_k(const uint8_t* b, int i) {            // [ql x128][qh x64][scales:int8 x16][d]
    int n = i >> 7, w = i & 127, qd = w >> 5, l = w & 31;
    const uint8_t* ql = b + 64 * n;
    const uint8_t* qh = b + 128 + 32 * n;
    uint8_t lo = ql[l + ((qd & 1) ? 32 : 0)];
    int q = ((qd < 2 ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * qd)) & 3) << 4)) - 32;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    return h2f(b + 208) * sc[8 * n + (l >> 4) + 2 * qd] * q;
}

template <int TYPE>
__global__ void dequant_rows_kernel(const uint8_t* __restrict__ src, const int64_t* __restrict__ rows,
                                    float* __restrict__ out, int64_t n_rows, int64_t cols, int64_t row_bytes) {
    constexpr int BLK = (TYPE == 8 || TYPE == 20) ? 32 : 256;
    constexpr int NB = TYPE == 8 ? 34 : TYPE == 20 ? 18 : TYPE == 12 ? 144 : TYPE == 13 ? 176 : 210;
    int64_t total = n_rows * cols;
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t r = idx / cols, c = idx % cols;
        const uint8_t* b = src + rows[r] * row_bytes + (c / BLK) * NB;
        int i = c % BLK;
        float v;
        if (TYPE == 8) v = deq_q8_0(b, i);
        else if (TYPE == 20) v = deq_iq4_nl(b, i);
        else if (TYPE == 12) v = deq_q4_k(b, i);
        else if (TYPE == 13) v = deq_q5_k(b, i);
        else v = deq_q6_k(b, i);
        out[idx] = v;
    }
}

torch::Tensor dequant_rows(torch::Tensor src, torch::Tensor rows, int64_t cols, int64_t type) {
    int64_t n = rows.numel(), row_bytes = src.size(-1);
    auto out = torch::empty({n, cols}, torch::dtype(torch::kFloat32).device(src.device()));
    int threads = 256;
    int64_t blocks = std::min<int64_t>((n * cols + threads - 1) / threads, 65535 * 8);
    auto s = src.data_ptr<uint8_t>(); auto r = rows.data_ptr<int64_t>();
    auto o = out.data_ptr<float>();
    switch (type) {
        case 8:  dequant_rows_kernel<8><<<blocks, threads>>>(s, r, o, n, cols, row_bytes); break;
        case 12: dequant_rows_kernel<12><<<blocks, threads>>>(s, r, o, n, cols, row_bytes); break;
        case 13: dequant_rows_kernel<13><<<blocks, threads>>>(s, r, o, n, cols, row_bytes); break;
        case 14: dequant_rows_kernel<14><<<blocks, threads>>>(s, r, o, n, cols, row_bytes); break;
        case 20: dequant_rows_kernel<20><<<blocks, threads>>>(s, r, o, n, cols, row_bytes); break;
        default: TORCH_CHECK(false, "unsupported ggml type ", type);
    }
    return out;
}
"""

CPP_SRC = "torch::Tensor dequant_rows(torch::Tensor src, torch::Tensor rows, int64_t cols, int64_t type);"

F32_OUT = False   # the reference can run with exact (unrounded) weights

TYPE_ID = {"Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20}

_ext = load_inline("jade_ref_kernels_f32", CPP_SRC, cuda_sources=CUDA_SRC, functions=["dequant_rows"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def dequant_rows(src: torch.Tensor, rows: torch.Tensor, cols: int, qtype: str) -> torch.Tensor:
    """src: uint8 [N, row_bytes] (cuda); rows: int64 row ids; returns bf16 [len(rows), cols] (fp32 with out_f32)."""
    out = _ext.dequant_rows(src, rows, cols, TYPE_ID[qtype])
    return out if F32_OUT else out.to(torch.bfloat16)
