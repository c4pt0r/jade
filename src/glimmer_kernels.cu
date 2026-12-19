// glimmer_kernels.cu - the kernels of the Muse Glimmer 1.5 path that jade's Qwen4 kernels do not cover: the embedding
// (Q4_K rows + weightless RMSNorm), the fused residual / norm / int8-quantization steps between matmuls, QK-norm with
// RoPE and the K/V cache write, attention (GQA 16:1, sliding window or full, fp16 tensor cores), the merge of attention
// splits with the sigmoid output gate, and the logit softcap / NLL helpers. The matmuls themselves are jade's: k_gemv
// (decode windows, int8 activations) and k_pf_gemm (prefill chunks). Shapes are this model's (glimmer.h).
//
// Conventions as in kernels.cu: every kernel starts with PDL_ENTRY and is launched with programmatic dependent launch;
// no float atomics, every cross-thread sum in a fixed order, so a forward is bit-identical across runs.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "glimmer.h"
#include "glimmer_nv4.cuh"

#define WARP 32
#define PDL_ENTRY() do { asm volatile("griddepcontrol.launch_dependents;"); asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
template <typename... KA, typename... A>
static void launch(void (*k)(KA...), dim3 g, dim3 b, cudaStream_t st, A... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, (KA)a...);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// sum over a block of NW warps, in a fixed order; every thread gets the result
template <int NW>
__device__ float block_sum(float v) {
    __shared__ float tmp[NW];
    v = warp_sum(v);
    __syncthreads();
    if (threadIdx.x % WARP == 0) tmp[threadIdx.x / WARP] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NW; i++) s += tmp[i];
    return s;
}
#define block_sum256 block_sum<8>
// one value per lane into the int8 activation format QX (as kernels.cu's quant32): the warp holds 32 consecutive
// columns c0..c0+31 of row r (c = c0 + lane)
__device__ __forceinline__ void quant32(float v, QX q, int64_t r, int cols, int c) {
    if (!q.q) return;
    float d = warp_max(fabsf(v)) / 127.f;
    int x = d > 0.f ? __float2int_rn(v / d) : 0;
    q.q[r * cols + c] = (int8_t)x;
    for (int o = 8; o; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);   // sum over each half warp
    if ((c & 15) == 0) q.s[r * (cols / 16) + c / 16] = d * (float)x;
    if ((c & 31) == 0) q.d[r * (cols / 32) + c / 32] = d;
}

// L2 prefetch of a byte range, split over a launch's blocks (thread 0 of block b of nb issues bulk prefetches of up to
// 1 MB). A decode window's small kernels (QK prep, attention, the norms, SwiGLU) leave DRAM idle for ~25 us a layer;
// each of them streams the first rows of the next GEMV's weights into L2 meanwhile (the 5090 has 96 MB), so that GEMV
// starts with part of its matrix on chip. Issued before the grid-dependency wait: weights do not depend on it.
__device__ __forceinline__ void gl_prefetch(GlPf pf, int b, int nb) {
    if (!pf.n || threadIdx.x) return;
    const int64_t per = ((pf.n + nb - 1) / nb + 15) & ~(int64_t)15, lo = b * per, hi = min(pf.n, lo + per);
    for (int64_t o = lo; o < hi; o += 1 << 20) {
        const uint32_t sz = (uint32_t)min((int64_t)1 << 20, hi - o);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"((const uint8_t *)pf.p + o), "r"(sz) : "memory");
    }
}
#define PDL_LAUNCH() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")

// ---------------------------------------------------------------------------------------------------------------
// Embedding: Q4_K row of the token, then the weightless RMSNorm (eps 1e-5). One block of 256 threads per row; thread
// i takes column i of every 256-column super-block.
// ---------------------------------------------------------------------------------------------------------------
#define GL_NCOL (GL_HID / 256)   // 26 columns per thread
// The row kernels between matmuls (norms + quantization): a block of GL_NT threads per row, GL_NC columns a thread
// (columns i * GL_NT + thread, so each warp holds 32 consecutive ones for quant32). At decode a window has 1..16 rows,
// so the block is the whole kernel: 26 warps instead of 8 took a step's 104 norm launches from 2.67 to 1.16 ms.
#define GL_NT 832
#define GL_NC (GL_HID / GL_NT)   // 8
__device__ __forceinline__ float deq_q4k(const uint8_t *row, int c) {   // element c of a Q4_K row
    const uint8_t *b = row + (c / 256) * 144;
    const int j = c % 256, j64 = j / 64, hi = (j / 32) & 1, is = 2 * j64 + hi;
    const uint8_t *q = b + 4;
    int sc, m;
    if (is < 4) { sc = q[is] & 63; m = q[is + 4] & 63; }
    else { sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4); m = (q[is + 4] >> 4) | ((q[is] >> 6) << 4); }
    const int v = (b[16 + 32 * j64 + j % 32] >> (4 * hi)) & 0xF;
    return __half2float(*(const __half *)b) * sc * v - __half2float(*(const __half *)(b + 2)) * m;
}
__global__ void __launch_bounds__(256) gl_embed_k(const uint8_t *table, const int *tokens, const int *pos, float *h) {
    PDL_ENTRY();
    const int t = blockIdx.x, tok = tokens[*pos + t];
    const uint8_t *row = table + (int64_t)tok * (GL_HID / 256 * 144);
    float v[GL_NCOL], ss = 0.f;
#pragma unroll
    for (int i = 0; i < GL_NCOL; i++) { v[i] = deq_q4k(row, i * 256 + threadIdx.x); ss += v[i] * v[i]; }
    const float r = rsqrtf(block_sum256(ss) / GL_HID + GL_EPS);
#pragma unroll
    for (int i = 0; i < GL_NCOL; i++) h[(int64_t)t * GL_HID + i * 256 + threadIdx.x] = v[i] * r;
}
extern "C" void gl_embed(const uint8_t *table, const int *tokens, const int *pos, float *h, int T, cudaStream_t st) {
    launch(gl_embed_k, dim3(T), dim3(256), st, table, tokens, pos, h);
}

// x = rms(h) * w (eps), quantized for the next matmul (and in fp32 to xout if set). The weight already holds Gemma's
// 1 + w (folded at GGUF conversion); the final norm's is plain, so every norm here is the same x / rms * w.
__global__ void __launch_bounds__(GL_NT) gl_norm_quant_k(const float *h, const float *w, float eps, QX xq, float *xout) {
    PDL_ENTRY();
    const int64_t t = blockIdx.x;
    float v[GL_NC], ss = 0.f;
#pragma unroll
    for (int i = 0; i < GL_NC; i++) { v[i] = h[t * GL_HID + i * GL_NT + threadIdx.x]; ss += v[i] * v[i]; }
    const float r = rsqrtf(block_sum<GL_NT / WARP>(ss) / GL_HID + eps);
#pragma unroll
    for (int i = 0; i < GL_NC; i++) {
        const int c = i * GL_NT + threadIdx.x;
        const float x = v[i] * r * w[c];
        if (xout) xout[t * GL_HID + c] = x;
        quant32(x, xq, t, GL_HID, c);
    }
}
extern "C" void gl_norm_quant(const float *h, const float *w, float eps, QX xq, float *xout, int T, cudaStream_t st) {
    launch(gl_norm_quant_k, dim3(T), dim3(GL_NT), st, h, w, eps, xq, xout);
}

// The sandwich step between two matmuls: h += rms(y) * wpost (eps 1e-8), then x = rms(h) * wnext (eps 1e-5) quantized
// for the next matmul. y may come as ny partial sums (a GEMV's K slices, gl_gemv) ys floats apart, added in slice order.
// Latency-bound (one block per row; a window has 1..16 rows), so built around one memory round trip: the weights are
// loaded before the grid-dependency wait, y and h right after it, all at once; thread i holds the columns 4i .. 4i + 3
// and 3328 + 4i .. as float4, and a 32-column int8 group is 8 consecutive lanes (quant4). The first version (8 columns a
// thread, strided, and loads after each reduction) took 7.7 us a row; this one ~3.
#define GL_H2 (GL_HID / 2)
__device__ __forceinline__ float4 ld4(const float *p) { return *(const float4 *)p; }
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float sq4(float4 a) { return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }
// columns c .. c + 3 (c % 4 == 0) of row r into the QX format, the same values as quant32: the 8 lanes of a 32-column
// group share its absmax, 4 lanes the sum of a 16-column half
__device__ __forceinline__ void quant4(float4 v, QX q, int64_t r, int cols, int c) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 4));
    const float d = m / 127.f;
    const int a = d > 0.f ? __float2int_rn(v.x / d) : 0, b = d > 0.f ? __float2int_rn(v.y / d) : 0;
    const int e = d > 0.f ? __float2int_rn(v.z / d) : 0, f = d > 0.f ? __float2int_rn(v.w / d) : 0;
    *(char4 *)(q.q + r * cols + c) = make_char4((signed char)a, (signed char)b, (signed char)e, (signed char)f);
    int s = a + b + e + f;
    s += __shfl_xor_sync(0xffffffff, s, 1);
    s += __shfl_xor_sync(0xffffffff, s, 2);
    if ((c & 15) == 0) q.s[r * (cols / 16) + c / 16] = d * (float)s;
    if ((c & 31) == 0) q.d[r * (cols / 32) + c / 32] = d;
}
// max over a block of NW warps; every thread gets it
template <int NW>
__device__ float block_max(float v) {
    __shared__ float tmpm[NW];
    v = warp_max(v);
    __syncthreads();
    if (threadIdx.x % WARP == 0) tmpm[threadIdx.x / WARP] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NW; i++) s = fmaxf(s, tmpm[i]);
    return s;
}
// a row's values (NW warps, each thread 4 consecutive columns at c of each of its float4s) for the next matmul as o
// asks: int8 per 32 (QX), fp16 with a power-of-two row scale (XH: |h| <= GN_HMAX), or NVFP4 with the dynamic row
// global scale 2688 / amax (XF4)
template <int NW, int NV>
__device__ __forceinline__ void row_out(const float4 *x, const int *c, const GlOut &o, int64_t t, int cols) {
    if (o.kind == GO_QX) {
#pragma unroll
        for (int i = 0; i < NV; i++) quant4(x[i], o.q, t, cols, c[i]);
        return;
    }
    if (o.kind == GO_F16) {
#pragma unroll
        for (int i = 0; i < NV; i++) {
            const __half2 lo = __floats2half2_rn(x[i].x, x[i].y), hi = __floats2half2_rn(x[i].z, x[i].w);
            *(uint2 *)(o.x + t * cols + c[i]) = make_uint2(*(const uint32_t *)&lo, *(const uint32_t *)&hi);
        }
        return;
    }
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < NV; i++) m = fmaxf(m, fmaxf(fmaxf(fabsf(x[i].x), fabsf(x[i].y)), fmaxf(fabsf(x[i].z), fabsf(x[i].w))));
    m = block_max<NW>(m);
    if (o.kind == GO_XH) {
        int e = 0;
        frexpf(m * (1.f / GN_HMAX), &e);
        const float ir = ldexpf(1.f, -e);
#pragma unroll
        for (int i = 0; i < NV; i++) {
            const __half2 lo = __floats2half2_rn(x[i].x * ir, x[i].y * ir), hi = __floats2half2_rn(x[i].z * ir, x[i].w * ir);
            *(uint2 *)(o.h.h + t * cols + c[i]) = make_uint2(*(const uint32_t *)&lo, *(const uint32_t *)&hi);
        }
        if (threadIdx.x == 0) o.h.r[t] = ldexpf(1.f, e);
    } else {
        const float gs = m > 0.f ? 2688.f / m : 1.f;
#pragma unroll
        for (int i = 0; i < NV; i++) {
            uint32_t sc;
            const uint32_t q = nv4_quant4(x[i], gs, &sc);
            *(uint16_t *)(o.f.q + t * (cols / 2) + c[i] / 2) = (uint16_t)q;
            if ((threadIdx.x & 3) == 0) o.f.s[t * (cols / 16) + c[i] / 16] = (uint8_t)sc;
        }
        if (threadIdx.x == 0) o.f.r[t] = 1.f / gs;
    }
}
__global__ void __launch_bounds__(GL_NT) gl_add_norm_quant_k(float *h, const float *y, int ny, int64_t ys, const float *wpost,
                                                          const float *wnext, GlOut o, float *xout, GlPf pf) {
    PDL_LAUNCH();
    gl_prefetch(pf, blockIdx.x, gridDim.x);
    const int c0 = 4 * threadIdx.x, c1 = GL_H2 + c0;
    const float4 wp0 = ld4(wpost + c0), wp1 = ld4(wpost + c1), wn0 = ld4(wnext + c0), wn1 = ld4(wnext + c1);
    PDL_WAIT();
    const int64_t t = blockIdx.x;
    const float *yr = y + t * GL_HID;
    float *hr = h + t * GL_HID;
    float4 a0 = ld4(yr + c0), a1 = ld4(yr + c1);
    const float4 h0 = ld4(hr + c0), h1 = ld4(hr + c1);
    for (int k = 1; k < ny; k++) { a0 = add4(a0, ld4(yr + k * ys + c0)); a1 = add4(a1, ld4(yr + k * ys + c1)); }
    const float r1 = rsqrtf(block_sum<GL_NT / WARP>(sq4(a0) + sq4(a1)) / GL_HID + GL_POST_EPS);
    const float4 v0 = make_float4(h0.x + a0.x * r1 * wp0.x, h0.y + a0.y * r1 * wp0.y, h0.z + a0.z * r1 * wp0.z, h0.w + a0.w * r1 * wp0.w);
    const float4 v1 = make_float4(h1.x + a1.x * r1 * wp1.x, h1.y + a1.y * r1 * wp1.y, h1.z + a1.z * r1 * wp1.z, h1.w + a1.w * r1 * wp1.w);
    *(float4 *)(hr + c0) = v0;
    *(float4 *)(hr + c1) = v1;
    const float r2 = rsqrtf(block_sum<GL_NT / WARP>(sq4(v0) + sq4(v1)) / GL_HID + GL_EPS);
    const float4 x0 = make_float4(v0.x * r2 * wn0.x, v0.y * r2 * wn0.y, v0.z * r2 * wn0.z, v0.w * r2 * wn0.w);
    const float4 x1 = make_float4(v1.x * r2 * wn1.x, v1.y * r2 * wn1.y, v1.z * r2 * wn1.z, v1.w * r2 * wn1.w);
    if (xout) { *(float4 *)(xout + t * GL_HID + c0) = x0; *(float4 *)(xout + t * GL_HID + c1) = x1; }
    const float4 xs[2] = {x0, x1};
    const int cs[2] = {c0, c1};
    row_out<GL_NT / WARP, 2>(xs, cs, o, t, GL_HID);
}
extern "C" void gl_add_norm_quant(float *h, const float *y, int ny, int64_t ys, const float *wpost, const float *wnext, QX xq, float *xout,
                                  int T, GlPf pf, cudaStream_t st) {
    GlOut o = {};
    o.kind = GO_QX;
    o.q = xq;
    launch(gl_add_norm_quant_k, dim3(T), dim3(GL_NT), st, h, y, ny, ys, wpost, wnext, o, xout, pf);
}
extern "C" void gl_add_norm_out(float *h, const float *y, int ny, int64_t ys, const float *wpost, const float *wnext, GlOut o, int T,
                                GlPf pf, cudaStream_t st) {
    launch(gl_add_norm_quant_k, dim3(T), dim3(GL_NT), st, h, y, ny, ys, wpost, wnext, o, (float *)NULL, pf);
}
// x = rms(h) * w (eps) for the next matmul as o asks (the row kernels' float4 layout)
__global__ void __launch_bounds__(GL_NT) gl_norm_out_k(const float *h, const float *w, float eps, GlOut o) {
    PDL_LAUNCH();
    const int c0 = 4 * threadIdx.x, c1 = GL_H2 + c0;
    const float4 w0 = ld4(w + c0), w1 = ld4(w + c1);
    PDL_WAIT();
    const int64_t t = blockIdx.x;
    const float4 v0 = ld4(h + t * GL_HID + c0), v1 = ld4(h + t * GL_HID + c1);
    const float r = rsqrtf(block_sum<GL_NT / WARP>(sq4(v0) + sq4(v1)) / GL_HID + eps);
    const float4 xs[2] = {make_float4(v0.x * r * w0.x, v0.y * r * w0.y, v0.z * r * w0.z, v0.w * r * w0.w),
                          make_float4(v1.x * r * w1.x, v1.y * r * w1.y, v1.z * r * w1.z, v1.w * r * w1.w)};
    const int cs[2] = {c0, c1};
    row_out<GL_NT / WARP, 2>(xs, cs, o, t, GL_HID);
}
extern "C" void gl_norm_out(const float *h, const float *w, float eps, GlOut o, int T, cudaStream_t st) {
    launch(gl_norm_out_k, dim3(T), dim3(GL_NT), st, h, w, eps, o);
}
// silu(gate) * up of the FFN's [gate | up] rows as NVFP4 for the down projection: the static global scale gs (the
// checkpoint's input_scale; the prefill GEMM's epilogue uses the same), or gs <= 0: the row's dynamic one. One block
// of 1024 threads a row (decode windows: 1..16 rows); a pass = 1024 float4s, 4 lanes a 16-value block.
#define GL_FF4 (GL_FF / 4)
#define GL_SWP ((GL_FF4 + 1023) / 1024)   // 5 passes
__global__ void __launch_bounds__(1024) gl_swiglu_f4_k(const float *gu, float gs, XF4 o, GlPf pf) {
    PDL_LAUNCH();
    gl_prefetch(pf, blockIdx.x, gridDim.x);
    PDL_WAIT();
    const int64_t t = blockIdx.x;
    const float *g = gu + t * 2 * GL_FF, *u = g + GL_FF;
    float4 hv[GL_SWP];
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < GL_SWP; k++) {
        const int i = k * 1024 + threadIdx.x;
        if (i < GL_FF4) {
            const float4 a = ld4(g + 4 * i), b = ld4(u + 4 * i);
            hv[k] = make_float4(a.x / (1.f + __expf(-a.x)) * b.x, a.y / (1.f + __expf(-a.y)) * b.y, a.z / (1.f + __expf(-a.z)) * b.z,
                                a.w / (1.f + __expf(-a.w)) * b.w);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(hv[k].x), fabsf(hv[k].y)), fmaxf(fabsf(hv[k].z), fabsf(hv[k].w))));
        }
    }
    if (gs <= 0.f) {
        m = block_max<32>(m);
        gs = m > 0.f ? 2688.f / m : 1.f;
    }
#pragma unroll
    for (int k = 0; k < GL_SWP; k++) {
        const int i = k * 1024 + threadIdx.x;
        if (i < GL_FF4) {   // (whole warps: GL_FF4 - 4096 = 896)
            uint32_t sc;
            const uint32_t q = nv4_quant4(hv[k], gs, &sc);
            *(uint16_t *)(o.q + t * (GL_FF / 2) + 2 * i) = (uint16_t)q;
            if ((threadIdx.x & 3) == 0) o.s[t * (GL_FF / 16) + i / 4] = (uint8_t)sc;
        }
    }
    if (threadIdx.x == 0) o.r[t] = 1.f / gs;
}
extern "C" void gl_swiglu_f4(const float *gu, int T, float gs, XF4 o, GlPf pf, cudaStream_t st) {
    launch(gl_swiglu_f4_k, dim3(T), dim3(1024), st, gu, gs, o, pf);
}
// silu(gate) * up of the FFN's [gate | up] rows, quantized for the down projection (as jade's k_quant_x(XM_SWIGLU),
// the same arithmetic), and the down projection's prefetch
__global__ void __launch_bounds__(256) gl_swiglu_quant_k(const float *gu, QX xq, GlPf pf) {
    PDL_LAUNCH();
    gl_prefetch(pf, blockIdx.y * gridDim.x + blockIdx.x, gridDim.x * gridDim.y);
    PDL_WAIT();
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GL_FF) return;   // GL_FF is a multiple of 32: whole warps exit
    const float g = gu[(int64_t)r * 2 * GL_FF + c];
    quant32(g / (1.f + __expf(-g)) * gu[(int64_t)r * 2 * GL_FF + GL_FF + c], xq, r, GL_FF, c);
}
extern "C" void gl_swiglu_quant(const float *gu, int T, QX xq, GlPf pf, cudaStream_t st) {
    launch(gl_swiglu_quant_k, dim3((GL_FF + 255) / 256, T), dim3(256), st, gu, xq, pf);
}

// ---------------------------------------------------------------------------------------------------------------
// QK-norm, RoPE and the cache write. Block (row t, head): heads 0..31 are queries (rms * q_norm, which the GGUF holds
// as qk_scale_factor 3.87), 32..33 the kv heads (k: rms * k_norm (ones); v: as is). Local layers rotate the
// interleaved pairs (2i, 2i + 1) by p * theta^(-2i / 128): the GGUF's q / k rows are permuted from the checkpoint's
// rotate-half layout into this one, and the permutation inside a head changes neither the norms nor q . k. The angle
// is the fp32 product p * inv_freq, as transformers computes it, and its sine / cosine are taken in double. One warp,
// 4 dimensions (two pairs) a lane.
// ---------------------------------------------------------------------------------------------------------------
// The rotation angles are a table [position][64] of (cos, sin), filled once at load by the same arithmetic the kernels
// used before (the fp32 product p * inv_freq, its sine and cosine in double, rounded to float): QK prep is on the decode
// critical path and double precision runs at 1/64 rate on this GPU (8.5 us a launch at T = 8 with sincos inline).
__constant__ float gl_inv_freq[GL_HD / 2];
__device__ float2 *gl_rope_tab;
__global__ void gl_rope_fill_k(float2 *tab, int n) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * (GL_HD / 2)) return;
    const int p = (int)(i / (GL_HD / 2)), j = (int)(i % (GL_HD / 2));
    double sn, cs;
    sincos((double)__fmul_rn((float)p, gl_inv_freq[j]), &sn, &cs);
    tab[i] = make_float2((float)cs, (float)sn);
}
extern "C" void gl_set_rope(double theta, int npos) {
    float f[GL_HD / 2];
    for (int i = 0; i < GL_HD / 2; i++) f[i] = 1.0f / powf((float)theta, (float)(2 * i) / (float)GL_HD);
    cudaMemcpyToSymbol(gl_inv_freq, f, sizeof f);
    float2 *tab;
    cudaMalloc((void **)&tab, (size_t)npos * (GL_HD / 2) * sizeof(float2));
    gl_rope_fill_k<<<(unsigned)(((int64_t)npos * (GL_HD / 2) + 255) / 256), 256>>>(tab, npos);
    cudaMemcpyToSymbol(gl_rope_tab, &tab, sizeof tab);
    cudaDeviceSynchronize();
}
__device__ __forceinline__ void gl_rot(float &x, float &y, int p, int i) {
    const float2 cs = gl_rope_tab[(int64_t)p * (GL_HD / 2) + i];
    const float a = x, b = y;
    x = a * cs.x - b * cs.y;
    y = a * cs.y + b * cs.x;
}
__global__ void __launch_bounds__(32) gl_qk_prep_k(const float *qkvg, int64_t ys, const float *q_norm, const float *k_norm, const int *pos,
                                                  int rope, __half *Kc, __half *Vc, int ring, int kv4, __half *qh, GlPf pf) {
    PDL_LAUNCH();
    gl_prefetch(pf, blockIdx.x * gridDim.y + blockIdx.y, gridDim.x * gridDim.y);
    PDL_WAIT();
    const int t = blockIdx.x, hd = blockIdx.y, lane = threadIdx.x, p = *pos + t;
    const float *src = qkvg + (int64_t)t * GL_QKVG + (hd < GL_NH ? hd * GL_HD : GL_QD + (hd - GL_NH) * GL_HD);
    float4 v = ((const float4 *)src)[lane];
    if (ys) v = add4(v, ((const float4 *)(src + ys))[lane]);   // a two-slice GEMV's second partial
    const float r = rsqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) / GL_HD + GL_EPS);
    const float4 w = ((const float4 *)(hd < GL_NH ? q_norm : k_norm))[lane];
    v.x *= r * w.x; v.y *= r * w.y; v.z *= r * w.z; v.w *= r * w.w;
    if (rope) { gl_rot(v.x, v.y, p, 2 * lane); gl_rot(v.z, v.w, p, 2 * lane + 1); }
    __half2 lo = __floats2half2_rn(v.x, v.y), hi = __floats2half2_rn(v.z, v.w);
    uint2 u = make_uint2(*(uint32_t *)&lo, *(uint32_t *)&hi);
    if (hd < GL_NH) {
        *(uint2 *)(qh + ((int64_t)t * GL_NH + hd) * GL_HD + 4 * lane) = u;
        return;
    }
    const int g = hd - GL_NH;
    const int64_t row = ((int64_t)(p % ring) * GL_NKV + g) * GL_HD;
    if (kv4) {   // NVFP4 cache (the global layers with GLIMMER_KV4)
        float4 vv = ((const float4 *)(qkvg + (int64_t)t * GL_QKVG + GL_QD + GL_KVD + g * GL_HD))[lane];
        if (ys) vv = add4(vv, ((const float4 *)(qkvg + ys + (int64_t)t * GL_QKVG + GL_QD + GL_KVD + g * GL_HD))[lane]);
        kv4_write((uint8_t *)Kc, ring, p % ring, g, lane, v);
        kv4_write((uint8_t *)Vc, ring, p % ring, g, lane, vv);
        return;
    }
    *(uint2 *)(Kc + row + 4 * lane) = u;
    float4 vv = ((const float4 *)(qkvg + (int64_t)t * GL_QKVG + GL_QD + GL_KVD + g * GL_HD))[lane];
    if (ys) vv = add4(vv, ((const float4 *)(qkvg + ys + (int64_t)t * GL_QKVG + GL_QD + GL_KVD + g * GL_HD))[lane]);
    lo = __floats2half2_rn(vv.x, vv.y); hi = __floats2half2_rn(vv.z, vv.w);
    *(uint2 *)(Vc + row + 4 * lane) = make_uint2(*(uint32_t *)&lo, *(uint32_t *)&hi);
}
extern "C" void gl_qk_prep(const float *qkvg, int64_t ys, const float *q_norm, const float *k_norm, const int *pos, int rope, void *Kc,
                           void *Vc, int ring, int kv4, void *qh, int T, GlPf pf, cudaStream_t st) {
    launch(gl_qk_prep_k, dim3(T, GL_NH + GL_NKV), dim3(32), st, qkvg, ys, q_norm, k_norm, pos, rope, (__half *)Kc, (__half *)Vc, ring, kv4,
           (__half *)qh, pf);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention. Block (split s, kv head g, group of NW rows); warp w = row t0 + w, i.e. the 16 query heads of kv head g
// of one token: one m16 tile of mma.sync m16n8k16 (fp16 in, fp32 accumulate), and all 16 rows share the token's mask.
// The block's key range is the union of its rows' ranges (local: p - 2047 .. p; global: 0 .. p), cut into 32-key
// tiles; split s takes a contiguous run of ceil(tiles / gridDim.x) of them, computed on the device from *pos so that
// one captured graph serves every position. A tile of K and V (fp16, padded rows) is staged in shared memory once for
// the block's rows. Per tile and warp: S = Q K^T (4 n8 tiles x 8 k16 steps), masked and scaled into the log2 domain,
// online softmax (FlashAttention-2: the row max / sum shared by the 4 lanes of a row), then O += P V with P reused
// from S's accumulator registers as the A fragments and V's fragments by ldmatrix.trans. Each split writes its
// normalized output with its max and sum ([split][t][head][130]); gl_merge_k combines the splits.
// K and V are fp16 rather than jade's bf16: k is RMS-normalized (|k_i| <= sqrt(128)), q is 3.87 times that, and v
// stays far below fp16's range, so fp16's 3 extra mantissa bits are free precision.
// ---------------------------------------------------------------------------------------------------------------
#define AT_KT 32
#define AT_LD 136   // padded smem row (halves): 68 words, so the 8 rows of a fragment load fall in distinct banks
__device__ __forceinline__ void mma_f16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t *)&h;
}
__global__ void __launch_bounds__(256) gl_attn_k(const __half *q, const __half *Kc, const __half *Vc, int ring, int kv4, const int *pos,
                                                int local, int tps, float *part, int T, GlPf pf) {
    __shared__ __align__(16) __half Kb[2][AT_KT * AT_LD], Vb[2][AT_KT * AT_LD];   // two tile buffers (cp.async, one ahead)
    PDL_LAUNCH();
    gl_prefetch(pf, (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x, gridDim.x * gridDim.y * gridDim.z);
    PDL_WAIT();
    const int s = blockIdx.x, gkv = blockIdx.y, nw = blockDim.x / WARP;
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, tq = lane & 3;
    const int t0 = blockIdx.z * nw, tlast = min(T, t0 + nw) - 1;   // (warps past T only help stage the tiles)
    const int p0 = *pos, hi = p0 + tlast, lo = local ? max(0, p0 + t0 - (GL_WIN - 1)) : 0;
    // tiles and splits at absolute key positions: tile k holds keys 32k .. 32k + 31, split group j tiles j tps ..
    // (j tps + tps - 1). A row's partition then depends on its position only, not on the window it is computed in
    // (its width T or first row): every window gives a row the same bits, so a speculative pass verifies exactly what
    // a one-row step would have computed. The block's splits start at the group of its first tile.
    // (tps = 0: the global layers' growing groups, gl_gsplit_*)
    const int tlo = lo / AT_KT, thi = hi / AT_KT, sg = (tps ? tlo / tps : gl_gsplit_of(tlo)) + s;
    const int kbeg = max(tlo, tps ? sg * tps : gl_gsplit_start(sg)), kend = min(thi + 1, tps ? sg * tps + tps : gl_gsplit_start(sg + 1));
    const int t = t0 + w;
    const bool valid = t < T;
    const int pt = p0 + t, lt = local ? max(0, pt - (GL_WIN - 1)) : 0;
    // tile kt's K and V into buffer b: 16-byte cp.async per thread, zero-filled outside the block's keys lo .. hi (V must
    // not be NaN under p = 0)
    auto stage = [&](int kt, int b) {
        for (int i = threadIdx.x; i < 2 * AT_KT * 16; i += blockDim.x) {
            const int which = i / (AT_KT * 16), r = i % (AT_KT * 16), key = r / 16, c = r % 16, kp = kt * AT_KT + key;
            const bool in = kp <= hi && kp >= lo;
            const __half *src = (which ? Vc : Kc) + ((int64_t)((in ? kp : 0) % ring) * GL_NKV + gkv) * GL_HD + c * 8;
            const uint32_t dst = (uint32_t)__cvta_generic_to_shared((which ? Vb[b] : Kb[b]) + key * AT_LD + c * 8);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(in ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // NVFP4 cache: a tile is 2 x 32 x 8 blocks of 16 dimensions, 2 a thread, loaded into registers one tile ahead
    // (before the current tile's math) and dequantized into the other buffer after it
    Kv4 pre[2];
    bool pin[2];
    auto ldk = [&](int kt) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int i = threadIdx.x + k * 256, which = i / (AT_KT * 8), r = i % (AT_KT * 8), key = r / 8, j = r % 8, kp = kt * AT_KT + key;
            pin[k] = kp <= hi && kp >= lo;
            pre[k] = kv4_load((const uint8_t *)(which ? Vc : Kc), ring, pin[k] ? kp % ring : 0, gkv, j);
        }
    };
    auto stk = [&](int b) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int i = threadIdx.x + k * 256, which = i / (AT_KT * 8), r = i % (AT_KT * 8), key = r / 8, j = r % 8;
            kv4_store((which ? Vb[b] : Kb[b]) + key * AT_LD + j * 16, pre[k], pin[k]);
        }
    };
    if (kbeg < kend) {
        if (kv4) { ldk(kbeg); stk(0); }
        else stage(kbeg, 0);
    }
    uint32_t qa[8][4];
    if (valid) {
        const __half *qb = q + ((int64_t)t * GL_NH + gkv * 16) * GL_HD;
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            qa[kk][0] = *(const uint32_t *)(qb + g * GL_HD + 16 * kk + 2 * tq);
            qa[kk][1] = *(const uint32_t *)(qb + (g + 8) * GL_HD + 16 * kk + 2 * tq);
            qa[kk][2] = *(const uint32_t *)(qb + g * GL_HD + 16 * kk + 8 + 2 * tq);
            qa[kk][3] = *(const uint32_t *)(qb + (g + 8) * GL_HD + 16 * kk + 8 + 2 * tq);
        }
    }
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
    const float sc = 1.4426950408889634f * 0.08838834764831845f;   // log2(e) / sqrt(128)
    for (int kt = kbeg; kt < kend; kt++) {
        const int kb = kt * AT_KT, b = (kt - kbeg) & 1;
        if (kv4) {
            if (kt + 1 < kend) ldk(kt + 1);
        } else if (kt + 1 < kend) {   // the next tile into the other buffer (free: the barrier at the end of the last step)
            stage(kt + 1, b ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // tile kt is in buffer b for every thread
        const __half *Ks = Kb[b], *Vs = Vb[b];
        if (!valid || kb > pt || kb + AT_KT - 1 < lt) {   // no key of this tile for this row (warp-uniform)
            if (kv4 && kt + 1 < kend) stk(b ^ 1);
            __syncthreads();
            continue;
        }
        float sv[4][4];
#pragma unroll
        for (int n = 0; n < 4; n++) {
            sv[n][0] = sv[n][1] = sv[n][2] = sv[n][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const __half *kr = Ks + (8 * n + g) * AT_LD + 16 * kk + 2 * tq;
                mma_f16(sv[n], qa[kk], *(const uint32_t *)kr, *(const uint32_t *)(kr + 8));
            }
        }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int kp = kb + 8 * n + 2 * tq + (e & 1);
                const float v = kp <= pt && kp >= lt ? sv[n][e] * sc : -INFINITY;
                sv[n][e] = v;
                mx[e >> 1] = fmaxf(mx[e >> 1], v);
            }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            const float mn = fmaxf(mrow[r], mx[r]);
            const float alpha = mn == -INFINITY ? 1.f : exp2f(mrow[r] - mn);
            mrow[r] = mn;
            lrow[r] *= alpha;
#pragma unroll
            for (int n = 0; n < 16; n++) { acc[n][2 * r] *= alpha; acc[n][2 * r + 1] *= alpha; }
        }
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float m = mrow[e >> 1];
                const float p = m == -INFINITY ? 0.f : exp2f(sv[n][e] - m);
                lrow[e >> 1] += p;
                sv[n][e] = p;
            }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            uint32_t a[4] = {pack_h2(sv[2 * j][0], sv[2 * j][1]), pack_h2(sv[2 * j][2], sv[2 * j][3]),
                             pack_h2(sv[2 * j + 1][0], sv[2 * j + 1][1]), pack_h2(sv[2 * j + 1][2], sv[2 * j + 1][3])};
            const __half *vrow = Vs + (16 * j + ((lane >> 3) & 1) * 8 + (lane & 7)) * AT_LD + (lane >> 4) * 8;
#pragma unroll
            for (int nn = 0; nn < 8; nn++) {
                uint32_t b0, b1, b2, b3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(vrow + nn * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma_f16(acc[2 * nn], a, b0, b1);
                mma_f16(acc[2 * nn + 1], a, b2, b3);
            }
        }
        if (kv4 && kt + 1 < kend) stk(b ^ 1);   // (buffer b ^ 1: every warp was done with it at the last barrier)
        __syncthreads();   // every warp is done with buffer b before it is staged again
    }
    if (!valid) return;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 1);
        lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 2);
        const int h = gkv * 16 + g + 8 * r;
        float *o = part + (((int64_t)s * T + t) * GL_NH + h) * (GL_HD + 2);
        const float inv = lrow[r] > 0.f ? 1.f / lrow[r] : 0.f;
#pragma unroll
        for (int n = 0; n < 16; n++) *(float2 *)(o + 8 * n + 2 * tq) = make_float2(acc[n][2 * r] * inv, acc[n][2 * r + 1] * inv);
        if (tq == 0) { o[GL_HD] = mrow[r]; o[GL_HD + 1] = lrow[r]; }
    }
}
// combine the splits of (row t, head h), times sigmoid(gate), quantized for o_proj (and in fp32 to out if set). The
// splits' maxima and sums are loaded for all splits at once (unrolled), then their outputs: two round trips.
__global__ void __launch_bounds__(128) gl_merge_k(const float *part, int NS, int T, const float *qkvg, int64_t gys, QX xq, float *out,
                                                 __half *oh) {
    PDL_ENTRY();
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float gate = qkvg[(int64_t)t * GL_QKVG + GL_GOFF + h * GL_HD + d];
    if (gys) gate += qkvg[gys + (int64_t)t * GL_QKVG + GL_GOFF + h * GL_HD + d];
    const float *pt = part + ((int64_t)t * GL_NH + h) * (GL_HD + 2);
    const int64_t ss = (int64_t)T * GL_NH * (GL_HD + 2);   // split stride
    float M = -INFINITY;
#pragma unroll 8
    for (int s = 0; s < NS; s++) {
        const float2 ml = *(const float2 *)(pt + s * ss + GL_HD);
        if (ml.y > 0.f) M = fmaxf(M, ml.x);
    }
    float num = 0.f, den = 0.f;
#pragma unroll 8
    for (int s = 0; s < NS; s++) {
        const float2 ml = *(const float2 *)(pt + s * ss + GL_HD);
        const float o = pt[s * ss + d];
        if (ml.y > 0.f) {
            const float wgt = exp2f(ml.x - M) * ml.y;
            num += wgt * o;
            den += wgt;
        }
    }
    const float v = num / den / (1.f + __expf(-gate));
    if (out) out[(int64_t)t * GL_QD + h * GL_HD + d] = v;
    if (oh) oh[(int64_t)t * GL_QD + h * GL_HD + d] = __float2half_rn(v);
    quant32(v, xq, t, GL_QD, h * GL_HD + d);
}
// The decode merge for many splits: block (row t, head h), 8 warps; warp w takes the splits whose absolute group index
// (the attention block's first group sg0 + s, gl_attn_k's partition) is w mod 8, in increasing order, two passes (its
// maximum, then the weighted sum); lane l holds dimensions 4l .. 4l + 3. The 8 warps' partials are combined in warp
// order by warp 0, which applies the gate and writes the row's 128 values as fp32 (out), fp16 (oh) or int8 (xq).
// Every split lands in the same warp at the same place in its order whatever the window: width-invariant.
__global__ void __launch_bounds__(256) gl_merge2_k(const float *part, int NS, int T, const int *pos, int local, int tps, const float *qkvg,
                                                  int64_t gys, QX xq, float *out, __half *oh) {
    __shared__ float4 snum[8][WARP];
    __shared__ float2 sml[8];
    PDL_ENTRY();
    const int t = blockIdx.x, h = blockIdx.y, w = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    // the attention block's first split group (gl_attn_k: 8 rows a block)
    const int t0 = t / 8 * 8, lo = local ? max(0, *pos + t0 - (GL_WIN - 1)) : 0, tlo = lo / AT_KT;
    const int sg0 = tps ? tlo / tps : gl_gsplit_of(tlo);
    const float *pt = part + ((int64_t)t * GL_NH + h) * (GL_HD + 2);
    const int64_t ss = (int64_t)T * GL_NH * (GL_HD + 2);
    const int s1 = ((w - sg0) % 8 + 8) % 8;   // the first split of warp w
    float M = -INFINITY;
    for (int s = s1; s < NS; s += 8) {
        const float2 ml = *(const float2 *)(pt + s * ss + GL_HD);
        if (ml.y > 0.f) M = fmaxf(M, ml.x);
    }
    float4 num = make_float4(0.f, 0.f, 0.f, 0.f);
    float den = 0.f;
    for (int s = s1; s < NS; s += 8) {
        const float2 ml = *(const float2 *)(pt + s * ss + GL_HD);
        if (ml.y > 0.f) {
            const float wgt = exp2f(ml.x - M) * ml.y;
            const float2 a = *(const float2 *)(pt + s * ss + 4 * lane), b = *(const float2 *)(pt + s * ss + 4 * lane + 2);
            num.x += wgt * a.x; num.y += wgt * a.y; num.z += wgt * b.x; num.w += wgt * b.y;
            den += wgt;
        }
    }
    snum[w][lane] = num;
    if (lane == 0) sml[w] = make_float2(M, den);
    __syncthreads();
    if (w) return;
    float Mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; k++) if (sml[k].y > 0.f) Mx = fmaxf(Mx, sml[k].x);
    float4 n = make_float4(0.f, 0.f, 0.f, 0.f);
    float d = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++)
        if (sml[k].y > 0.f) {
            const float f = exp2f(sml[k].x - Mx);
            const float4 a = snum[k][lane];
            n.x += f * a.x; n.y += f * a.y; n.z += f * a.z; n.w += f * a.w;
            d += f * sml[k].y;
        }
    const float *gp = qkvg + (int64_t)t * GL_QKVG + GL_GOFF + h * GL_HD + 4 * lane;
    float4 g = ld4(gp);
    if (gys) g = add4(g, ld4(gp + gys));
    const float4 v = make_float4(n.x / d / (1.f + __expf(-g.x)), n.y / d / (1.f + __expf(-g.y)), n.z / d / (1.f + __expf(-g.z)),
                                 n.w / d / (1.f + __expf(-g.w)));
    const int64_t o = (int64_t)t * GL_QD + h * GL_HD + 4 * lane;
    if (out) *(float4 *)(out + o) = v;
    if (oh) {
        const __half2 lo2 = __floats2half2_rn(v.x, v.y), hi2 = __floats2half2_rn(v.z, v.w);
        *(uint2 *)(oh + o) = make_uint2(*(const uint32_t *)&lo2, *(const uint32_t *)&hi2);
    }
    if (xq.q) quant4(v, xq, t, GL_QD, h * GL_HD + 4 * lane);
}
// tps: 32-key tiles per split (a split group's size; nsplit groups from the block's first one must cover its keys)
extern "C" void gl_attention(const void *qh, const void *Kc, const void *Vc, int ring, const int *pos, int local, int nsplit, int tps,
                             float *part, const float *qkvg, QX xq, float *out, int T, GlPf pf, cudaStream_t st) {
    // 8 warps a block whatever T: a narrow window's block would otherwise stage every K/V tile with one or two warps
    const int nw = 8;
    launch(gl_attn_k, dim3(nsplit, GL_NKV, (T + nw - 1) / nw), dim3(nw * WARP), st, (const __half *)qh, (const __half *)Kc,
           (const __half *)Vc, ring, 0, pos, local, tps, part, T, pf);
    if (nsplit > 1)
        launch(gl_merge2_k, dim3(T, GL_NH), dim3(256), st, (const float *)part, nsplit, T, pos, local, tps, qkvg, (int64_t)0, xq, out,
               (__half *)NULL);
    else launch(gl_merge_k, dim3(T, GL_NH), dim3(GL_HD), st, (const float *)part, nsplit, T, qkvg, (int64_t)0, xq, out, (__half *)NULL);
}
extern "C" void gl_attn_splits(const void *qh, const void *Kc, const void *Vc, int ring, int kv4, const int *pos, int local, int nsplit,
                               int tps, float *part, int T, GlPf pf, cudaStream_t st) {
    const int nw = 8;
    launch(gl_attn_k, dim3(nsplit, GL_NKV, (T + nw - 1) / nw), dim3(nw * WARP), st, (const __half *)qh, (const __half *)Kc,
           (const __half *)Vc, ring, kv4, pos, local, tps, part, T, pf);
}
// the merge for the NVFP4 path: one block of 1024 threads a row (head h = warp, 4 dimensions a lane), the splits
// combined as gl_merge_k does, times sigmoid(gate) (gys: the gate's second partial, 0: none), then the row as XH
__global__ void __launch_bounds__(1024) gl_merge_h_k(const float *part, int NS, int T, const float *qkvg, int64_t gys, XH o) {
    PDL_ENTRY();
    const int t = blockIdx.x, h = threadIdx.x / WARP, d = 4 * (threadIdx.x % WARP);
    const float *gp = qkvg + (int64_t)t * GL_QKVG + GL_GOFF + h * GL_HD + d;
    float4 gate = ld4(gp);
    if (gys) gate = add4(gate, ld4(gp + gys));
    const float *pt = part + ((int64_t)t * GL_NH + h) * (GL_HD + 2);
    const int64_t ss = (int64_t)T * GL_NH * (GL_HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < NS; s++) {
        const float2 ml = *(const float2 *)(pt + s * ss + GL_HD);
        if (ml.y > 0.f) M = fmaxf(M, ml.x);
    }
    float4 num = make_float4(0.f, 0.f, 0.f, 0.f);
    float den = 0.f;
    for (int s = 0; s < NS; s++) {
        const float2 ml = *(const float2 *)(pt + s * ss + GL_HD);
        if (ml.y > 0.f) {
            const float wgt = exp2f(ml.x - M) * ml.y;
            const float2 a = *(const float2 *)(pt + s * ss + d), b = *(const float2 *)(pt + s * ss + d + 2);
            num.x += wgt * a.x; num.y += wgt * a.y; num.z += wgt * b.x; num.w += wgt * b.y;
            den += wgt;
        }
    }
    const float4 v = make_float4(num.x / den / (1.f + __expf(-gate.x)), num.y / den / (1.f + __expf(-gate.y)),
                                 num.z / den / (1.f + __expf(-gate.z)), num.w / den / (1.f + __expf(-gate.w)));
    const int c = h * GL_HD + d;
    GlOut go = {};
    go.kind = GO_XH;
    go.h = o;
    row_out<32, 1>(&v, &c, go, t, GL_QD);
}
// the merge into unscaled fp16 rows (decode windows of the NVFP4 path); gys: the gate's second partial (0: none)
extern "C" void gl_merge_f(const float *part, int nsplit, const int *pos, int local, int tps, const float *qkvg, int64_t gys, uint16_t *out,
                           int T, cudaStream_t st) {
    const QX none = {NULL, NULL, NULL};
    launch(gl_merge2_k, dim3(T, GL_NH), dim3(256), st, part, nsplit, T, pos, local, tps, qkvg, gys, none, (float *)NULL, (__half *)out);
}
extern "C" void gl_merge_h(const float *part, int nsplit, const float *qkvg, int64_t gys, XH o, int T, cudaStream_t st) {
    launch(gl_merge_h_k, dim3(T), dim3(1024), st, part, nsplit, T, qkvg, gys, o);
}
// Reference attention for A/B checks (GLIMMER_ATT_REF=1): one warp per (row, head), keys one at a time in fp32 with
// natural-log online softmax, the same fp16 inputs. Slow; written for being obviously right.
__global__ void gl_attn_ref_k(const __half *q, const __half *Kc, const __half *Vc, int ring, const int *pos, int local, float *part, int T) {
    PDL_ENTRY();
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, g = h / 16;
    const int pt = *pos + t, lt = local ? max(0, pt - (GL_WIN - 1)) : 0;
    float qv[4], o[4] = {0.f, 0.f, 0.f, 0.f}, m = -INFINITY, l = 0.f;
    for (int i = 0; i < 4; i++) qv[i] = __half2float(q[((int64_t)t * GL_NH + h) * GL_HD + 4 * lane + i]);
    for (int kp = lt; kp <= pt; kp++) {
        const int64_t row = ((int64_t)(kp % ring) * GL_NKV + g) * GL_HD + 4 * lane;
        float s = 0.f;
        for (int i = 0; i < 4; i++) s += qv[i] * __half2float(Kc[row + i]);
        s = warp_sum(s) * 0.08838834764831845f;
        const float mn = fmaxf(m, s), a = expf(m - mn), p = expf(s - mn);
        l = l * a + p;
        for (int i = 0; i < 4; i++) o[i] = o[i] * a + p * __half2float(Vc[row + i]);
        m = mn;
    }
    float *dst = part + ((int64_t)t * GL_NH + h) * (GL_HD + 2);
    for (int i = 0; i < 4; i++) dst[4 * lane + i] = o[i] / l;
    if (lane == 0) { dst[GL_HD] = m * 1.4426950408889634f; dst[GL_HD + 1] = l; }
}
extern "C" void gl_attention_ref(const void *qh, const void *Kc, const void *Vc, int ring, const int *pos, int local, float *part,
                                 const float *qkvg, QX xq, float *out, int T, cudaStream_t st) {
    launch(gl_attn_ref_k, dim3(T, GL_NH), dim3(32), st, (const __half *)qh, (const __half *)Kc, (const __half *)Vc, ring, pos, local, part, T);
    launch(gl_merge_k, dim3(T, GL_NH), dim3(GL_HD), st, (const float *)part, 1, T, qkvg, (int64_t)0, xq, out, (__half *)NULL);
}

// ---------------------------------------------------------------------------------------------------------------
// Logits and helpers
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float gl_cap(float x) { return GL_SOFTCAP * tanhf(x * (GL_LOGIT_MUL / GL_SOFTCAP)); }
__global__ void gl_softcap_k(float *x, int64_t n) {
    PDL_ENTRY();
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) x[i] = gl_cap(x[i]);
}
extern "C" void gl_softcap(float *logits, int64_t n, cudaStream_t st) {
    launch(gl_softcap_k, dim3((unsigned)((n + 255) / 256)), dim3(256), st, logits, n);
}
// per row of raw lm_head outputs: softcap, then -log softmax at the target and the argmax (ties: lowest id)
__global__ void __launch_bounds__(256) gl_nll_k(const float *logits, const int *target, float *nll, int *top1) {
    PDL_ENTRY();
    __shared__ float rv[8];
    __shared__ int ri[8];
    const int64_t r = blockIdx.x;
    const float *x = logits + r * GL_VOCAB;
    float mx = -INFINITY;
    int mi = 0;
    for (int i = threadIdx.x; i < GL_VOCAB; i += 256) {
        const float v = gl_cap(x[i]);
        if (v > mx) { mx = v; mi = i; }
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, mx, o);
        const int oi = __shfl_xor_sync(0xffffffff, mi, o);
        if (ov > mx || (ov == mx && oi < mi)) { mx = ov; mi = oi; }
    }
    if (threadIdx.x % WARP == 0) { rv[threadIdx.x / WARP] = mx; ri[threadIdx.x / WARP] = mi; }
    __syncthreads();
    mx = rv[0]; mi = ri[0];
    for (int k = 1; k < 8; k++) if (rv[k] > mx || (rv[k] == mx && ri[k] < mi)) { mx = rv[k]; mi = ri[k]; }
    float s = 0.f;
    for (int i = threadIdx.x; i < GL_VOCAB; i += 256) s += expf(gl_cap(x[i]) - mx);
    s = block_sum256(s);
    if (threadIdx.x == 0) {
        nll[r] = logf(s) + mx - gl_cap(x[target[r]]);
        if (top1) top1[r] = mi;
    }
}
extern "C" void gl_nll(const float *logits, const int *target, int rows, float *nll, int *top1, cudaStream_t st) {
    launch(gl_nll_k, dim3(rows), dim3(256), st, logits, target, nll, top1);
}
__global__ void __launch_bounds__(256) gl_rownorm_k(const float *h, float *out) {
    PDL_ENTRY();
    float ss = 0.f;
    for (int c = threadIdx.x; c < GL_HID; c += 256) { const float v = h[(int64_t)blockIdx.x * GL_HID + c]; ss += v * v; }
    ss = block_sum256(ss);
    if (threadIdx.x == 0) out[blockIdx.x] = sqrtf(ss);
}
extern "C" void gl_rownorm(const float *h, int T, float *out, cudaStream_t st) { launch(gl_rownorm_k, dim3(T), dim3(256), st, h, out); }
__global__ void gl_set_int_k(int *p, int v) { PDL_ENTRY(); *p = v; }
__global__ void gl_add_int_k(int *p, int v) { PDL_ENTRY(); *p += v; }
extern "C" void gl_set_int(int *p, int v, cudaStream_t st) { launch(gl_set_int_k, dim3(1), dim3(1), st, p, v); }
extern "C" void gl_add_int(int *p, int v, cudaStream_t st) { launch(gl_add_int_k, dim3(1), dim3(1), st, p, v); }

// ---------------------------------------------------------------------------------------------------------------
// DFlash-2 drafter (glimmer_draft.c). A draft is one block of GD_BLOCK rows (the pending token and 15 mask tokens) at
// positions p .. p + 15 through 5 layers of the target's width; the drafter's K/V of the context (positions < p) come
// from the target's taps (gd_tap, inside the verify windows and the prefill). Shapes and the computation follow vLLM's
// qwen3_dflash2.py (the reference the checkpoint ships for) and llama.cpp's dflash2.cpp, which agree.
// ---------------------------------------------------------------------------------------------------------------
// the target's token rows, raw: the drafter shares the embedding module, not the target's weightless norm after it
__global__ void __launch_bounds__(256) gd_embed_k(const uint8_t *table, const int *ids, float *h) {
    PDL_ENTRY();
    const int t = blockIdx.x;
    const uint8_t *row = table + (int64_t)ids[t] * (GL_HID / 256 * 144);
#pragma unroll
    for (int i = 0; i < GL_NCOL; i++) h[(int64_t)t * GL_HID + i * 256 + threadIdx.x] = deq_q4k(row, i * 256 + threadIdx.x);
}
extern "C" void gd_embed(const uint8_t *table, const int *ids, float *h, int T, cudaStream_t st) {
    launch(gd_embed_k, dim3(T), dim3(256), st, table, ids, h);
}
// tap k of rows 0 .. T - 1 of h (the residual after a tap layer) into the int8 taps rows: columns k * 6656 .. of 33280
__global__ void __launch_bounds__(GL_NT) gd_tap_k(const float *h, QX taps, int k) {
    PDL_ENTRY();
    const int64_t t = blockIdx.x;
#pragma unroll
    for (int i = 0; i < GL_NC; i++) {
        const int c = i * GL_NT + threadIdx.x;
        quant32(h[t * GL_HID + c], taps, t, GD_TAPW, k * GL_HID + c);
    }
}
extern "C" void gd_tap(const float *h, int T, QX taps, int k, cudaStream_t st) { launch(gd_tap_k, dim3(T), dim3(GL_NT), st, h, taps, k); }
// v = sum of nx partials of x (xs floats apart; a GEMV's K slices, in order); res = v if set; out = rms(v) * w (eps
// 1e-5) in fp32 if set and as int8 into xq. One block per row, the row kernels' float4 layout (gl_add_norm_quant_k).
__global__ void __launch_bounds__(GL_NT) gd_rms_k(const float *x, int nx, int64_t xs, float *res, const float *w, float *out, QX xq) {
    PDL_LAUNCH();
    const int c0 = 4 * threadIdx.x, c1 = GL_H2 + c0;
    const float4 w0 = ld4(w + c0), w1 = ld4(w + c1);
    PDL_WAIT();
    const int64_t t = blockIdx.x;
    const float *xr = x + t * GL_HID;
    float4 a0 = ld4(xr + c0), a1 = ld4(xr + c1);
    for (int k = 1; k < nx; k++) { a0 = add4(a0, ld4(xr + k * xs + c0)); a1 = add4(a1, ld4(xr + k * xs + c1)); }
    const float r = rsqrtf(block_sum<GL_NT / WARP>(sq4(a0) + sq4(a1)) / GL_HID + GL_EPS);
    if (res) { *(float4 *)(res + t * GL_HID + c0) = a0; *(float4 *)(res + t * GL_HID + c1) = a1; }
    const float4 y0 = make_float4(a0.x * r * w0.x, a0.y * r * w0.y, a0.z * r * w0.z, a0.w * r * w0.w);
    const float4 y1 = make_float4(a1.x * r * w1.x, a1.y * r * w1.y, a1.z * r * w1.z, a1.w * r * w1.w);
    if (out) { *(float4 *)(out + t * GL_HID + c0) = y0; *(float4 *)(out + t * GL_HID + c1) = y1; }
    quant4(y0, xq, t, GL_HID, c0);
    quant4(y1, xq, t, GL_HID, c1);
}
extern "C" void gd_rms(const float *x, int nx, int64_t xs, float *res, const float *w, float *out, QX xq, int T, cudaStream_t st) {
    launch(gd_rms_k, dim3(T), dim3(GL_NT), st, x, nx, xs, res, w, out, xq);
}
// The grouped dynamic conv over a block's rows (2 taps, groups of 16 channels; row r % 16 is the in-block position):
//   out[r, c] = (base[side, 0, c] + d[r, side, 0, g]) x[r, c] + [r % 16 >= 1] (base[side, 1, c] + d[r, side, 1, g]) x[r - 1, c]
// d: the kernel projection of the sub-block's normed input, [row][side][tap][group] (1664). Input side (0) here; the
// output side (1) is gd_conv_rms. The row kernels' float4 layout: a thread's 4 columns share one group.
__device__ __forceinline__ float4 gd_conv4(const float *base, const float *dr, int side, int c, float4 x, float4 xp, bool prev) {
    const float4 b0 = ld4(base + 2 * side * GL_HID + c), b1 = ld4(base + (2 * side + 1) * GL_HID + c);
    const float d0 = dr[2 * side * GD_GROUPS + c / 16], d1 = dr[(2 * side + 1) * GD_GROUPS + c / 16];
    float4 a = make_float4((b0.x + d0) * x.x, (b0.y + d0) * x.y, (b0.z + d0) * x.z, (b0.w + d0) * x.w);
    if (prev) { a.x += (b1.x + d1) * xp.x; a.y += (b1.y + d1) * xp.y; a.z += (b1.z + d1) * xp.z; a.w += (b1.w + d1) * xp.w; }
    return a;
}
__global__ void __launch_bounds__(GL_NT) gd_conv_k(const float *x, const float *d, const float *base, float *out, QX xq) {
    PDL_ENTRY();
    const int64_t r = blockIdx.x;
    const bool prev = r % GD_BLOCK;
    const int c0 = 4 * threadIdx.x, c1 = GL_H2 + c0;
    const float4 x0 = ld4(x + r * GL_HID + c0), x1 = ld4(x + r * GL_HID + c1);
    const float4 p0 = prev ? ld4(x + (r - 1) * GL_HID + c0) : x0, p1 = prev ? ld4(x + (r - 1) * GL_HID + c1) : x1;
    const float4 a0 = gd_conv4(base, d + r * GD_CONVW, 0, c0, x0, p0, prev), a1 = gd_conv4(base, d + r * GD_CONVW, 0, c1, x1, p1, prev);
    *(float4 *)(out + r * GL_HID + c0) = a0;
    *(float4 *)(out + r * GL_HID + c1) = a1;
    quant4(a0, xq, r, GL_HID, c0);
    quant4(a1, xq, r, GL_HID, c1);
}
extern "C" void gd_conv(const float *x, const float *d, const float *base, float *out, QX xq, int T, cudaStream_t st) {
    launch(gd_conv_k, dim3(T), dim3(GL_NT), st, x, d, base, out, xq);
}
// the output-side conv of a sub-block (x: nx partial sums), the residual add and the next norm:
//   v = res + conv_1(x); res = v; out = rms(v) * w (fp32 if set, int8 into xq)
__global__ void __launch_bounds__(GL_NT) gd_conv_rms_k(const float *x, int nx, int64_t xs, const float *d, const float *base, float *res,
                                                      const float *w, float *out, QX xq) {
    PDL_LAUNCH();
    const int c0 = 4 * threadIdx.x, c1 = GL_H2 + c0;
    const float4 w0 = ld4(w + c0), w1 = ld4(w + c1);
    PDL_WAIT();
    const int64_t r = blockIdx.x;
    const bool prev = r % GD_BLOCK;
    float4 x0 = ld4(x + r * GL_HID + c0), x1 = ld4(x + r * GL_HID + c1), p0 = x0, p1 = x1;
    if (prev) { p0 = ld4(x + (r - 1) * GL_HID + c0); p1 = ld4(x + (r - 1) * GL_HID + c1); }
    for (int k = 1; k < nx; k++) {
        x0 = add4(x0, ld4(x + k * xs + r * GL_HID + c0));
        x1 = add4(x1, ld4(x + k * xs + r * GL_HID + c1));
        if (prev) { p0 = add4(p0, ld4(x + k * xs + (r - 1) * GL_HID + c0)); p1 = add4(p1, ld4(x + k * xs + (r - 1) * GL_HID + c1)); }
    }
    const float4 v0 = add4(ld4(res + r * GL_HID + c0), gd_conv4(base, d + r * GD_CONVW, 1, c0, x0, p0, prev));
    const float4 v1 = add4(ld4(res + r * GL_HID + c1), gd_conv4(base, d + r * GD_CONVW, 1, c1, x1, p1, prev));
    *(float4 *)(res + r * GL_HID + c0) = v0;
    *(float4 *)(res + r * GL_HID + c1) = v1;
    const float rr = rsqrtf(block_sum<GL_NT / WARP>(sq4(v0) + sq4(v1)) / GL_HID + GL_EPS);
    const float4 y0 = make_float4(v0.x * rr * w0.x, v0.y * rr * w0.y, v0.z * rr * w0.z, v0.w * rr * w0.w);
    const float4 y1 = make_float4(v1.x * rr * w1.x, v1.y * rr * w1.y, v1.z * rr * w1.z, v1.w * rr * w1.w);
    if (out) { *(float4 *)(out + r * GL_HID + c0) = y0; *(float4 *)(out + r * GL_HID + c1) = y1; }
    quant4(y0, xq, r, GL_HID, c0);
    quant4(y1, xq, r, GL_HID, c1);
}
extern "C" void gd_conv_rms(const float *x, int nx, int64_t xs, const float *d, const float *base, float *res, const float *w, float *out,
                            QX xq, int T, cudaStream_t st) {
    launch(gd_conv_rms_k, dim3(T), dim3(GL_NT), st, x, nx, xs, d, base, res, w, out, xq);
}
// Per-head RMSNorm (eps 1e-5) and NeoX RoPE (dims j and j + 64 rotate by p * theta^(-2j / 128), theta 5e5 as the
// target's local layers) of row r at position *pos + r, then the K/V writes (fp16, slot p mod GD_RING).
// layers == 0: a draft block's q / k / v rows ([q 4096 | k 1024 | v 1024]); q goes to qh [r][32][128] fp16, k / v to
// layer cache c.K[0] / c.V[0]. layers == 5: context rows of every layer ([k 1024 | v 1024] x 5) into c.K[i] / c.V[i].
// One warp per head; lane holds dims lane + 32 i.
__global__ void __launch_bounds__(32) gd_qk_k(const float *src, int64_t ld, int layers, const float *q_norm, GdCache c, const int *pos,
                                             __half *qh) {
    PDL_ENTRY();
    const int r = blockIdx.x, hd = blockIdx.y, lane = threadIdx.x, p = *pos + r;
    const float *x, *nw;
    int layer = 0, kh = 0;
    const bool is_q = layers == 0 && hd < GD_NQ;
    if (layers == 0) {
        kh = hd - GD_NQ;
        x = src + (int64_t)r * ld + (is_q ? hd * GL_HD : GD_NQ * GL_HD + kh * GL_HD);
        nw = is_q ? q_norm : c.kn[0];
    } else {
        layer = hd / GD_NKV;
        kh = hd % GD_NKV;
        x = src + (int64_t)r * ld + layer * GD_KV + kh * GL_HD;
        nw = c.kn[layer];
    }
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = x[lane + 32 * i];
    const float rr = rsqrtf(warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / GL_HD + GL_EPS);
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] *= rr * nw[lane + 32 * i];
    gl_rot(v[0], v[2], p, lane);
    gl_rot(v[1], v[3], p, lane + 32);
    if (is_q) {
#pragma unroll
        for (int i = 0; i < 4; i++) qh[((int64_t)r * GD_NQ + hd) * GL_HD + lane + 32 * i] = __float2half_rn(v[i]);
        return;
    }
    const int64_t row = ((int64_t)(p % GD_RING) * GD_NKV + kh) * GL_HD;
    __half *K = (__half *)c.K[layer], *V = (__half *)c.V[layer];
    const float *vx = x + GD_NKV * GL_HD;   // v follows the k heads
#pragma unroll
    for (int i = 0; i < 4; i++) {
        K[row + lane + 32 * i] = __float2half_rn(v[i]);
        V[row + lane + 32 * i] = __float2half_rn(vx[lane + 32 * i]);
    }
}
extern "C" void gd_qk(const float *src, int64_t ld, int layers, const float *q_norm, GdCache c, const int *pos, void *qh, int T, cudaStream_t st) {
    launch(gd_qk_k, dim3(T, layers ? layers * GD_NKV : GD_NQ + GD_NKV), dim3(32), st, src, ld, layers, q_norm, c, pos, (__half *)qh);
}
// Draft attention: the block's 16 rows attend (non-causally) to every block row and to the context keys of their own
// 2048-key window (row r at p + r: keys p + r - 2047 ..). Block (split, kv head), warp w = query head 4 kv + w over
// the 16 rows: one m16 tile of mma m16n8k16 (fp16 in, fp32 accumulate), as gl_attn_k does with a token's heads; the
// window bound is per row. Keys: the union lo = max(0, p - 2047) .. p + 15, in 32-key tiles split over gridDim.x.
__global__ void __launch_bounds__(128) gd_attn_k(const __half *q, const __half *Kc, const __half *Vc, const int *pos, float *part) {
    __shared__ __align__(16) __half Ks[AT_KT * AT_LD], Vs[AT_KT * AT_LD];
    PDL_ENTRY();
    const int s = blockIdx.x, NS = gridDim.x, kv = blockIdx.y;
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, tq = lane & 3, h = kv * (GD_NQ / GD_NKV) + w;
    const int p = *pos, hi = p + GD_BLOCK - 1, lo = max(0, p - (GL_WIN - 1));
    const int ntile = (hi - lo + AT_KT) / AT_KT, per = (ntile + NS - 1) / NS;
    const int kbeg = s * per, kend = min(ntile, kbeg + per);
    const int lr[2] = {max(0, p + g - (GL_WIN - 1)), max(0, p + g + 8 - (GL_WIN - 1))};
    uint32_t qa[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        qa[kk][0] = *(const uint32_t *)(q + ((int64_t)g * GD_NQ + h) * GL_HD + 16 * kk + 2 * tq);
        qa[kk][1] = *(const uint32_t *)(q + ((int64_t)(g + 8) * GD_NQ + h) * GL_HD + 16 * kk + 2 * tq);
        qa[kk][2] = *(const uint32_t *)(q + ((int64_t)g * GD_NQ + h) * GL_HD + 16 * kk + 8 + 2 * tq);
        qa[kk][3] = *(const uint32_t *)(q + ((int64_t)(g + 8) * GD_NQ + h) * GL_HD + 16 * kk + 8 + 2 * tq);
    }
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
    const float sc = 1.4426950408889634f * 0.08838834764831845f;   // log2(e) / sqrt(128)
    for (int kt = kbeg; kt < kend; kt++) {
        const int kb = lo + kt * AT_KT;
        __syncthreads();
        for (int i = threadIdx.x; i < 2 * AT_KT * 16; i += blockDim.x) {
            const int which = i / (AT_KT * 16), rr = i % (AT_KT * 16), key = rr / 16, cc = rr % 16, kp = kb + key;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (kp <= hi) val = *(const uint4 *)((which ? Vc : Kc) + ((int64_t)(kp % GD_RING) * GD_NKV + kv) * GL_HD + cc * 8);
            *(uint4 *)((which ? Vs : Ks) + key * AT_LD + cc * 8) = val;
        }
        __syncthreads();
        float sv[4][4];
#pragma unroll
        for (int n = 0; n < 4; n++) {
            sv[n][0] = sv[n][1] = sv[n][2] = sv[n][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const __half *kr = Ks + (8 * n + g) * AT_LD + 16 * kk + 2 * tq;
                mma_f16(sv[n], qa[kk], *(const uint32_t *)kr, *(const uint32_t *)(kr + 8));
            }
        }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int kp = kb + 8 * n + 2 * tq + (e & 1);
                const float v = kp <= hi && kp >= lr[e >> 1] ? sv[n][e] * sc : -INFINITY;
                sv[n][e] = v;
                mx[e >> 1] = fmaxf(mx[e >> 1], v);
            }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            const float mn = fmaxf(mrow[r], mx[r]);
            const float alpha = mn == -INFINITY ? 1.f : exp2f(mrow[r] - mn);
            mrow[r] = mn;
            lrow[r] *= alpha;
#pragma unroll
            for (int n = 0; n < 16; n++) { acc[n][2 * r] *= alpha; acc[n][2 * r + 1] *= alpha; }
        }
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float m = mrow[e >> 1];
                const float pr = m == -INFINITY ? 0.f : exp2f(sv[n][e] - m);
                lrow[e >> 1] += pr;
                sv[n][e] = pr;
            }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            uint32_t a[4] = {pack_h2(sv[2 * j][0], sv[2 * j][1]), pack_h2(sv[2 * j][2], sv[2 * j][3]),
                             pack_h2(sv[2 * j + 1][0], sv[2 * j + 1][1]), pack_h2(sv[2 * j + 1][2], sv[2 * j + 1][3])};
            const __half *vrow = Vs + (16 * j + ((lane >> 3) & 1) * 8 + (lane & 7)) * AT_LD + (lane >> 4) * 8;
#pragma unroll
            for (int nn = 0; nn < 8; nn++) {
                uint32_t b0, b1, b2, b3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(vrow + nn * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma_f16(acc[2 * nn], a, b0, b1);
                mma_f16(acc[2 * nn + 1], a, b2, b3);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 1);
        lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 2);
        const int row = g + 8 * r;
        float *o = part + (((int64_t)s * GD_BLOCK + row) * GD_NQ + h) * (GL_HD + 2);
        const float inv = lrow[r] > 0.f ? 1.f / lrow[r] : 0.f;
#pragma unroll
        for (int n = 0; n < 16; n++) *(float2 *)(o + 8 * n + 2 * tq) = make_float2(acc[n][2 * r] * inv, acc[n][2 * r + 1] * inv);
        if (tq == 0) { o[GL_HD] = mrow[r]; o[GL_HD + 1] = lrow[r]; }
    }
}
__global__ void __launch_bounds__(128) gd_merge_k(const float *part, int NS, float *out, QX xq) {
    PDL_ENTRY();
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < NS; s++) {
        const float *o = part + (((int64_t)s * GD_BLOCK + t) * GD_NQ + h) * (GL_HD + 2);
        if (o[GL_HD + 1] > 0.f) M = fmaxf(M, o[GL_HD]);
    }
    float num = 0.f, den = 0.f;
    for (int s = 0; s < NS; s++) {
        const float *o = part + (((int64_t)s * GD_BLOCK + t) * GD_NQ + h) * (GL_HD + 2);
        const float l = o[GL_HD + 1];
        if (l > 0.f) {
            const float wgt = exp2f(o[GL_HD] - M) * l;
            num += wgt * o[d];
            den += wgt;
        }
    }
    const float v = num / den;
    out[(int64_t)t * GL_QD + h * GL_HD + d] = v;
    quant32(v, xq, t, GL_QD, h * GL_HD + d);
}
extern "C" void gd_attention(const void *qh, const void *Kc, const void *Vc, const int *pos, float *part, float *out, QX xq, cudaStream_t st) {
    launch(gd_attn_k, dim3(GD_NS, GD_NKV), dim3(128), st, (const __half *)qh, (const __half *)Kc, (const __half *)Vc, pos, part);
    launch(gd_merge_k, dim3(GD_BLOCK, GD_NQ), dim3(GL_HD), st, (const float *)part, GD_NS, out, xq);
}
// Candidate selector, the greedy chain walk over the 15 slots: score[c] = unary[e][c] + <A[pred] * hid[e], B[cand[e][c]]>,
// pred = the anchor for slot 0, else the previous slot's pick (ties: the better-ranked candidate). out: 15 tokens and
// per slot the walk's softmax probability of its pick (the window policy's confidence).
__global__ void __launch_bounds__(GD_TOPK * WARP) gd_select_k(const float *unary, const int *cand, const float *hid, const __nv_bfloat16 *A,
                                                            const __nv_bfloat16 *B, const int *anchor, int *out_tok, float *out_conf) {
    PDL_ENTRY();
    __shared__ float score[GD_TOPK];
    __shared__ int pick;
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int pred = *anchor;
    for (int e = 0; e < GD_BLOCK - 1; e++) {
        const int c = cand[e * GD_TOPK + w];
        const __nv_bfloat16 *a = A + (int64_t)pred * GD_RANK, *b = B + (int64_t)c * GD_RANK;
        float s = 0.f;
        for (int i = lane; i < GD_RANK; i += WARP) s += __bfloat162float(a[i]) * hid[e * GD_RANK + i] * __bfloat162float(b[i]);
        s = warp_sum(s);
        if (lane == 0) score[w] = unary[e * GD_TOPK + w] + s;
        __syncthreads();
        if (threadIdx.x == 0) {
            int bi = 0;
            for (int i = 1; i < GD_TOPK; i++) if (score[i] > score[bi]) bi = i;
            float z = 0.f;
            for (int i = 0; i < GD_TOPK; i++) z += __expf(score[i] - score[bi]);
            pick = bi;
            out_tok[e] = cand[e * GD_TOPK + bi];
            out_conf[e] = 1.f / z;
        }
        __syncthreads();
        pred = cand[e * GD_TOPK + pick];
        __syncthreads();
    }
}
extern "C" void gd_select(const float *unary, const int *cand, const float *hid, const void *A, const void *B, const int *anchor, int *out_tok,
                          float *out_conf, cudaStream_t st) {
    launch(gd_select_k, dim3(1), dim3(GD_TOPK * WARP), st, unary, cand, hid, (const __nv_bfloat16 *)A, (const __nv_bfloat16 *)B, anchor,
           out_tok, out_conf);
}
