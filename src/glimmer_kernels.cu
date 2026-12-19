// glimmer_kernels.cu - the kernels of the Muse Glimmer 1.5 path that jade's Qwen4 kernels do not cover: the embedding
// (Q4_K rows + weightless RMSNorm), the fused residual / norm / int8-quantization steps between matmuls, QK-norm with
// RoPE and the K/V cache write, attention (GQA 16:1, sliding window or full, fp16 tensor cores), the merge of attention
// splits with the sigmoid output gate, and the logit softcap / NLL helpers. The matmuls themselves are jade's: k_gemv
// (decode windows, int8 activations) and k_pf_gemm (prefill chunks). Shapes are this model's (glimmer.h).
//
// Conventions as in kernels.cu: every kernel starts with PDL_ENTRY and is launched with programmatic dependent launch;
// no float atomics, every cross-thread sum in a fixed order, so a forward is bit-identical across runs.
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "glimmer.h"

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
// for the next matmul. One block per row; a thread keeps its 26 columns in registers across both reductions.
// y may come as ny partial sums (a GEMV's K slices, gl_gemv) ys floats apart, added here in slice order.
__global__ void __launch_bounds__(GL_NT) gl_add_norm_quant_k(float *h, const float *y, int ny, int64_t ys, const float *wpost,
                                                          const float *wnext, QX xq, float *xout) {
    PDL_ENTRY();
    const int64_t t = blockIdx.x;
    float v[GL_NC], ss = 0.f;
#pragma unroll
    for (int i = 0; i < GL_NC; i++) {
        const int64_t c = t * GL_HID + i * GL_NT + threadIdx.x;
        v[i] = y[c];
        for (int k = 1; k < ny; k++) v[i] += y[k * ys + c];
        ss += v[i] * v[i];
    }
    const float r1 = rsqrtf(block_sum<GL_NT / WARP>(ss) / GL_HID + GL_POST_EPS);
    ss = 0.f;
#pragma unroll
    for (int i = 0; i < GL_NC; i++) {
        const int c = i * GL_NT + threadIdx.x;
        v[i] = h[t * GL_HID + c] + v[i] * r1 * wpost[c];
        h[t * GL_HID + c] = v[i];
        ss += v[i] * v[i];
    }
    const float r2 = rsqrtf(block_sum<GL_NT / WARP>(ss) / GL_HID + GL_EPS);
#pragma unroll
    for (int i = 0; i < GL_NC; i++) {
        const int c = i * GL_NT + threadIdx.x;
        const float x = v[i] * r2 * wnext[c];
        if (xout) xout[t * GL_HID + c] = x;
        quant32(x, xq, t, GL_HID, c);
    }
}
extern "C" void gl_add_norm_quant(float *h, const float *y, int ny, int64_t ys, const float *wpost, const float *wnext, QX xq, float *xout,
                                  int T, cudaStream_t st) {
    launch(gl_add_norm_quant_k, dim3(T), dim3(GL_NT), st, h, y, ny, ys, wpost, wnext, xq, xout);
}

// ---------------------------------------------------------------------------------------------------------------
// QK-norm, RoPE and the cache write. Block (row t, head): heads 0..31 are queries (rms * q_norm, which the GGUF holds
// as qk_scale_factor 3.87), 32..33 the kv heads (k: rms * k_norm (ones); v: as is). Local layers rotate the
// interleaved pairs (2i, 2i + 1) by p * theta^(-2i / 128): the GGUF's q / k rows are permuted from the checkpoint's
// rotate-half layout into this one, and the permutation inside a head changes neither the norms nor q . k. The angle
// is the fp32 product p * inv_freq, as transformers computes it, and its sine / cosine are taken in double. One warp,
// 4 dimensions (two pairs) a lane.
// ---------------------------------------------------------------------------------------------------------------
__constant__ float gl_inv_freq[GL_HD / 2];
extern "C" void gl_set_rope(double theta) {
    float f[GL_HD / 2];
    for (int i = 0; i < GL_HD / 2; i++) f[i] = 1.0f / powf((float)theta, (float)(2 * i) / (float)GL_HD);
    cudaMemcpyToSymbol(gl_inv_freq, f, sizeof f);
}
__device__ __forceinline__ void gl_rot(float &x, float &y, int p, int i) {
    double s, c;
    sincos((double)__fmul_rn((float)p, gl_inv_freq[i]), &s, &c);
    const float cf = (float)c, sf = (float)s, a = x, b = y;
    x = a * cf - b * sf;
    y = a * sf + b * cf;
}
__global__ void __launch_bounds__(32) gl_qk_prep_k(const float *qkvg, const float *q_norm, const float *k_norm, const int *pos, int rope,
                                                  __half *Kc, __half *Vc, int ring, __half *qh) {
    PDL_ENTRY();
    const int t = blockIdx.x, hd = blockIdx.y, lane = threadIdx.x, p = *pos + t;
    const float *src = qkvg + (int64_t)t * GL_QKVG + (hd < GL_NH ? hd * GL_HD : GL_QD + (hd - GL_NH) * GL_HD);
    float4 v = ((const float4 *)src)[lane];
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
    *(uint2 *)(Kc + row + 4 * lane) = u;
    const float4 vv = ((const float4 *)(qkvg + (int64_t)t * GL_QKVG + GL_QD + GL_KVD + g * GL_HD))[lane];
    lo = __floats2half2_rn(vv.x, vv.y); hi = __floats2half2_rn(vv.z, vv.w);
    *(uint2 *)(Vc + row + 4 * lane) = make_uint2(*(uint32_t *)&lo, *(uint32_t *)&hi);
}
extern "C" void gl_qk_prep(const float *qkvg, const float *q_norm, const float *k_norm, const int *pos, int rope, void *Kc, void *Vc,
                           int ring, void *qh, int T, cudaStream_t st) {
    launch(gl_qk_prep_k, dim3(T, GL_NH + GL_NKV), dim3(32), st, qkvg, q_norm, k_norm, pos, rope, (__half *)Kc, (__half *)Vc, ring,
           (__half *)qh);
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
__global__ void __launch_bounds__(256) gl_attn_k(const __half *q, const __half *Kc, const __half *Vc, int ring, const int *pos, int local,
                                                float *part, int T) {
    __shared__ __align__(16) __half Ks[AT_KT * AT_LD], Vs[AT_KT * AT_LD];
    PDL_ENTRY();
    const int s = blockIdx.x, NS = gridDim.x, gkv = blockIdx.y, nw = blockDim.x / WARP;
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, tq = lane & 3;
    const int t0 = blockIdx.z * nw, tlast = min(T, t0 + nw) - 1;
    const int p0 = *pos, hi = p0 + tlast, lo = local ? max(0, p0 + t0 - (GL_WIN - 1)) : 0;
    const int ntile = (hi - lo + AT_KT) / AT_KT, per = (ntile + NS - 1) / NS;
    const int kbeg = s * per, kend = min(ntile, kbeg + per);
    const int t = t0 + w;
    const bool valid = t < T;
    const int pt = p0 + t, lt = local ? max(0, pt - (GL_WIN - 1)) : 0;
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
        const int kb = lo + kt * AT_KT;
        __syncthreads();   // every warp is done with the previous tile
        for (int i = threadIdx.x; i < 2 * AT_KT * 16; i += blockDim.x) {
            const int which = i / (AT_KT * 16), r = i % (AT_KT * 16), key = r / 16, c = r % 16, kp = kb + key;
            uint4 val = make_uint4(0, 0, 0, 0);   // keys past the block's last row: zeros (V must not be NaN under p = 0)
            if (kp <= hi) val = *(const uint4 *)((which ? Vc : Kc) + ((int64_t)(kp % ring) * GL_NKV + gkv) * GL_HD + c * 8);
            *(uint4 *)((which ? Vs : Ks) + key * AT_LD + c * 8) = val;
        }
        __syncthreads();
        if (!valid || kb > pt || kb + AT_KT - 1 < lt) continue;   // no key of this tile for this row (warp-uniform)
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
// combine the splits of (row t, head h), times sigmoid(gate), quantized for o_proj (and in fp32 to out if set)
__global__ void __launch_bounds__(128) gl_merge_k(const float *part, int NS, int T, const float *qkvg, QX xq, float *out) {
    PDL_ENTRY();
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < NS; s++) {
        const float *o = part + (((int64_t)s * T + t) * GL_NH + h) * (GL_HD + 2);
        if (o[GL_HD + 1] > 0.f) M = fmaxf(M, o[GL_HD]);
    }
    float num = 0.f, den = 0.f;
    for (int s = 0; s < NS; s++) {
        const float *o = part + (((int64_t)s * T + t) * GL_NH + h) * (GL_HD + 2);
        const float l = o[GL_HD + 1];
        if (l > 0.f) {
            const float wgt = exp2f(o[GL_HD] - M) * l;
            num += wgt * o[d];
            den += wgt;
        }
    }
    const float gate = qkvg[(int64_t)t * GL_QKVG + GL_GOFF + h * GL_HD + d];
    const float v = num / den / (1.f + __expf(-gate));
    if (out) out[(int64_t)t * GL_QD + h * GL_HD + d] = v;
    quant32(v, xq, t, GL_QD, h * GL_HD + d);
}
// rows of a launch: up to 8 rows (warps) a block
extern "C" void gl_attention(const void *qh, const void *Kc, const void *Vc, int ring, const int *pos, int local, int nsplit, float *part,
                             const float *qkvg, QX xq, float *out, int T, cudaStream_t st) {
    const int nw = T < 8 ? T : 8;
    launch(gl_attn_k, dim3(nsplit, GL_NKV, (T + nw - 1) / nw), dim3(nw * WARP), st, (const __half *)qh, (const __half *)Kc,
           (const __half *)Vc, ring, pos, local, part, T);
    launch(gl_merge_k, dim3(T, GL_NH), dim3(GL_HD), st, (const float *)part, nsplit, T, qkvg, xq, out);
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
    launch(gl_merge_k, dim3(T, GL_NH), dim3(GL_HD), st, (const float *)part, 1, T, qkvg, xq, out);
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
