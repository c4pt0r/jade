// glimmer_pfattn.cu - prefill attention of the Muse Glimmer path (FlashAttention-2 style, GQA 16:1).
//
// A work item is (12 query tokens, one K/V head): warp w takes token t0 + w, whose 16 query heads of that K/V head are
// exactly one m16 tile (fp16 q fragments in registers for the whole item). The item's key range (its tokens' causal
// ranges; on local layers each row's 2048-key window) is cut into 64-key tiles at absolute positions, K and V staged
// in shared memory one tile ahead (cp.async) for all 12 warps. Per tile and warp:
//   S = Q K^T          64 mma m16n8k16 with fp32 accumulation, K fragments by ldmatrix
//   softmax            masked only on tiles that cross a row's range; online max / sum in the log2 domain
//   O = O a + P V      P (times 2^-6) as fp16 A fragments straight from S's registers, V by ldmatrix.trans; the 64 keys
//                      of a tile summed with fp16 accumulation (twice the rate; |P V| / 64 <= max |v| keeps it in range),
//                      then folded into the fp32 O with the rescale: O = O alpha + 64 C
// Items are handed out by an atomic counter, the heaviest (latest tokens of a causal layer) first, to as many
// persistent blocks as there are SMs; every item is computed by one block whatever the order: deterministic.
// The output is gl_attn_k's split format with one split ([t][head][130]: normalized O, max, sum) for gl_merge_h.
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "glimmer.h"
#include "glimmer_nv4.cuh"

#define WARP 32
#define PA_NW 12          // tokens (warps) of an item
#define PA_KT 64          // keys of a tile
#define PA_LD 136         // halves a staged row (272 bytes: the 8 rows of an ldmatrix in distinct banks)
#define PA_BUF (2 * PA_KT * PA_LD)   // halves of one buffer: K then V
template <typename... KA, typename... A>
static void launch_smem(void (*k)(KA...), dim3 g, dim3 b, size_t smem, cudaStream_t st, A... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.stream = st; cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, (KA)a...);
}
__device__ __forceinline__ uint32_t s32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mma_f(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_hh(uint32_t *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s32(p)));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t *)&h;
}

__global__ void __launch_bounds__(PA_NW * WARP, 1) gl_pfa_k(const __half *q, const __half *Kc, const __half *Vc, int ring, int kv4,
                                                         const int *pos, int local, float *part, int T, unsigned *counter) {
    extern __shared__ __align__(16) __half smh[];
    __shared__ int item_s;
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, tq = lane & 3;
    const int nqb = (T + PA_NW - 1) / PA_NW, nitems = 2 * nqb, p0 = *pos;
    const float sc = 1.4426950408889634f * 0.08838834764831845f;   // log2(e) / sqrt(128)
    for (;;) {
        __syncthreads();   // (the previous item is done with item_s and the buffers)
        if (threadIdx.x == 0) item_s = (int)atomicAdd(counter, 1u);
        __syncthreads();
        const int it = item_s;
        if (it >= nitems) break;
        const int qb = nqb - 1 - it / 2, gkv = it % 2;   // the latest tokens (the most keys) first
        const int t0 = qb * PA_NW, tlast = min(T, t0 + PA_NW) - 1, t = t0 + w;
        const bool valid = t < T;
        const int pt = p0 + t, lt = local ? max(0, pt - (GL_WIN - 1)) : 0;
        const int lo = local ? max(0, p0 + t0 - (GL_WIN - 1)) : 0, hi = p0 + tlast;
        const int kbeg = lo / PA_KT, kend = hi / PA_KT + 1;
        auto stage = [&](int kt, int b) {   // tile kt's K and V into buffer b, zero outside the item's keys lo .. hi
            __half *dst0 = smh + b * PA_BUF;
            if (kv4) {   // NVFP4 cache: 16-dimension blocks dequantized into the tile (synchronous loads)
                for (int i = threadIdx.x; i < 2 * PA_KT * 8; i += PA_NW * WARP) {
                    const int which = i / (PA_KT * 8), r = i % (PA_KT * 8), key = r / 8, j = r % 8, kp = kt * PA_KT + key;
                    const bool in = kp <= hi && kp >= lo;
                    const Kv4 v = kv4_load((const uint8_t *)(which ? Vc : Kc), ring, in ? kp % ring : 0, gkv, j);
                    kv4_store(dst0 + which * PA_KT * PA_LD + key * PA_LD + j * 16, v, in);
                }
                return;
            }
            for (int i = threadIdx.x; i < 2 * PA_KT * 16; i += PA_NW * WARP) {
                const int which = i / (PA_KT * 16), r = i % (PA_KT * 16), key = r / 16, c = r % 16, kp = kt * PA_KT + key;
                const bool in = kp <= hi && kp >= lo;
                const __half *src = (which ? Vc : Kc) + ((int64_t)((in ? kp : 0) % ring) * GL_NKV + gkv) * GL_HD + c * 8;
                const uint32_t dst = s32(dst0 + which * PA_KT * PA_LD + key * PA_LD + c * 8);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(in ? 16 : 0) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        stage(kbeg, 0);
        uint32_t qa[8][4];
        if (valid) {
            const __half *qb_ = q + ((int64_t)t * GL_NH + gkv * 16) * GL_HD;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                qa[kk][0] = *(const uint32_t *)(qb_ + g * GL_HD + 16 * kk + 2 * tq);
                qa[kk][1] = *(const uint32_t *)(qb_ + (g + 8) * GL_HD + 16 * kk + 2 * tq);
                qa[kk][2] = *(const uint32_t *)(qb_ + g * GL_HD + 16 * kk + 8 + 2 * tq);
                qa[kk][3] = *(const uint32_t *)(qb_ + (g + 8) * GL_HD + 16 * kk + 8 + 2 * tq);
            }
        }
        float acc[16][4];
#pragma unroll
        for (int n = 0; n < 16; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
        float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
        // ldmatrix lanes: K (keys x dims, B of S = Q K^T): key (lane & 7) + 8 (lane >> 4), dims 8 ((lane >> 3) & 1);
        // V (keys x dims, B of P V, transposed): key (lane & 7) + 8 ((lane >> 3) & 1), dims 8 (lane >> 4)
        const int krow = (lane & 7) + 8 * (lane >> 4), kcol = 8 * ((lane >> 3) & 1);
        const int vrow = (lane & 7) + 8 * ((lane >> 3) & 1), vcol = 8 * (lane >> 4);
        for (int kt = kbeg; kt < kend; kt++) {
            const int kb = kt * PA_KT, b = (kt - kbeg) & 1;
            if (kt + 1 < kend) {
                stage(kt + 1, b ^ 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            const __half *Ks = smh + b * PA_BUF, *Vs = Ks + PA_KT * PA_LD;
            if (valid && kb <= pt && kb + PA_KT - 1 >= lt) {   // (warp-uniform)
                float s[8][4];
#pragma unroll
                for (int n = 0; n < 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
                // fp16 accumulation over 32 dimensions at a time (|q . k| over 32 dimensions stays far inside fp16's
                // range: |q_i| ~ 3.87, |k_i| ~ 1 after the QK-norm), each partial added to the fp32 scores
#pragma unroll
                for (int k2 = 0; k2 < 4; k2++)
#pragma unroll
                    for (int np = 0; np < 4; np++) {
                        uint32_t c[2][2] = {{0u, 0u}, {0u, 0u}};
#pragma unroll
                        for (int kh = 0; kh < 2; kh++) {
                            const int kk = 2 * k2 + kh;
                            uint32_t kf[4];
                            ldsm4(kf, Ks + (np * 16 + krow) * PA_LD + kk * 16 + kcol);
                            mma_hh(c[0], qa[kk], kf[0], kf[1]);
                            mma_hh(c[1], qa[kk], kf[2], kf[3]);
                        }
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const float2 c0 = __half22float2(*(const __half2 *)&c[h][0]), c1 = __half22float2(*(const __half2 *)&c[h][1]);
                            s[2 * np + h][0] += c0.x; s[2 * np + h][1] += c0.y; s[2 * np + h][2] += c1.x; s[2 * np + h][3] += c1.y;
                        }
                    }
                const bool edge = kb < lt || kb + PA_KT - 1 > pt;
                float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int n = 0; n < 8; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int kp = kb + 8 * n + 2 * tq + (e & 1);
                        const float v = !edge || (kp <= pt && kp >= lt) ? s[n][e] * sc : -INFINITY;
                        s[n][e] = v;
                        mx[e >> 1] = fmaxf(mx[e >> 1], v);
                    }
                float alpha[2];
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
                    mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
                    const float mn = fmaxf(mrow[r], mx[r]);   // finite: every tile reaching here holds a key of the row
                    alpha[r] = exp2f(mrow[r] - mn);
                    mrow[r] = mn;
                    lrow[r] *= alpha[r];
                }
#pragma unroll
                for (int n = 0; n < 8; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float p = exp2f(s[n][e] - mrow[e >> 1]);
                        lrow[e >> 1] += p;
                        s[n][e] = p * 0.015625f;   // 2^-6: the fp16 partial sums of 64 keys stay within max |v|
                    }
                uint32_t pa[4][4];   // P as the A fragments of the 4 16-key blocks
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    pa[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                    pa[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                    pa[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                    pa[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
                }
                // per 16 dimensions: the tile's 64 keys with fp16 accumulation, then into O with the rescale
#pragma unroll
                for (int nn = 0; nn < 8; nn++) {
                    uint32_t c[2][2] = {{0u, 0u}, {0u, 0u}};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        uint32_t vf[4];
                        ldsm4t(vf, Vs + (16 * j + vrow) * PA_LD + nn * 16 + vcol);
                        mma_hh(c[0], pa[j], vf[0], vf[1]);
                        mma_hh(c[1], pa[j], vf[2], vf[3]);
                    }
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        float *a = acc[2 * nn + h];
                        const float2 c0 = __half22float2(*(const __half2 *)&c[h][0]), c1 = __half22float2(*(const __half2 *)&c[h][1]);
                        a[0] = a[0] * alpha[0] + 64.f * c0.x;
                        a[1] = a[1] * alpha[0] + 64.f * c0.y;
                        a[2] = a[2] * alpha[1] + 64.f * c1.x;
                        a[3] = a[3] * alpha[1] + 64.f * c1.y;
                    }
                }
            }
            __syncthreads();   // every warp is done with buffer b before it is staged again
        }
        if (valid) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 1);
                lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 2);
                const int h = gkv * 16 + g + 8 * r;
                float *o = part + ((int64_t)t * GL_NH + h) * (GL_HD + 2);
                const float inv = lrow[r] > 0.f ? 1.f / lrow[r] : 0.f;
#pragma unroll
                for (int n = 0; n < 16; n++) *(float2 *)(o + 8 * n + 2 * tq) = make_float2(acc[n][2 * r] * inv, acc[n][2 * r + 1] * inv);
                if (tq == 0) { o[GL_HD] = mrow[r]; o[GL_HD + 1] = lrow[r]; }
            }
        }
    }
}
// the prefill chunk's attention (T rows at *pos) into part as one split; counter: a device word for the work queue
extern "C" void gl_pf_attention(const void *qh, const void *Kc, const void *Vc, int ring, int kv4, const int *pos, int local, float *part,
                                int T, unsigned *counter, cudaStream_t st) {
    static int nsm, init;
    const int smem = 2 * PA_BUF * 2;
    if (!init) {
        init = 1;
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
        cudaFuncSetAttribute(gl_pfa_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    cudaMemsetAsync(counter, 0, 4, st);
    const int items = 2 * ((T + PA_NW - 1) / PA_NW);
    launch_smem(gl_pfa_k, dim3(items < nsm ? items : nsm), dim3(PA_NW * WARP), smem, st, (const __half *)qh, (const __half *)Kc,
                (const __half *)Vc, ring, kv4, pos, local, part, T, counter);
}
