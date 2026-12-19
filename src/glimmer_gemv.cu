// glimmer_gemv.cu - the decode-window GEMV of the Muse Glimmer path: Q4_K weights times int8 activations (QX) for
// windows of 1..16 rows, on the tensor cores, at a cost that hardly depends on the width.
//
// A dense 30B step reads 14.9 GB of Q4_K weights, so a verify window of T rows should cost what one row costs. jade's
// generic GEMVs do not get there for this model (phase 1, RTX 5090: T = 1 12.9 ms, T = 8 21.7 ms, T = 16 29.6 ms):
// the dp4a kernel issues one more set of loads per activation row, and the tensor-core kernel loads its weight
// fragments straight from global memory (8 rows x 32 bytes an instruction), which chokes L1; K = 19968 (the FFN down
// projection) has no tensor-core path at all.
//
// gq_gemv_k follows jade's gemv_mmp_k (the Qwen4 path's Q8_0 / Q6_K kernel), for Q4_K:
//   - tokens in M: mma.sync m16n8k32 s8 with A = 16 activation rows (rows >= T are zero) and B = 8 weight rows, so a
//     tile is 8 weight rows and the instruction count does not depend on T;
//   - persistent: block b takes the tiles b, b + grid, ...; a tile's rows land in shared memory by bulk copies (TMA,
//     mbarrier-tracked), issued S tiles ahead, the first S before the grid-dependency wait (weights are constant);
//   - the K range is cut into slices of NW * SBW super-blocks (6656 columns, or all 4096). Warp w owns super-blocks
//     SBW w .. SBW w + SBW - 1 of the slice; their activation fragments (rows g and g + 8 of lane g = lane / 4) stay
//     in registers for the whole kernel, the activations' per-32 scales and sums (QX d, s) sit in shared memory;
//   - a Q4_K chunk of 32 columns is one m16n8k32: lane t takes the 8 bytes 8t .. 8t + 7 of the 32 quant bytes of its
//     sub-block pair (low or high nibbles), the same k order for A and B; the chunk's int32 products are scaled by
//     dx * d * sc and corrected by dmin * m * sum(x) (QX s) per (token, weight row), as k_gemv's Q4_K path does;
//   - the warps' partial sums meet in shared memory (double-buffered, one barrier a tile) and are added in warp order.
// A matrix wider than one slice (down: 3 slices of 6656; the drafter's fc: 5) writes one partial output per slice,
// y + slice * ys; its consumer adds them in slice order. No float atomics, every sum in a fixed order: deterministic.
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "glimmer.h"

#define WARP 32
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
__device__ __forceinline__ uint32_t gq_s32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void gq_mma(int *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// byte i of the 12 scale bytes held in three words
__device__ __forceinline__ int gq_b(uint32_t q0, uint32_t q1, uint32_t q2, int i) {
    const uint32_t w = i < 4 ? q0 : i < 8 ? q1 : q2;
    return (w >> (8 * (i & 3))) & 0xFF;
}
// Q4_K sub-block j's 6-bit scale and min (ggml's get_scale_min_k4)
__device__ __forceinline__ void gq_scmin(int j, uint32_t q0, uint32_t q1, uint32_t q2, int &sc, int &m) {
    if (j < 4) { sc = gq_b(q0, q1, q2, j) & 63; m = gq_b(q0, q1, q2, j + 4) & 63; }
    else {
        sc = (gq_b(q0, q1, q2, j + 4) & 0xF) | ((gq_b(q0, q1, q2, j - 4) >> 6) << 4);
        m = (gq_b(q0, q1, q2, j + 4) >> 4) | ((gq_b(q0, q1, q2, j) >> 6) << 4);
    }
}

template <int NW, int SBW, bool WIDE, int S>
struct GqLay {
    static constexpr int NSB = NW * SBW;   // super-blocks of a slice
    static constexpr int NCH = NSB * 8;    // 32-column chunks of a slice
    static constexpr int NT = WIDE ? 16 : 8;
    static constexpr int RB = NSB * 144;   // bytes of a row's slice
    // padded row in shared memory: a stride of 8 (mod 32) words puts the 8-byte reads of rows g = 0..3 (one half warp)
    // in distinct banks
    static constexpr int RS = RB + 4 * ((8 - (RB / 4) % 32 + 32) % 32);
    static constexpr int STAGE = 8 * RS;
    static constexpr int RED = 2 * NW * NT * 8 * 4;   // [2][NW][NT][8] floats
    static constexpr int XS = NCH * NT * 8;           // [NCH][NT] float2 (d, sum)
    static constexpr int SMEM = 128 + RED + XS + S * STAGE;
};

template <int NW, int SBW, bool WIDE, int S>
__global__ void __launch_bounds__(NW * WARP, 1) gq_gemv_k(QW W, QX xq, int T, float *y, int64_t ldy, int64_t ys) {
    using L = GqLay<NW, SBW, WIDE, S>;
    constexpr int NT = L::NT;
    extern __shared__ __align__(128) uint8_t sm[];
    unsigned long long *bar = (unsigned long long *)sm;
    float *red = (float *)(sm + 128);
    float2 *xs = (float2 *)(sm + 128 + L::RED);
    uint8_t *stages = sm + 128 + L::RED + L::XS;
    asm volatile("griddepcontrol.launch_dependents;");
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    const int K = W.cols, slice = blockIdx.y;
    const int64_t rowb = (int64_t)(K / 256) * 144, sb0 = (int64_t)slice * L::NSB;
    const int ntiles = (W.rows + 7) / 8, mine = (int)blockIdx.x < ntiles ? (ntiles - 1 - blockIdx.x) / gridDim.x + 1 : 0;
    auto issue = [&](int i) {   // warp 0: the slice of tile i's rows into stage i % S
        const int r0 = (blockIdx.x + i * gridDim.x) * 8, nr = min(8, W.rows - r0);
        uint8_t *st = stages + (i % S) * L::STAGE;
        const uint32_t b = gq_s32(bar + i % S);
        if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(nr * L::RB) : "memory");
        __syncwarp();
        if (lane < nr)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(gq_s32(st + lane * L::RS)), "l"(W.w + (r0 + lane) * rowb + sb0 * 144), "r"(L::RB), "r"(b) : "memory");
    };
    if (threadIdx.x == 0) {
        for (int i = 0; i < S; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(gq_s32(bar + i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (w == 0)
        for (int i = 0; i < S && i < mine; i++) issue(i);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // the slice's activation scales: xs[c][tok] = (d, d * sum(q) over the 32 columns), zero past T
    for (int i = threadIdx.x; i < L::NCH * NT; i += NW * WARP) {
        const int c = i / NT, tok = i % NT;
        float2 v = make_float2(0.f, 0.f);
        if (tok < T) {
            const int64_t cg = sb0 * 8 + c;
            v.x = xq.d[(int64_t)tok * (K / 32) + cg];
            v.y = xq.s[(int64_t)tok * (K / 16) + 2 * cg] + xq.s[(int64_t)tok * (K / 16) + 2 * cg + 1];
        }
        xs[i] = v;
    }
    // A fragments of the warp's super-blocks: a0 / a2 = bytes 8t .. 8t + 3 / 8t + 4 .. 8t + 7 of row g's chunk, a1 / a3
    // the same of row g + 8
    uint32_t a0[SBW][8], a1[SBW][8], a2[SBW][8], a3[SBW][8];
#pragma unroll
    for (int s = 0; s < SBW; s++) {
        const int64_t col = (sb0 + w * SBW + s) * 256 + 8 * t;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint2 u = g < T ? *(const uint2 *)(xq.q + (int64_t)g * K + col + 32 * j) : make_uint2(0, 0);
            uint2 v = WIDE && g + 8 < T ? *(const uint2 *)(xq.q + (int64_t)(g + 8) * K + col + 32 * j) : make_uint2(0, 0);
            a0[s][j] = u.x; a2[s][j] = u.y; a1[s][j] = v.x; a3[s][j] = v.y;
        }
    }
    __syncthreads();
    for (int i = 0; i < mine; i++) {
        {   // wait for the tile
            uint32_t ok = 0;
            const uint32_t b = gq_s32(bar + i % S), par = (i / S) & 1;
            while (!ok)
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                             : "=r"(ok) : "r"(b), "r"(par) : "memory");
        }
        const uint8_t *st = stages + (i % S) * L::STAGE;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < SBW; s++) {
            const int lsb = w * SBW + s;
            const uint8_t *rg = st + g * L::RS + lsb * 144;
            const uint4 hA = *(const uint4 *)(st + 2 * t * L::RS + lsb * 144), hB = *(const uint4 *)(st + (2 * t + 1) * L::RS + lsb * 144);
            const float dA = __half2float(__ushort_as_half((unsigned short)(hA.x & 0xFFFF))), mA = __half2float(__ushort_as_half((unsigned short)(hA.x >> 16)));
            const float dB = __half2float(__ushort_as_half((unsigned short)(hB.x & 0xFFFF))), mB = __half2float(__ushort_as_half((unsigned short)(hB.x >> 16)));
#pragma unroll
            for (int j64 = 0; j64 < 4; j64++) {
                const uint2 v = *(const uint2 *)(rg + 16 + 32 * j64 + 8 * t);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int j = 2 * j64 + h;
                    int d[4] = {0, 0, 0, 0};
                    gq_mma(d, a0[s][j], a1[s][j], a2[s][j], a3[s][j], (v.x >> (4 * h)) & 0x0F0F0F0F, (v.y >> (4 * h)) & 0x0F0F0F0F);
                    int scA, mnA, scB, mnB;
                    gq_scmin(j, hA.y, hA.z, hA.w, scA, mnA);
                    gq_scmin(j, hB.y, hB.z, hB.w, scB, mnB);
                    const float fa = dA * (float)scA, fb = dB * (float)scB, ma = mA * (float)mnA, mb = mB * (float)mnB;
                    const float2 xg = xs[(lsb * 8 + j) * NT + g];
                    acc[0] += xg.x * (fa * (float)d[0]) - ma * xg.y;
                    acc[1] += xg.x * (fb * (float)d[1]) - mb * xg.y;
                    if (WIDE) {
                        const float2 x8 = xs[(lsb * 8 + j) * NT + g + 8];
                        acc[2] += x8.x * (fa * (float)d[2]) - ma * x8.y;
                        acc[3] += x8.x * (fb * (float)d[3]) - mb * x8.y;
                    }
                }
            }
        }
        float *rd = red + (i & 1) * NW * NT * 8;   // [NW][NT][8]
        rd[(w * NT + g) * 8 + 2 * t] = acc[0];
        rd[(w * NT + g) * 8 + 2 * t + 1] = acc[1];
        if (WIDE) { rd[(w * NT + g + 8) * 8 + 2 * t] = acc[2]; rd[(w * NT + g + 8) * 8 + 2 * t + 1] = acc[3]; }
        __syncthreads();   // the stage is read, the warp sums are in
        if (w == 0 && i + S < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
        if ((int)threadIdx.x < NT * 8) {
            const int tk = threadIdx.x / 8, rr = threadIdx.x % 8, r = (blockIdx.x + i * gridDim.x) * 8 + rr;
            if (tk < T && r < W.rows) {
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) sum += rd[(k * NT + tk) * 8 + rr];
                y[slice * ys + tk * ldy + r] = sum;
            }
        }
    }
}

template <int NW, int SBW, bool WIDE, int S>
static void gq_launch(const QW &W, QX xq, int T, float *y, int64_t ldy, int64_t ys, int nslice, cudaStream_t st) {
    using L = GqLay<NW, SBW, WIDE, S>;
    static int nsm = 0;
    if (!nsm) {
        cudaFuncSetAttribute(gq_gemv_k<NW, SBW, WIDE, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    }
    // one block per SM; as few blocks per slice as give the same number of tiles per block
    const int ntiles = (W.rows + 7) / 8;
    int gx = nsm / nslice < 1 ? 1 : nsm / nslice;
    const int per = (ntiles + gx - 1) / gx;
    gx = (ntiles + per - 1) / per;
    launch_smem(gq_gemv_k<NW, SBW, WIDE, S>, dim3(gx, nslice), dim3(NW * WARP), L::SMEM, st, W, xq, T, y, ldy, ys);
}

// y[t][r] = W[r] . x[t] for t < T (T <= 16), W Q4_K with K = 4096 or a multiple of 6656. K = n x 6656 writes n partial
// outputs y + s * ys (s < n), which the consumer adds in order; returns n.
extern "C" int gl_gemv(QW W, QX xq, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st) {
    if (W.type != QT_Q4_K || T < 1 || T > MAXT) { fprintf(stderr, "gl_gemv: type %d, T %d\n", W.type, T); exit(1); }
    if (W.cols % 6656 == 0) {
        const int n = W.cols / 6656;
        if (T > 8) gq_launch<13, 2, true, 2>(W, xq, T, y, ldy, ys, n, st);
        else gq_launch<13, 2, false, 2>(W, xq, T, y, ldy, ys, n, st);
        return n;
    }
    if (W.cols == 4096) {
        if (T > 8) gq_launch<8, 2, true, 3>(W, xq, T, y, ldy, ys, 1, st);
        else gq_launch<8, 2, false, 3>(W, xq, T, y, ldy, ys, 1, st);
        return 1;
    }
    fprintf(stderr, "gl_gemv: K = %d\n", W.cols);
    exit(1);
}
