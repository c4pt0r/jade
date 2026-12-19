// glimmer_nv4.cu - the matmuls of the Muse Glimmer path on the NVFP4 checkpoint (docs/GLIMMER.md section 13).
//
// The checkpoint's recipe (qat_quantization_spec.json): every weight is NVFP4 (e2m1 codes, an e4m3 scale per 16
// values, an fp32 tensor scale); the FFN's inputs are NVFP4 too (W4A4), while the attention projections, the
// embedding and lm_head take bf16 activations (W4A16). So two kinds of products, each with a decode GEMV (windows of
// 1..16 rows, latency / bandwidth-bound) and a prefill GEMM (chunks of thousands of rows, compute-bound):
//
//   W4A4   mma.sync m16n8k64 kind::mxf4nvf4 scale_vec::4X: e2m1 x e2m1 with the e4m3 scales of both operands applied
//          by the tensor cores, fp32 accumulation (1970 TOPS measured, twice int8)
//            gn_gemv4   decode: tokens in M (16 activation rows), 8 weight rows a tile, persistent, TMA bulk copies
//            gn_gemm4   prefill: 256 weight rows x 128 tokens a tile; plain (fp32 out) or gate/up with SwiGLU and the
//                       down projection's NVFP4 input quantized in the epilogue
//   W4A16  mma.sync m16n8k16 f16 x f16 -> fp32: the weights dequantized in registers (cvt e2m1x2 -> f16x2 times the
//          block scale, exact in fp16), the activations fp16 rows with a power-of-two row scale (XH)
//            gn_gemvh   decode, the same structure as gn_gemv4; two K slices (the fp16 fragments of a whole K would not
//                       fit the registers), whose partial outputs the consumer adds in order
//            gn_gemmh   prefill
//
// Every sum in a fixed order and no float atomics: deterministic, and the GEMVs give a row the same bits whatever the
// window's width (the M dimension holds the tokens; zero rows change nothing), which speculative decoding needs.
// Built for sm_120a (the block-scaled mma and the e2m1 / e4m3 conversions need the arch-specific target).
#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "glimmer.h"
#include "glimmer_nv4.cuh"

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
static int gn_nsm(void) {
    static int n;
    if (!n) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0);
    return n;
}
__device__ __forceinline__ uint32_t s32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

// ---------------------------------------------------------------------------------------------------------------
// Instructions
// ---------------------------------------------------------------------------------------------------------------
// d += A . B, A 16 x 64 e2m1 (a0 / a2: row g, values 8t .. 8t + 7 / 32 + 8t .., a1 / a3 row g + 8), B 64 x 8 (b0 / b1:
// column g); the e4m3 scales of 16 values: A's from lanes t = 0 (row g) and t = 1 (row g + 8), 4 bytes = the 4 blocks,
// B's from lane t = 0 (column g) (jade-lab/fp4/bench/probe2.cu verified the layouts)
__device__ __forceinline__ void mma_nv4(float *d, const uint32_t *a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
// d += A . B, fp16 16 x 16 and 16 x 8, fp32 accumulation
__device__ __forceinline__ void mma_h(float *d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// c = A . B + c with fp16 accumulation (twice the rate of fp32 accumulation on this GPU): c0 / c1 = rows g / g + 8,
// columns 2t, 2t + 1
__device__ __forceinline__ void mma_hh(uint32_t *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// the low / high half of an f16x2 in both halves
__device__ __forceinline__ uint32_t splat_lo(uint32_t v) { return __byte_perm(v, 0, 0x1010); }
__device__ __forceinline__ uint32_t splat_hi(uint32_t v) { return __byte_perm(v, 0, 0x3232); }
__device__ __forceinline__ void bulk(void *dst, const void *src, int n, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(s32(dst)), "l"(src), "r"(n), "r"(bar) : "memory");
}
__device__ __forceinline__ void expect_tx(uint32_t bar, int n) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t bar, uint32_t par) {
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" ::"r"(bar), "r"(par) : "memory");
}

// ---------------------------------------------------------------------------------------------------------------
// The W4A16 code order (gn_perm). The fp16 mma's fragments want, of a 16-value block, values 2t, 2t + 1 (code byte t)
// and 8 + 2t, 9 + 2t (byte 4 + t) in lane t. In a 32-byte chunk (64 values, blocks 0..3) byte 8b + 4h + t moves to
// 4t + 2b + h (b < 2) or 16 + 4t + 2(b - 2) + h, so lane t's words at bytes 4t and 16 + 4t hold, in order, the bytes
// (b0 h0, b0 h1, b1 h0, b1 h1) and (b2 h0, ..): one 32-bit load a word for the GEMV's B and ldmatrix for the GEMM's A.
// ---------------------------------------------------------------------------------------------------------------
__global__ void gn_perm_k(uint8_t *w, int64_t rows, int64_t ld, int cols) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x, nch = cols / 64;
    if (i >= rows * nch) return;
    uint8_t *c = w + (i / nch) * ld + (i % nch) * 32, o[32];
#pragma unroll
    for (int j = 0; j < 32; j++) o[j] = c[j];
#pragma unroll
    for (int b = 0; b < 4; b++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int t = 0; t < 4; t++) c[(b < 2 ? 4 * t + 2 * b : 16 + 4 * t + 2 * (b - 2)) + h] = o[8 * b + 4 * h + t];
}
extern "C" void gn_perm(uint8_t *w, int64_t rows, int cols, cudaStream_t st) {
    const int64_t n = rows * (cols / 64);
    gn_perm_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(w, rows, NW_LD(cols), cols);
}

// ---------------------------------------------------------------------------------------------------------------
// Decode GEMVs. gl_gemv's structure (glimmer_gemv.cu): tokens in M (A = 16 activation rows, rows >= T zero), B = 8
// weight rows a tile; persistent blocks take tiles b, b + grid, ...; a tile's slice of the 8 rows (codes, then
// scales) lands in shared memory by bulk copies issued S tiles ahead, the first S before the grid-dependency wait;
// the K range is cut into slices of NW x CPW 64-value chunks, warp w owning chunks w CPW .. of its slice with their
// activation fragments in registers for the whole kernel; the warps' sums meet in shared memory, added in warp order.
// ---------------------------------------------------------------------------------------------------------------
template <int NW_, int CPW, bool WIDE, int S>
struct GvLay {
    static constexpr int NCH = NW_ * CPW;               // 64-value chunks of a slice
    static constexpr int CB = NCH * 32, SB = NCH * 4;   // code / scale bytes of a row's slice
    static constexpr int RB = CB + SB;
    // padded row in shared memory: a stride of 4 (mod 32) words puts the 32-bit reads of rows g = 0..7 by lanes t in
    // distinct banks
    static constexpr int RS = RB + 4 * ((4 - (RB / 4) % 32 + 32) % 32);
    static constexpr int NT = WIDE ? 16 : 8;
    static constexpr int RED = 2 * NW_ * NT * 8 * 4;   // [2][NW][NT][8] floats
    static constexpr int SMEM = 128 + RED + S * 8 * RS;
};

// one kernel for both kinds: F4 = W4A4 (x4: NVFP4 rows), else W4A16 (xh: fp16 rows)
template <int NW_, int CPW, bool WIDE, int S, bool F4, bool FIN = false>
__global__ void __launch_bounds__(NW_ * WARP, 1) gn_gemv_k(NW W, XF4 x4, XH xh, const uint16_t *xf, int64_t ldx, int T, float *y,
                                                          int64_t ldy, int64_t ys) {
    using L = GvLay<NW_, CPW, WIDE, S>;
    constexpr int NT = L::NT;
    extern __shared__ __align__(128) uint8_t sm[];
    unsigned long long *bar = (unsigned long long *)sm;
    float *red = (float *)(sm + 128);
    uint8_t *stages = sm + 128 + L::RED;
    asm volatile("griddepcontrol.launch_dependents;");
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    const int K = W.cols, slice = blockIdx.y;
    const int64_t ld = NW_LD(K), c0 = (int64_t)slice * L::NCH;
    const int ntiles = (W.rows + 7) / 8, mine = (int)blockIdx.x < ntiles ? (ntiles - 1 - blockIdx.x) / gridDim.x + 1 : 0;
    auto issue = [&](int i) {   // warp 0: the slice of tile i's rows into stage i % S
        const int r0 = (blockIdx.x + i * gridDim.x) * 8, nr = min(8, W.rows - r0);
        uint8_t *st = stages + (i % S) * 8 * L::RS;
        const uint32_t b = s32(bar + i % S);
        if (lane == 0) expect_tx(b, nr * L::RB);
        __syncwarp();
        if (lane < nr) {
            const uint8_t *row = W.w + (int64_t)(r0 + lane) * ld;
            bulk(st + lane * L::RS, row + c0 * 32, L::CB, b);
            bulk(st + lane * L::RS + L::CB, row + K / 2 + c0 * 4, L::SB, b);
        }
    };
    if (threadIdx.x == 0) {
        for (int i = 0; i < S; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(s32(bar + i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (w == 0)
        for (int i = 0; i < S && i < mine; i++) issue(i);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // A fragments of the warp's chunks (tokens g and g + 8)
    constexpr int NA = F4 ? 5 : 16;   // registers a chunk: 4 code words + the scale word | 4 blocks x 4 fp16 words
    uint32_t a[CPW][NA];
#pragma unroll
    for (int j = 0; j < CPW; j++) {
        const int64_t cg = c0 + w * CPW + j;
        const bool v0 = g < T, v1 = WIDE && g + 8 < T;
        if (F4) {
            const uint8_t *p0 = x4.q + (int64_t)g * (K / 2) + cg * 32 + 4 * t, *p1 = p0 + (int64_t)8 * (K / 2);
            a[j][0] = v0 ? *(const uint32_t *)p0 : 0;
            a[j][1] = v1 ? *(const uint32_t *)p1 : 0;
            a[j][2] = v0 ? *(const uint32_t *)(p0 + 16) : 0;
            a[j][3] = v1 ? *(const uint32_t *)(p1 + 16) : 0;
            const int tok = g + 8 * (t & 1);   // lanes t = 0 / 1: the scales of rows g / g + 8
            a[j][4] = t < 2 && tok < T && (WIDE || t == 0) ? *(const uint32_t *)(x4.s + (int64_t)tok * (K / 16) + cg * 4) : 0;
        } else {   // fp16 rows: XH (a row scale) or, FIN, unscaled rows ldx apart (the fp32 accumulation needs no scale)
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const int64_t lx = FIN ? ldx : K;
                const uint16_t *p0 = (FIN ? xf : xh.h) + (int64_t)g * lx + cg * 64 + 16 * b + 2 * t, *p1 = p0 + 8 * lx;
                a[j][4 * b + 0] = v0 ? *(const uint32_t *)p0 : 0;
                a[j][4 * b + 1] = v1 ? *(const uint32_t *)p1 : 0;
                a[j][4 * b + 2] = v0 ? *(const uint32_t *)(p0 + 8) : 0;
                a[j][4 * b + 3] = v1 ? *(const uint32_t *)(p1 + 8) : 0;
            }
        }
    }
    float rx[NT / 8 * 2];   // the row factors of this thread's output tokens (reduction below)
    __syncthreads();
    for (int i = 0; i < mine; i++) {
        bar_wait(s32(bar + i % S), (i / S) & 1);
        const uint8_t *st = stages + (i % S) * 8 * L::RS, *rg = st + g * L::RS;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < CPW; j++) {
            const int ch = w * CPW + j;
            const uint32_t w0 = *(const uint32_t *)(rg + ch * 32 + 4 * t), w1 = *(const uint32_t *)(rg + ch * 32 + 16 + 4 * t);
            const uint32_t sc = *(const uint32_t *)(rg + L::CB + ch * 4);
            if (F4) mma_nv4(d, a[j], w0, w1, a[j][4], sc);
            else {
                const uint32_t s01 = e4m3x2_h2(sc), s23 = e4m3x2_h2(sc >> 16);
                const uint32_t sb[4] = {splat_lo(s01), splat_hi(s01), splat_lo(s23), splat_hi(s23)};
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const uint32_t wv = b < 2 ? w0 : w1;
                    const int by = 2 * (b & 1);
                    mma_h(d, a[j][4 * b], a[j][4 * b + 1], a[j][4 * b + 2], a[j][4 * b + 3], hmul2(e2m1x2_h2(wv, by), sb[b]),
                          hmul2(e2m1x2_h2(wv, by + 1), sb[b]));
                }
            }
        }
        float *rd = red + (i & 1) * NW_ * NT * 8;   // [NW][NT][8]
        rd[(w * NT + g) * 8 + 2 * t] = d[0];
        rd[(w * NT + g) * 8 + 2 * t + 1] = d[1];
        if (WIDE) { rd[(w * NT + g + 8) * 8 + 2 * t] = d[2]; rd[(w * NT + g + 8) * 8 + 2 * t + 1] = d[3]; }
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
                for (int k = 0; k < NW_; k++) sum += rd[(k * NT + tk) * 8 + rr];
                y[slice * ys + tk * ldy + r] = sum * (FIN ? W.g : (F4 ? x4.r : xh.r)[tk] * W.g);
            }
        }
    }
    (void)rx;
}
template <int NW_, int CPW, bool WIDE, int S, bool F4, bool FIN = false>
static void gv_launch(const NW &W, XF4 x4, XH xh, const uint16_t *xf, int64_t ldx, int T, float *y, int64_t ldy, int64_t ys, int nslice,
                      cudaStream_t st) {
    using L = GvLay<NW_, CPW, WIDE, S>;
    static int init;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(gn_gemv_k<NW_, CPW, WIDE, S, F4, FIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
    }
    const int nsm = gn_nsm(), ntiles = (W.rows + 7) / 8;
    int gx = nsm / nslice < 1 ? 1 : nsm / nslice;
    const int per = (ntiles + gx - 1) / gx;
    gx = (ntiles + per - 1) / per;
    static_assert(L::SMEM <= 101376, "gn_gemv_k: more shared memory than a block gets");
    launch_smem(gn_gemv_k<NW_, CPW, WIDE, S, F4, FIN>, dim3(gx, nslice), dim3(NW_ * WARP), L::SMEM, st, W, x4, xh, xf, ldx, T, y, ldy, ys);
}
// y[t][r] = W[r] . x[t] (T <= 16), W4A4: K a multiple of 6656 in slices of 6656; returns the number of partial outputs
// (slices, ys floats apart), which the consumer adds in order
extern "C" int gn_gemv4(NW W, XF4 x, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st) {
    if (T < 1 || T > MAXT || W.cols % 6656 || W.perm) { fprintf(stderr, "gn_gemv4: K %d, T %d, perm %d\n", W.cols, T, W.perm); exit(1); }
    const XH none = {NULL, NULL};
    const int n = W.cols / 6656;
    if (T > 8) gv_launch<13, 8, true, 2, true>(W, x, none, NULL, 0, T, y, ldy, ys, n, st);
    else gv_launch<13, 8, false, 3, true>(W, x, none, NULL, 0, T, y, ldy, ys, n, st);
    return n;
}
// W4A16: K = 6656 (2 slices of 3328) or 4096 (2 of 2048); returns 2. xf: unscaled fp16 rows (ldx apart) instead of x
template <bool FIN>
static int gemvh(const NW &W, XH x, const uint16_t *xf, int64_t ldx, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st) {
    if (T < 1 || T > MAXT || !W.perm) { fprintf(stderr, "gn_gemvh: T %d, perm %d\n", T, W.perm); exit(1); }
    const XF4 none = {NULL, NULL, NULL};
    if (W.cols == 6656) {
        if (T > 8) gv_launch<13, 4, true, 5, false, FIN>(W, none, x, xf, ldx, T, y, ldy, ys, 2, st);
        else gv_launch<13, 4, false, 5, false, FIN>(W, none, x, xf, ldx, T, y, ldy, ys, 2, st);
    } else if (W.cols == 4096) {
        if (T > 8) gv_launch<8, 4, true, 5, false, FIN>(W, none, x, xf, ldx, T, y, ldy, ys, 2, st);
        else gv_launch<8, 4, false, 5, false, FIN>(W, none, x, xf, ldx, T, y, ldy, ys, 2, st);
    } else { fprintf(stderr, "gn_gemvh: K = %d\n", W.cols); exit(1); }
    return 2;
}
extern "C" int gn_gemvh(NW W, XH x, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st) {
    return gemvh<false>(W, x, NULL, 0, T, y, ldy, ys, st);
}
extern "C" int gn_gemvf(NW W, const uint16_t *x, int64_t ldx, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st) {
    const XH none = {NULL, NULL};
    return gemvh<true>(W, none, x, ldx, T, y, ldy, ys, st);
}

// ---------------------------------------------------------------------------------------------------------------
// TMA descriptors (2-D, uint8 or uint16 elements), built once per (address, shape, box) and kept in global memory
// ---------------------------------------------------------------------------------------------------------------
typedef CUresult (*GnEncode)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                             const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
#define GN_MAPS 1024
static struct {
    GnEncode enc;
    struct Ent { const void *base; int64_t cols, rows, ld; int box0, box1, es; } tab[GN_MAPS];
    CUtensorMap *dev, *host;
    cudaStream_t cst;
    int n;
} gm;
static const CUtensorMap *gn_map(const void *base, int es, int64_t cols, int64_t rows, int64_t ld_bytes, int box0, int box1) {
    for (int i = 0; i < gm.n; i++) {
        const auto &e = gm.tab[i];
        if (e.base == base && e.cols == cols && e.rows == rows && e.ld == ld_bytes && e.box0 == box0 && e.box1 == box1 && e.es == es)
            return gm.dev + i;
    }
    if (!gm.enc) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void **)&gm.enc, 12000, cudaEnableDefault, &q);
        cudaMalloc((void **)&gm.dev, GN_MAPS * sizeof(CUtensorMap));
        cudaMallocHost((void **)&gm.host, GN_MAPS * sizeof(CUtensorMap));
        cudaStreamCreateWithFlags(&gm.cst, cudaStreamNonBlocking);
    }
    if (gm.n == GN_MAPS) {   // full (activation maps are per chunk length): start over once no launched kernel reads one
        cudaDeviceSynchronize();
        gm.n = 0;
    }
    CUtensorMap &m = gm.host[gm.n];
    cuuint64_t dim[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, str[1] = {(cuuint64_t)ld_bytes};
    cuuint32_t box[2] = {(cuuint32_t)box0, (cuuint32_t)box1}, est[2] = {1, 1};
    const int rb = box0 * es;
    CUresult r = gm.enc(&m, es == 1 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, (void *)base, dim, str, box, est,
                        CU_TENSOR_MAP_INTERLEAVE_NONE,
                        rb == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : rb == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "gn_map: tensor map error %d\n", (int)r); exit(1); }
    cudaMemcpyAsync(gm.dev + gm.n, &m, sizeof m, cudaMemcpyHostToDevice, gm.cst);
    cudaStreamSynchronize(gm.cst);
    gm.tab[gm.n] = {base, cols, rows, ld_bytes, box0, box1, es};
    return gm.dev + gm.n++;
}
__device__ __forceinline__ void tma2d(void *dst, const CUtensorMap *m, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(s32(dst)), "l"(m), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s32(p)));
}
__device__ __forceinline__ void cp8(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory"); }
// TMA swizzles: the 16-byte chunk c of row r (rows of 64 / 128 bytes)
__device__ __forceinline__ int swz64(int r, int c) { return r * 64 + 16 * (c ^ ((r >> 1) & 3)); }
__device__ __forceinline__ int swz128(int r, int c) { return r * 128 + 16 * (c ^ (r & 7)); }

// ---------------------------------------------------------------------------------------------------------------
// Prefill W4A4 GEMM. Tile: 256 weight rows (A, M) x 128 tokens (B, N), K in stages of 128 values through a ring of
// NS slots: the codes by TMA (64-byte rows, 64B swizzle; rows past the matrix or the buffer zero-filled), the scales
// (8 bytes a row) by cp.async, both completing the slot's mbarrier. 8 warps as 4 (rows) x 2 (tokens), warp tile 64 x
// 64: per 64 values 4 x 8 block-scaled mmas from ldmatrix fragments. Persistent: blocks take tiles in row-block-major
// order (a wave shares weight rows; the activations stay in L2).
// SW (gate/up): the tile's rows are 128 gate rows and the matching 128 up rows (two TMA boxes), warp wm holding gate
// rows 32 wm .. (m16 tiles 0, 1) and the same up rows (2, 3); the epilogue forms silu(gate) up and quantizes it to
// NVFP4 along the features (16 features = one m16 tile) with the static global scale gs into `out`.
// ---------------------------------------------------------------------------------------------------------------
#define G4_NS 2
#define G4_A 0
#define G4_B 16384
#define G4_AS 24576
#define G4_BS 26624
#define G4_STAGE 28672
struct G4Maps { const CUtensorMap *w, *x; };
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
template <bool SW>
__global__ void __launch_bounds__(256, 1) gn_gemm4_k(const G4Maps mp, NW W, XF4 x, int T, float *y, int64_t ldy, float gs, XF4 out) {
    extern __shared__ uint8_t sm_raw[];
    uint8_t *sm = sm_raw + ((1024 - (s32(sm_raw) & 1023)) & 1023);
    __shared__ __align__(8) uint64_t full[G4_NS];
    const int K = W.cols, nks = K / 128, ld = (int)NW_LD(K);
    const int nrb = SW ? W.rows / 256 : (W.rows + 255) / 256, ntb = (T + 127) / 128, ntile = nrb * ntb;
    const int tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, g = lane >> 2, t = lane & 3, wm = w & 3, wn = w >> 2;
    if (tid < G4_NS) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(s32(&full[tid])), "r"(1 + 256) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // weight row of A row a (0..255) of row block rb
    auto arow = [&](int rb, int a) { return SW ? (a < 128 ? rb * 128 + a : W.rows / 2 + rb * 128 + a - 128) : rb * 256 + a; };
    int pi = blockIdx.x, pks = 0, pq = 0;   // producer: tile, stage in it, stage count
    auto produce = [&]() {
        if (pi >= ntile) return;
        uint8_t *st = sm + (pq % G4_NS) * G4_STAGE;
        const uint32_t fb = s32(&full[pq % G4_NS]);
        const int rb = pi / ntb, tb = pi % ntb, k0 = pks * 128;
        if (tid == 0) {
            expect_tx(fb, 256 * 64 + 128 * 64);
            tma2d(st + G4_A, mp.w, k0 / 2, arow(rb, 0), fb);
            tma2d(st + G4_A + 128 * 64, mp.w, k0 / 2, arow(rb, 128), fb);
            tma2d(st + G4_B, mp.x, k0 / 2, tb * 128, fb);
        }
        const int ra = arow(rb, tid);
        if (ra < W.rows) cp8(st + G4_AS + tid * 8, W.w + (int64_t)ra * ld + K / 2 + k0 / 16);
        if (tid < 128 && tb * 128 + tid < T) cp8(st + G4_BS + tid * 8, x.s + (int64_t)(tb * 128 + tid) * (K / 16) + k0 / 16);
        cp_arrive(fb);
        pq++;
        if (++pks == nks) { pks = 0; pi += gridDim.x; }
    };
    for (int s = 0; s < G4_NS - 1; s++) produce();
    const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1), lkh = lane >> 4;   // ldmatrix: A rows / chunk
    const int brow = (lane & 7) + 8 * (lane >> 4), bkh = (lane >> 3) & 1;    // B tokens / chunk
    auto srow = [&](int mt) { return SW ? (mt < 2 ? wm * 32 + mt * 16 : 128 + wm * 32 + (mt - 2) * 16) : wm * 64 + mt * 16; };
    int q = 0;
    for (int ti = blockIdx.x; ti < ntile; ti += gridDim.x) {
        const int rb = ti / ntb, tb = ti % ntb;
        float acc[4][8][4];
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 8; b++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
        for (int ks = 0; ks < nks; ks++, q++) {
            if (q) __syncthreads();   // every warp is done with stage q - 1: its slot takes stage q + NS - 1
            produce();
            const uint8_t *st = sm + (q % G4_NS) * G4_STAGE;
            bar_wait(s32(&full[q % G4_NS]), (q / G4_NS) & 1);
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                uint32_t af[4][4], sa[4];
#pragma unroll
                for (int mt = 0; mt < 4; mt++) {
                    ldsm4(af[mt], st + G4_A + swz64(srow(mt) + lrow, 2 * kk + lkh));
                    sa[mt] = *(const uint32_t *)(st + G4_AS + (srow(mt) + g + 8 * (t & 1)) * 8 + 4 * kk);
                }
#pragma unroll
                for (int np = 0; np < 4; np++) {
                    uint32_t bf[4];
                    ldsm4(bf, st + G4_B + swz64(wn * 64 + np * 16 + brow, 2 * kk + bkh));
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const uint32_t sb = *(const uint32_t *)(st + G4_BS + (wn * 64 + (2 * np + h) * 8 + g) * 8 + 4 * kk);
#pragma unroll
                        for (int mt = 0; mt < 4; mt++) mma_nv4(acc[mt][2 * np + h], af[mt], bf[2 * h], bf[2 * h + 1], sa[mt], sb);
                    }
                }
            }
        }
        // epilogue: token tk0 + 2t + e of n8 tile nt; rows g, g + 8 of m16 tile mt (acc index e + 2 * (row half))
        const int tk0 = tb * 128 + wn * 64;
        if (!SW) {
#pragma unroll
            for (int nt = 0; nt < 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int tk = tk0 + nt * 8 + 2 * t + e;
                    if (tk >= T) continue;
                    const float f = x.r[tk] * W.g;
#pragma unroll
                    for (int mt = 0; mt < 4; mt++)
#pragma unroll
                        for (int hh = 0; hh < 2; hh++) {
                            const int r = rb * 256 + srow(mt) + g + 8 * hh;
                            if (r < W.rows) y[(int64_t)tk * ldy + r] = acc[mt][nt][e + 2 * hh] * f;
                        }
                }
        } else {
            const int F = W.rows / 2;   // features (the down projection's K)
#pragma unroll
            for (int nt = 0; nt < 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int tk = tk0 + nt * 8 + 2 * t + e;
                    const float f = tk < T ? x.r[tk] * W.g : 0.f;
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) {
                        const float h0 = silu(acc[mt][nt][e] * f) * (acc[mt + 2][nt][e] * f);
                        const float h1 = silu(acc[mt][nt][e + 2] * f) * (acc[mt + 2][nt][e + 2] * f);
                        float m = fmaxf(fabsf(h0), fabsf(h1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 4));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 8));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 16));
                        const uint32_t sc = f_e4m3(gs * m * (1.f / 6.f));
                        const float scf = e4m3_f(sc), inv = scf > 0.f ? gs / scf : 0.f;
                        // features g, g + 8 of the block: lane g even packs (g, g + 1) and (g + 8, g + 9)
                        const float n0 = __shfl_down_sync(0xffffffff, h0, 4), n1 = __shfl_down_sync(0xffffffff, h1, 4);
                        const int f0 = rb * 128 + wm * 32 + mt * 16;
                        if (tk < T) {
                            uint8_t *qr = out.q + (int64_t)tk * (F / 2) + f0 / 2;
                            if (!(g & 1)) {
                                qr[g / 2] = (uint8_t)f2_e2m1x2(h0 * inv, n0 * inv);
                                qr[4 + g / 2] = (uint8_t)f2_e2m1x2(h1 * inv, n1 * inv);
                            }
                            if (g == 0) out.s[(int64_t)tk * (F / 16) + f0 / 16] = (uint8_t)sc;
                            if (rb == 0 && wm == 0 && mt == 0 && g == 0) out.r[tk] = 1.f / gs;
                        }
                    }
                }
        }
    }
}
template <bool SW>
static void gemm4(const NW &W, XF4 x, int T, int xcap, float *y, int64_t ldy, float gs, XF4 out, cudaStream_t st) {
    constexpr int smem = G4_NS * G4_STAGE + 1024;
    static int init;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(gn_gemm4_k<SW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    G4Maps mp;
    mp.w = gn_map(W.w, 1, NW_LD(W.cols), W.rows, NW_LD(W.cols), 64, 128);
    mp.x = gn_map(x.q, 1, W.cols / 2, xcap, W.cols / 2, 64, 128);
    const int nrb = SW ? W.rows / 256 : (W.rows + 255) / 256, ntile = nrb * ((T + 127) / 128);
    const int grid = ntile < gn_nsm() ? ntile : gn_nsm();
    launch_smem(gn_gemm4_k<SW>, dim3(grid), dim3(256), smem, st, mp, W, x, T, y, ldy, gs, out);
}
extern "C" void gn_gemm4(NW W, XF4 x, int T, float *y, int64_t ldy, cudaStream_t st) {
    if (W.perm || W.cols % 128) { fprintf(stderr, "gn_gemm4: K %d perm %d\n", W.cols, W.perm); exit(1); }
    const XF4 none = {NULL, NULL, NULL};
    gemm4<false>(W, x, T, T, y, ldy, 0.f, none, st);
}
extern "C" void gn_gemm4_swiglu(NW W, XF4 x, int T, float gs, XF4 out, cudaStream_t st) {
    if (W.perm || W.cols % 128 || W.rows % 256) { fprintf(stderr, "gn_gemm4_swiglu: shape\n"); exit(1); }
    gemm4<true>(W, x, T, T, NULL, 0, gs, out, st);
}

// ---------------------------------------------------------------------------------------------------------------
// Prefill W4A16 GEMM. Tile: 256 weight rows x 128 tokens, K in stages of 64 values: the weight codes (32-byte rows,
// 32B swizzle) and the tokens' fp16 rows (128-byte rows, 128B swizzle) by TMA, the weight scales (4 bytes a row) by
// cp.async. 8 warps as 4 x 2, warp tile 64 x 64; per 16 values 4 x 8 fp16 mmas, the A fragments dequantized from the
// permuted codes (gn_perm) of an ldmatrix x4 (rows g, g + 8: blocks 0, 1 and 2, 3) times the blocks' scales.
// ---------------------------------------------------------------------------------------------------------------
#define GH_NS 2
#define GH_A 0          // [256][32] codes
#define GH_B 8192       // [128][128] fp16 tokens
#define GH_AS 24576     // [256][4] scales
#define GH_STAGE 25600
__device__ __forceinline__ int swz32(int r, int c) { return r * 32 + 16 * (c ^ ((r >> 2) & 1)); }
__global__ void __launch_bounds__(256, 1) gn_gemmh_k(const G4Maps mp, NW W, XH x, int T, float *y, int64_t ldy) {
    extern __shared__ uint8_t sm_raw[];
    uint8_t *sm = sm_raw + ((1024 - (s32(sm_raw) & 1023)) & 1023);
    __shared__ __align__(8) uint64_t full[GH_NS];
    const int K = W.cols, nks = K / 64, ld = (int)NW_LD(K);
    const int nrb = (W.rows + 255) / 256, ntb = (T + 127) / 128, ntile = nrb * ntb;
    const int tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, g = lane >> 2, t = lane & 3, wm = w & 3, wn = w >> 2;
    if (tid < GH_NS) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(s32(&full[tid])), "r"(1 + 256) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int pi = blockIdx.x, pks = 0, pq = 0;
    auto produce = [&]() {
        if (pi >= ntile) return;
        uint8_t *st = sm + (pq % GH_NS) * GH_STAGE;
        const uint32_t fb = s32(&full[pq % GH_NS]);
        const int rb = pi / ntb, tb = pi % ntb, k0 = pks * 64;
        if (tid == 0) {
            expect_tx(fb, 256 * 32 + 128 * 128);
            tma2d(st + GH_A, mp.w, k0 / 2, rb * 256, fb);
            tma2d(st + GH_B, mp.x, k0, tb * 128, fb);
        }
        const int ra = rb * 256 + tid;
        if (ra < W.rows) cp4(st + GH_AS + tid * 4, W.w + (int64_t)ra * ld + K / 2 + k0 / 16);
        cp_arrive(fb);
        pq++;
        if (++pks == nks) { pks = 0; pi += gridDim.x; }
    };
    for (int s = 0; s < GH_NS - 1; s++) produce();
    const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1), lkh = lane >> 4;
    int q = 0;
    for (int ti = blockIdx.x; ti < ntile; ti += gridDim.x) {
        const int rb = ti / ntb, tb = ti % ntb;
        float acc[4][8][4];
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 8; b++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
        for (int ks = 0; ks < nks; ks++, q++) {
            if (q) __syncthreads();
            produce();
            const uint8_t *st = sm + (q % GH_NS) * GH_STAGE;
            bar_wait(s32(&full[q % GH_NS]), (q / GH_NS) & 1);
            // A: rows g / g + 8 of each m16 tile, dequantized per block into fp16 fragments af[mt][block][4]
            uint32_t af[4][4][4];
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
                uint32_t c[4];
                const int r = wm * 64 + mt * 16;
                ldsm4(c, st + GH_A + swz32(r + lrow, lkh));
                const uint32_t s0 = *(const uint32_t *)(st + GH_AS + (r + g) * 4), s1 = *(const uint32_t *)(st + GH_AS + (r + g + 8) * 4);
                const uint32_t s0a = e4m3x2_h2(s0), s0b = e4m3x2_h2(s0 >> 16), s1a = e4m3x2_h2(s1), s1b = e4m3x2_h2(s1 >> 16);
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const uint32_t sg = b == 0 ? splat_lo(s0a) : b == 1 ? splat_hi(s0a) : b == 2 ? splat_lo(s0b) : splat_hi(s0b);
                    const uint32_t sg8 = b == 0 ? splat_lo(s1a) : b == 1 ? splat_hi(s1a) : b == 2 ? splat_lo(s1b) : splat_hi(s1b);
                    const uint32_t wg = b < 2 ? c[0] : c[2], wg8 = b < 2 ? c[1] : c[3];
                    const int by = 2 * (b & 1);
                    af[mt][b][0] = hmul2(e2m1x2_h2(wg, by), sg);
                    af[mt][b][1] = hmul2(e2m1x2_h2(wg8, by), sg8);
                    af[mt][b][2] = hmul2(e2m1x2_h2(wg, by + 1), sg);
                    af[mt][b][3] = hmul2(e2m1x2_h2(wg8, by + 1), sg8);
                }
            }
            // the 64 values of a stage summed in fp16 (|x| <= 1/4 and |w| <= 6 x 448 keep a partial below 43008), then
            // added to the fp32 accumulators: the fp16 mma runs at twice the fp32-accumulating one's rate
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                uint32_t bf[8];   // blocks 0..3: (b0, b1)
                const int tr = wn * 64 + nt * 8 + (lane & 7);
                ldsm4(bf, st + GH_B + swz128(tr, lane >> 3));
                ldsm4(bf + 4, st + GH_B + swz128(tr, 4 + (lane >> 3)));
#pragma unroll
                for (int mt = 0; mt < 4; mt++) {
                    uint32_t c[2] = {0u, 0u};
#pragma unroll
                    for (int b = 0; b < 4; b++) mma_hh(c, af[mt][b][0], af[mt][b][1], af[mt][b][2], af[mt][b][3], bf[2 * b], bf[2 * b + 1]);
                    const float2 c0 = __half22float2(*(const __half2 *)&c[0]), c1 = __half22float2(*(const __half2 *)&c[1]);
                    acc[mt][nt][0] += c0.x; acc[mt][nt][1] += c0.y; acc[mt][nt][2] += c1.x; acc[mt][nt][3] += c1.y;
                }
            }
        }
        const int tk0 = tb * 128 + wn * 64;
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int tk = tk0 + nt * 8 + 2 * t + e;
                if (tk >= T) continue;
                const float f = x.r[tk] * W.g;
#pragma unroll
                for (int mt = 0; mt < 4; mt++)
#pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        const int r = rb * 256 + wm * 64 + mt * 16 + g + 8 * hh;
                        if (r < W.rows) y[(int64_t)tk * ldy + r] = acc[mt][nt][e + 2 * hh] * f;
                    }
            }
    }
}
extern "C" void gn_gemmh(NW W, XH x, int T, float *y, int64_t ldy, cudaStream_t st) {
    if (!W.perm || W.cols % 64) { fprintf(stderr, "gn_gemmh: K %d perm %d\n", W.cols, W.perm); exit(1); }
    constexpr int smem = GH_NS * GH_STAGE + 1024;
    static int init;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(gn_gemmh_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    G4Maps mp;
    mp.w = gn_map(W.w, 1, NW_LD(W.cols), W.rows, NW_LD(W.cols), 32, 256);
    mp.x = gn_map(x.h, 2, W.cols, T, (int64_t)W.cols * 2, 64, 128);   // (rows past T read as zeros)
    const int ntile = (W.rows + 255) / 256 * ((T + 127) / 128);
    const int grid = ntile < gn_nsm() ? ntile : gn_nsm();
    launch_smem(gn_gemmh_k, dim3(grid), dim3(256), smem, st, mp, W, x, T, y, ldy);
}

// ---------------------------------------------------------------------------------------------------------------
// Small helpers: the embedding (an NVFP4 row, optionally the weightless RMSNorm), fp32 rows to XH, partial sums
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float e2m1_f(uint32_t n) {
    const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (n & 8) ? -v[n & 7] : v[n & 7];
}
__global__ void __launch_bounds__(256) gn_embed_k(NW E, const int *tokens, const int *pos, float *h, int norm, const int *img_map,
                                                  const uint16_t *img_rows) {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ float red[8];
    const int t = blockIdx.x, tok = tokens[(pos ? *pos : 0) + t];
    if (img_map && pos) {   // image input: the vision encoder's row (already normed, as the checkpoint's embedding scatter)
        const int ir = img_map[*pos + t];
        if (ir >= 0) {
            for (int c = threadIdx.x; c < GL_HID; c += 256)
                h[(int64_t)t * GL_HID + c] = __uint_as_float((uint32_t)img_rows[(int64_t)ir * GL_HID + c] << 16);
            return;
        }
    }
    const uint8_t *row = E.w + (int64_t)tok * NW_LD(E.cols);
    float v[GL_HID / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < GL_HID / 256; i++) {
        const int c = i * 256 + threadIdx.x;
        v[i] = e2m1_f((row[c / 2] >> (4 * (c & 1))) & 15) * e4m3_f(row[GL_HID / 2 + c / 16]) * E.g;
        ss += v[i] * v[i];
    }
    float r = 1.f;
    if (norm) {
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        if (threadIdx.x % WARP == 0) red[threadIdx.x / WARP] = ss;
        __syncthreads();
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += red[i];
        r = rsqrtf(s / GL_HID + GL_EPS);
    }
#pragma unroll
    for (int i = 0; i < GL_HID / 256; i++) h[(int64_t)t * GL_HID + i * 256 + threadIdx.x] = v[i] * r;
}
// rows of the token table (pos: tokens[*pos + t]; NULL: tokens[t]), with the weightless RMSNorm if norm
extern "C" void gn_embed(NW E, const int *tokens, const int *pos, float *h, int T, int norm, const int *img_map, const uint16_t *img_rows,
                         cudaStream_t st) {
    launch_smem(gn_embed_k, dim3(T), dim3(256), 0, st, E, tokens, pos, h, norm, img_map, img_rows);
}
// fp32 rows (cols wide) -> XH: one block per row
__global__ void __launch_bounds__(256) gn_rows_h_k(const float *x, int64_t ldx, int cols, XH o) {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ float red[8];
    const float *xr = x + blockIdx.x * ldx;
    float m = 0.f;
    for (int c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, fabsf(xr[c]));
    for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, k));
    if (threadIdx.x % WARP == 0) red[threadIdx.x / WARP] = m;
    __syncthreads();
    m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, red[i]);
    int e = 0;
    frexpf(m / GN_HMAX, &e);   // m / HMAX < 2^e
    const float r = ldexpf(1.f, e), ir = ldexpf(1.f, -e);
    for (int c = threadIdx.x; c < cols; c += 256) o.h[blockIdx.x * (int64_t)cols + c] = __half_as_ushort(__float2half_rn(xr[c] * ir));
    if (threadIdx.x == 0) o.r[blockIdx.x] = r;
}
extern "C" void gn_rows_h(const float *x, int64_t ldx, int cols, XH out, int T, cudaStream_t st) {
    launch_smem(gn_rows_h_k, dim3(T), dim3(256), 0, st, x, ldx, cols, out);
}
__global__ void gn_add_parts_k(float *y, int64_t n, const float *p2) {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] += p2[i];
}
__global__ void gl_rows_f16_k(const float *x, int64_t n, uint16_t *o) {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) o[i] = __half_as_ushort(__float2half_rn(x[i]));
}
// n fp32 values to fp16
extern "C" void gl_rows_f16(const float *x, int64_t n, uint16_t *out, cudaStream_t st) {
    launch_smem(gl_rows_f16_k, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, x, n, out);
}
// y[i] += p2[i]: a two-slice GEMV's second partial into its first
extern "C" void gn_add_parts(float *y, int64_t n, const float *p2, cudaStream_t st) {
    launch_smem(gn_add_parts_k, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, y, n, p2);
}
