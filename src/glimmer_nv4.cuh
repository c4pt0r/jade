// glimmer_nv4.cuh - device helpers of the NVFP4 path shared by glimmer_nv4.cu (the matmuls) and glimmer_kernels.cu
// (the row kernels that produce their inputs). sm_120a: the e2m1 / e4m3 conversions are arch-specific instructions.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// two e2m1 codes (round to nearest even, saturating at 6), lo in the low nibble
__device__ __forceinline__ uint32_t f2_e2m1x2(float lo, float hi) {
    uint32_t r;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b; }" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
// the e4m3 code of v (round to nearest even, saturating at 448)
__device__ __forceinline__ uint32_t f_e4m3(float v) {
    uint32_t r;
    asm("{ .reg .b16 b; cvt.rn.satfinite.e4m3x2.f32 b, %1, %2; cvt.u32.u16 %0, b; }" : "=r"(r) : "f"(0.f), "f"(v));
    return r & 0xFF;
}
// the two e4m3 codes in the low 16 bits of v as two fp16 (the low byte's in the low half)
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t v) {
    uint32_t r;
    asm("{ .reg .b16 b; cvt.u16.u32 b, %1; cvt.rn.f16x2.e4m3x2 %0, b; }" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ float e4m3_f(uint32_t b) { return __half2float(__ushort_as_half((unsigned short)(e4m3x2_h2(b) & 0xFFFF))); }
// NVFP4 of 4 consecutive values with the block scale shared by the 4 lanes l, l ^ 1, l ^ 2, l ^ 3 (16 values), global
// scale gs: returns the 2 code bytes (as a 16-bit value), the block's e4m3 code in *sc
__device__ __forceinline__ uint32_t nv4_quant4(float4 v, float gs, uint32_t *sc) {
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 2));
    *sc = f_e4m3(gs * a * (1.f / 6.f));
    const float scf = e4m3_f(*sc), inv = scf > 0.f ? gs / scf : 0.f;
    return f2_e2m1x2(v.x * inv, v.y * inv) | (f2_e2m1x2(v.z * inv, v.w * inv) << 8);
}

// byte i of v (two e2m1 codes, the low nibble first) as two fp16 (the low nibble's in the low half)
__device__ __forceinline__ uint32_t e2m1x2_h2(uint32_t v, int i) {
    uint32_t r;
    asm("{ .reg .b8 b; .reg .b32 t; shr.u32 t, %1, %2; cvt.u8.u32 b, t; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(r) : "r"(v), "r"(8 * i));
    return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// NVFP4 K / V of the global layers (GLIMMER_KV4, the checkpoint's "unit global" KV recipe: an e4m3 scale per 16
// dimensions, no global scale; K after the QK-norm, V as projected). A cache of `ring` slots holds the codes
// [slot][2 heads][64 bytes], then the scales [slot][2 heads][8]. One 16-dimension block j of (slot, head):
struct Kv4 {
    uint2 c;
    uint32_t s;
};
__device__ __forceinline__ Kv4 kv4_load(const uint8_t *base, int ring, int64_t slot, int head, int j) {
    Kv4 r;
    const int64_t e = slot * 2 + head;
    r.c = *(const uint2 *)(base + e * 64 + 8 * j);
    r.s = base[(int64_t)ring * 128 + e * 8 + j];
    return r;
}
// ... as 16 fp16 values at dst (16-byte aligned), zeros if !in
__device__ __forceinline__ void kv4_store(__half *dst, Kv4 v, bool in) {
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (in) {
        const uint32_t s = e4m3x2_h2(v.s), ss = __byte_perm(s, 0, 0x1010);
        a = make_uint4(hmul2(e2m1x2_h2(v.c.x, 0), ss), hmul2(e2m1x2_h2(v.c.x, 1), ss), hmul2(e2m1x2_h2(v.c.x, 2), ss), hmul2(e2m1x2_h2(v.c.x, 3), ss));
        b = make_uint4(hmul2(e2m1x2_h2(v.c.y, 0), ss), hmul2(e2m1x2_h2(v.c.y, 1), ss), hmul2(e2m1x2_h2(v.c.y, 2), ss), hmul2(e2m1x2_h2(v.c.y, 3), ss));
    }
    *(uint4 *)dst = a;
    *(uint4 *)(dst + 8) = b;
}
// a lane's 4 dimensions (4 lane .. 4 lane + 3 of a head, 4 lanes a block) into the cache
__device__ __forceinline__ void kv4_write(uint8_t *base, int ring, int64_t slot, int head, int lane, float4 x) {
    uint32_t sc;
    const uint32_t q = nv4_quant4(x, 1.f, &sc);
    const int64_t e = slot * 2 + head;
    *(uint16_t *)(base + e * 64 + 2 * lane) = (uint16_t)q;
    if ((lane & 3) == 0) base[(int64_t)ring * 128 + e * 8 + lane / 4] = (uint8_t)sc;
}
