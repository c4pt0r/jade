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
