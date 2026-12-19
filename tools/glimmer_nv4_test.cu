// glimmer_nv4_test.cu - checks the NVFP4 matmuls and row kernels (glimmer_nv4.cu, glimmer_kernels.cu) against a
// double-precision host reference on random data. Build and run (needs the GPU):
//   make && nvcc -O2 -gencode arch=compute_120a,code=sm_120a -Isrc -o build/nv4_test tools/glimmer_nv4_test.cu \
//        build/glimmer_nv4.o build/glimmer_kernels.o -lcuda && build/nv4_test
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "glimmer.h"

static const float E2M1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
static float e4m3(uint8_t v) {
    int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    float f = e ? ldexpf(1 + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
    return s ? -f : f;
}
static uint32_t rs = 12345;
static uint32_t rnd() { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static float frnd() { return (rnd() & 0xFFFF) / 32768.f - 1.f; }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T *up(const T *h, size_t n) { T *d; CK(cudaMalloc(&d, n * sizeof(T))); CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); return d; }

// a random NVFP4 matrix [rows][cols] in the row layout, its values in w (natural order)
static NW mk_w(int rows, int cols, int perm, double **wv) {
    const int64_t ld = NW_LD(cols);
    uint8_t *b = (uint8_t *)malloc(rows * ld);
    *wv = (double *)malloc((size_t)rows * cols * 8);
    const float g = 1e-3f;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols / 2; c++) b[r * ld + c] = (uint8_t)rnd();
        for (int c = 0; c < cols / 16; c++) b[r * ld + cols / 2 + c] = (uint8_t)(0x28 + rnd() % 40);   // e4m3 0.125 .. ~30
        for (int c = 0; c < cols; c++)
            (*wv)[(size_t)r * cols + c] = (double)E2M1[(b[r * ld + c / 2] >> (4 * (c & 1))) & 15] * e4m3(b[r * ld + cols / 2 + c / 16]) * g;
    }
    NW w = {rows, cols, up(b, rows * ld), g, perm};
    free(b);
    if (perm) { gn_perm(w.w, rows, cols, 0); CK(cudaDeviceSynchronize()); }
    return w;
}
static XF4 mk_x4(int T, int cols, double **xv) {
    uint8_t *q = (uint8_t *)malloc((size_t)T * cols / 2), *s = (uint8_t *)malloc((size_t)T * cols / 16);
    float *r = (float *)malloc(T * 4);
    *xv = (double *)malloc((size_t)T * cols * 8);
    for (int t = 0; t < T; t++) {
        r[t] = 0.01f * (1 + t % 7);
        for (int c = 0; c < cols / 2; c++) q[(size_t)t * cols / 2 + c] = (uint8_t)rnd();
        for (int c = 0; c < cols / 16; c++) s[(size_t)t * cols / 16 + c] = (uint8_t)(0x30 + rnd() % 40);
        for (int c = 0; c < cols; c++)
            (*xv)[(size_t)t * cols + c] = (double)E2M1[(q[(size_t)t * cols / 2 + c / 2] >> (4 * (c & 1))) & 15] * e4m3(s[(size_t)t * cols / 16 + c / 16]) * r[t];
    }
    XF4 x = {up(q, (size_t)T * cols / 2), up(s, (size_t)T * cols / 16), up(r, T)};
    free(q); free(s); free(r);
    return x;
}
static XH mk_xh(int T, int cols, double **xv) {
    uint16_t *h = (uint16_t *)malloc((size_t)T * cols * 2);
    float *r = (float *)malloc(T * 4);
    *xv = (double *)malloc((size_t)T * cols * 8);
    for (int t = 0; t < T; t++) {
        r[t] = ldexpf(1.f, t % 5);
        for (int c = 0; c < cols; c++) {
            __half v = __float2half_rn(frnd() * 0.25f);
            h[(size_t)t * cols + c] = __half_as_ushort(v);
            (*xv)[(size_t)t * cols + c] = (double)__half2float(v) * r[t];
        }
    }
    XH x = {up(h, (size_t)T * cols), up(r, T)};
    free(h); free(r);
    return x;
}
// relative max error of y (fp32 [T][ldy], nparts partials ys apart) against W . x
static double check(const char *name, const double *wv, const double *xv, int rows, int cols, int T, const float *dy, int64_t ldy,
                    int nparts, int64_t ys) {
    size_t n = nparts > 1 ? (size_t)(nparts - 1) * ys + (size_t)T * ldy : (size_t)T * ldy;
    float *y = (float *)malloc(n * 4);
    CK(cudaMemcpy(y, dy, n * 4, cudaMemcpyDeviceToHost));
    double err = 0, mag = 0;
    for (int t = 0; t < T; t++)
        for (int r = 0; r < rows; r++) {
            double s = 0;
            for (int c = 0; c < cols; c++) s += wv[(size_t)r * cols + c] * xv[(size_t)t * cols + c];
            double got = 0;
            for (int p = 0; p < nparts; p++) got += y[p * ys + (size_t)t * ldy + r];
            err = fmax(err, fabs(got - s));
            mag = fmax(mag, fabs(s));
        }
    printf("%-34s T %4d rows %5d K %5d: max |err| / max |y| = %.3e\n", name, T, rows, cols, err / mag);
    free(y);
    return err / mag;
}

static void gh_debug(float *y) {   // GLIMMER_NV4_DEBUG: where gn_gemmh's errors are (one K stage, one tile)
    double *wv, *xv;
    const int R = 256, T = 128, K = 256;
    NW w = mk_w(R, K, 1, &wv);
    XH x = mk_xh(T, K, &xv);
    gn_gemmh(w, x, T, y, R, 0);
    CK(cudaDeviceSynchronize());
    float *h = (float *)malloc(R * T * 4);
    CK(cudaMemcpy(h, y, R * T * 4, cudaMemcpyDeviceToHost));
    double er[16] = {0}, et[8] = {0}, ew[8] = {0};
    for (int t = 0; t < T; t++)
        for (int r = 0; r < R; r++) {
            double s = 0;
            for (int c = 0; c < K; c++) s += wv[(size_t)r * K + c] * xv[(size_t)t * K + c];
            double e = fabs(h[t * R + r] - s);
            er[r % 16] = fmax(er[r % 16], e); et[t % 8] = fmax(et[t % 8], e); ew[(r / 64) * 2 + t / 64] = fmax(ew[(r / 64) * 2 + t / 64], e);
        }
    printf("err by row %% 16:"); for (int i = 0; i < 16; i++) printf(" %.2g", er[i]); printf("\n");
    printf("err by tok %% 8:"); for (int i = 0; i < 8; i++) printf(" %.2g", et[i]); printf("\n");
    printf("err by warp:"); for (int i = 0; i < 8; i++) printf(" %.2g", ew[i]); printf("\n");
    printf("y[0][0..3] %g %g %g %g\n", h[0], h[1], h[2], h[3]);
    double s0 = 0; for (int c = 0; c < K; c++) s0 += wv[c] * xv[c]; printf("ref[0][0] %g\n", s0);
}
// GLIMMER_NV4_BENCH=T: the prefill GEMMs at the model's shapes (random data), median of 10
static void bench(int T) {
    auto mkw = [](int rows, int cols, int perm) {
        NW w = {rows, cols, NULL, 1e-3f, perm};
        CK(cudaMalloc(&w.w, (size_t)rows * NW_LD(cols)));
        CK(cudaMemset(w.w, 0x23, (size_t)rows * NW_LD(cols)));
        return w;
    };
    NW gu = mkw(2 * GL_FF, GL_HID, 0), dn = mkw(GL_HID, GL_FF, 0), qkvg = mkw(GL_QKVG, GL_HID, 1), o = mkw(GL_HID, GL_QD, 1);
    XF4 x4, h4;
    XH xh;
    CK(cudaMalloc(&x4.q, (size_t)T * GL_HID / 2)); CK(cudaMalloc(&x4.s, (size_t)T * GL_HID / 16)); CK(cudaMalloc(&x4.r, T * 4));
    CK(cudaMalloc(&h4.q, (size_t)T * GL_FF / 2)); CK(cudaMalloc(&h4.s, (size_t)T * GL_FF / 16)); CK(cudaMalloc(&h4.r, T * 4));
    CK(cudaMalloc(&xh.h, (size_t)T * GL_HID * 2)); CK(cudaMalloc(&xh.r, T * 4));
    CK(cudaMemset(x4.q, 0x31, (size_t)T * GL_HID / 2)); CK(cudaMemset(x4.s, 0x38, (size_t)T * GL_HID / 16));
    CK(cudaMemset(h4.q, 0x31, (size_t)T * GL_FF / 2)); CK(cudaMemset(h4.s, 0x38, (size_t)T * GL_FF / 16));
    CK(cudaMemset(xh.h, 0x11, (size_t)T * GL_HID * 2));
    float *y;
    CK(cudaMalloc(&y, (size_t)T * GL_QKVG * 4));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto tm = [&](const char *name, double flop, auto f) {
        float ms[10];
        for (int i = 0; i < 3; i++) f();
        for (int i = 0; i < 10; i++) { cudaEventRecord(e0); f(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms[i], e0, e1); }
        for (int i = 1; i < 10; i++) for (int j = i; j > 0 && ms[j] < ms[j - 1]; j--) { float t = ms[j]; ms[j] = ms[j - 1]; ms[j - 1] = t; }
        printf("%-12s T %5d: %8.3f ms  %7.1f TFLOPS\n", name, T, ms[5], flop / ms[5] / 1e9);
    };
    tm("gate_up", 2.0 * T * 2 * GL_FF * GL_HID, [&] { gn_gemm4_swiglu(gu, x4, T, 100.f, h4, 0); });
    tm("down", 2.0 * T * GL_HID * GL_FF, [&] { gn_gemm4(dn, h4, T, y, GL_HID, 0); });
    tm("qkvg", 2.0 * T * GL_QKVG * GL_HID, [&] { gn_gemmh(qkvg, xh, T, y, GL_QKVG, 0); });
    tm("o_proj", 2.0 * T * GL_HID * GL_QD, [&] { gn_gemmh(o, xh, T, y, GL_HID, 0); });
    CK(cudaGetLastError());
}
int main() {
    if (getenv("GLIMMER_NV4_BENCH")) { bench(atoi(getenv("GLIMMER_NV4_BENCH"))); return 0; }
    double *wv, *xv;
    float *y;
    CK(cudaMalloc(&y, (size_t)64 << 20));
    if (getenv("GLIMMER_NV4_DEBUG")) { gh_debug(y); return 0; }
    // W4A16 GEMV
    {
        NW w = mk_w(200, 6656, 1, &wv);
        for (int T : {1, 5, 8, 9, 16}) {
            XH x = mk_xh(T, 6656, &xv);
            int n = gn_gemvh(w, x, T, y, 256, MAXT * 256, 0);
            CK(cudaDeviceSynchronize());
            check("gn_gemvh", wv, xv, 200, 6656, T, y, 256, n, MAXT * 256);
            free(xv);
        }
        free(wv);
        NW w2 = mk_w(136, 4096, 1, &wv);
        XH x = mk_xh(16, 4096, &xv);
        int n = gn_gemvh(w2, x, 16, y, 256, MAXT * 256, 0);
        CK(cudaDeviceSynchronize());
        check("gn_gemvh K=4096", wv, xv, 136, 4096, 16, y, 256, n, MAXT * 256);
        free(wv); free(xv);
    }
    // W4A4 GEMV
    {
        NW w = mk_w(120, 6656, 0, &wv);
        for (int T : {1, 8, 16}) {
            XF4 x = mk_x4(T, 6656, &xv);
            int n = gn_gemv4(w, x, T, y, 128, MAXT * 128, 0);
            CK(cudaDeviceSynchronize());
            check("gn_gemv4", wv, xv, 120, 6656, T, y, 128, n, MAXT * 128);
            free(xv);
        }
        free(wv);
        NW w3 = mk_w(64, 19968, 0, &wv);
        XF4 x = mk_x4(11, 19968, &xv);
        int n = gn_gemv4(w3, x, 11, y, 64, MAXT * 64, 0);
        CK(cudaDeviceSynchronize());
        check("gn_gemv4 K=19968 (3 slices)", wv, xv, 64, 19968, 11, y, 64, n, MAXT * 64);
        free(wv); free(xv);
    }
    // W4A4 GEMM
    {
        NW w = mk_w(512, 6656, 0, &wv);
        XF4 x = mk_x4(300, 6656, &xv);
        gn_gemm4(w, x, 300, y, 600, 0);
        CK(cudaDeviceSynchronize());
        check("gn_gemm4", wv, xv, 512, 6656, 300, y, 600, 1, 0);
        free(wv); free(xv);
    }
    // W4A16 GEMM
    {
        NW w = mk_w(384, 6656, 1, &wv);
        XH x = mk_xh(200, 6656, &xv);
        gn_gemmh(w, x, 200, y, 400, 0);
        CK(cudaDeviceSynchronize());
        check("gn_gemmh", wv, xv, 384, 6656, 200, y, 400, 1, 0);
        free(wv); free(xv);
    }
    // gate/up GEMM with SwiGLU + NVFP4 epilogue: compare silu(g) u with the dequantized output (relative to the block max)
    {
        const int F = 256, T = 150, K = 6656;
        NW w = mk_w(2 * F, K, 0, &wv);
        XF4 x = mk_x4(T, K, &xv);
        XF4 o;
        CK(cudaMalloc(&o.q, T * F / 2)); CK(cudaMalloc(&o.s, T * F / 16)); CK(cudaMalloc(&o.r, T * 4));
        double hmax = 0;   // the static scale as the checkpoint's: from the largest |h|
        for (int t = 0; t < T; t++)
            for (int f = 0; f < F; f++) {
                double gg = 0, uu = 0;
                for (int c = 0; c < K; c++) { gg += wv[(size_t)f * K + c] * xv[(size_t)t * K + c]; uu += wv[(size_t)(F + f) * K + c] * xv[(size_t)t * K + c]; }
                hmax = fmax(hmax, fabs(gg / (1 + exp(-gg)) * uu));
            }
        const float gs = (float)(2688.0 / (1.5 * hmax));
        gn_gemm4_swiglu(w, x, T, gs, o, 0);
        CK(cudaDeviceSynchronize());
        uint8_t *q = (uint8_t *)malloc(T * F / 2), *s = (uint8_t *)malloc(T * F / 16);
        float *r = (float *)malloc(T * 4);
        CK(cudaMemcpy(q, o.q, T * F / 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s, o.s, T * F / 16, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r, o.r, T * 4, cudaMemcpyDeviceToHost));
        double err = 0, bad = 0;
        int nb = 0;
        for (int t = 0; t < T; t++)
            for (int b = 0; b < F / 16; b++) {
                double h[16], m = 0;
                for (int i = 0; i < 16; i++) {
                    const int f = b * 16 + i;
                    double gg = 0, uu = 0;
                    for (int c = 0; c < K; c++) { gg += wv[(size_t)f * K + c] * xv[(size_t)t * K + c]; uu += wv[(size_t)(F + f) * K + c] * xv[(size_t)t * K + c]; }
                    h[i] = gg / (1 + exp(-gg)) * uu;
                    m = fmax(m, fabs(h[i]));
                }
                const double sc = e4m3(s[t * F / 16 + b]);
                for (int i = 0; i < 16; i++) {
                    const int f = b * 16 + i;
                    const double v = E2M1[(q[t * F / 2 + f / 2] >> (4 * (f & 1))) & 15] * sc * r[t];
                    const double e = fabs(v - h[i]) / (m > 0 ? m : 1);
                    err = fmax(err, e);
                    if (e > 0.18) { if (bad < 12) printf("  bad t %d f %d: got %g want %g (block max %g, sc %g r %g)\n", t, f, v, h[i], m, sc, r[t]); bad++; }   // half the largest e2m1 step relative to the block max (6), plus slack
                }
                nb++;
            }
        printf("%-34s T %4d F %5d: max |dq - h| / block max = %.3f (fp4 + e4m3 rounding: <= ~0.18), %g bad of %d blocks\n", "gn_gemm4_swiglu",
               T, F, err, bad, nb);
        free(wv); free(xv); free(q); free(s); free(r);
    }
    // row kernel: norm -> XF4 and XH
    {
        const int T = 3;
        float *h = (float *)malloc(T * GL_HID * 4), *w = (float *)malloc(GL_HID * 4);
        for (int i = 0; i < T * GL_HID; i++) h[i] = frnd() * (1 + (i % 97 == 0) * 20);
        for (int i = 0; i < GL_HID; i++) w[i] = 1 + 0.5f * frnd();
        float *dh = up(h, T * GL_HID), *dw = up(w, GL_HID);
        GlOut o = {};
        o.kind = GO_XF4;
        CK(cudaMalloc(&o.f.q, T * GL_HID / 2)); CK(cudaMalloc(&o.f.s, T * GL_HID / 16)); CK(cudaMalloc(&o.f.r, T * 4));
        gl_norm_out(dh, dw, 1e-5f, o, T, 0);
        GlOut oh = {};
        oh.kind = GO_XH;
        CK(cudaMalloc(&oh.h.h, T * GL_HID * 2)); CK(cudaMalloc(&oh.h.r, T * 4));
        gl_norm_out(dh, dw, 1e-5f, oh, T, 0);
        CK(cudaDeviceSynchronize());
        uint8_t *q = (uint8_t *)malloc(T * GL_HID / 2), *s = (uint8_t *)malloc(T * GL_HID / 16);
        float *r = (float *)malloc(T * 4), *rh = (float *)malloc(T * 4);
        uint16_t *hh = (uint16_t *)malloc(T * GL_HID * 2);
        CK(cudaMemcpy(q, o.f.q, T * GL_HID / 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s, o.f.s, T * GL_HID / 16, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r, o.f.r, T * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hh, oh.h.h, T * GL_HID * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rh, oh.h.r, T * 4, cudaMemcpyDeviceToHost));
        double e4 = 0, eh = 0, hm = 0;
        for (int t = 0; t < T; t++) {
            double ss = 0;
            for (int c = 0; c < GL_HID; c++) ss += (double)h[t * GL_HID + c] * h[t * GL_HID + c];
            const double rr = 1 / sqrt(ss / GL_HID + 1e-5);
            for (int b = 0; b < GL_HID / 16; b++) {
                double m = 0, x[16];
                for (int i = 0; i < 16; i++) { x[i] = h[t * GL_HID + b * 16 + i] * rr * w[b * 16 + i]; m = fmax(m, fabs(x[i])); }
                for (int i = 0; i < 16; i++) {
                    const int c = b * 16 + i;
                    const double v = E2M1[(q[t * GL_HID / 2 + c / 2] >> (4 * (c & 1))) & 15] * e4m3(s[t * GL_HID / 16 + b]) * r[t];
                    e4 = fmax(e4, fabs(v - x[i]) / (m > 0 ? m : 1));
                    const double vh = __half2float(__ushort_as_half(hh[t * GL_HID + c])) * rh[t];
                    eh = fmax(eh, fabs(vh - x[i]) / fabs(x[i] + 1e-30) * (fabs(x[i]) > 1e-3));
                    hm = fmax(hm, fabs(__half2float(__ushort_as_half(hh[t * GL_HID + c]))));
                }
            }
        }
        printf("%-34s XF4: max |dq - x| / block max = %.3f (<= 0.167); XH: max rel err %.2e, max |h| %.3f (<= 0.25)\n", "gl_norm_out", e4, eh, hm);
    }
    // prefill attention: T rows at position p0 over fp16 K / V caches, against a double softmax (local and global)
    for (int local = 0; local < 2; local++) {
        const int p0 = 2500, T = 300, ring = local ? GL_WIN + 4096 : 4096, n = p0 + T;
        __half *q = (__half *)malloc((size_t)T * GL_NH * GL_HD * 2), *K = (__half *)malloc((size_t)ring * GL_KVD * 2),
               *V = (__half *)malloc((size_t)ring * GL_KVD * 2);
        for (int i = 0; i < T * GL_NH * GL_HD; i++) q[i] = __float2half(frnd() * 3.f);
        for (int i = 0; i < ring * GL_KVD; i++) { K[i] = __float2half(frnd() * 2.f); V[i] = __float2half(frnd() * 5.f); }
        int *dpos;
        unsigned *cnt;
        float *part;
        CK(cudaMalloc(&dpos, 4)); CK(cudaMalloc(&cnt, 4)); CK(cudaMalloc(&part, (size_t)T * GL_NH * (GL_HD + 2) * 4));
        CK(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice));
        __half *dq = up(q, (size_t)T * GL_NH * GL_HD), *dK = up(K, (size_t)ring * GL_KVD), *dV = up(V, (size_t)ring * GL_KVD);
        for (int which = 0; which < 2; which++) {
        if (which) gl_pf_attention(dq, dK, dV, ring, 0, dpos, local, part, T, cnt, 0);
        else gl_attn_splits(dq, dK, dV, ring, 0, dpos, local, 1, 1 << 24, part, T, GlPf{NULL, 0}, 0);
        CK(cudaDeviceSynchronize());
        float *o = (float *)malloc((size_t)T * GL_NH * (GL_HD + 2) * 4);
        CK(cudaMemcpy(o, part, (size_t)T * GL_NH * (GL_HD + 2) * 4, cudaMemcpyDeviceToHost));
        double err = 0, mag = 0;
        for (int t = 0; t < T; t += 7)
            for (int h = 0; h < GL_NH; h++) {
                const int pt = p0 + t, lt = local ? (pt - GL_WIN + 1 > 0 ? pt - GL_WIN + 1 : 0) : 0, g = h / 16;
                double *sc = (double *)malloc((size_t)(pt - lt + 1) * 8), mx = -1e300, den = 0;
                for (int k = lt; k <= pt; k++) {
                    double d = 0;
                    for (int i = 0; i < GL_HD; i++)
                        d += (double)__half2float(q[((size_t)t * GL_NH + h) * GL_HD + i]) * __half2float(K[((size_t)(k % ring) * GL_NKV + g) * GL_HD + i]);
                    sc[k - lt] = d / sqrt(128.0);
                    mx = fmax(mx, sc[k - lt]);
                }
                for (int k = lt; k <= pt; k++) den += exp(sc[k - lt] - mx);
                for (int i = 0; i < GL_HD; i++) {
                    double num = 0;
                    for (int k = lt; k <= pt; k++) num += exp(sc[k - lt] - mx) * __half2float(V[((size_t)(k % ring) * GL_NKV + g) * GL_HD + i]);
                    const double ref = num / den, got = o[((size_t)t * GL_NH + h) * (GL_HD + 2) + i];
                    err = fmax(err, fabs(ref - got)); mag = fmax(mag, fabs(ref));
                }
                free(sc);
            }
        printf("%-34s %s p0 %d T %d: max |err| / max |o| = %.3e\n", which ? "gl_pf_attention" : "gl_attn_splits (decode kernel)", local ? "local " : "global", p0, T, err / mag);
        }
    }
    printf("done\n");
    return 0;
}
