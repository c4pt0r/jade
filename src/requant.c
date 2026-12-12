// requant.c - CPU (re)quantization of weight rows into GGUF block formats Q4_K / Q5_K / Q6_K.
//
// The encoders follow llama.cpp's reference quantizers (quantize_row_q{4,5,6}_K_ref with make_qkx2_quants /
// make_qx_quants), so the result is what `llama-quantize` would produce without an importance matrix.
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "gguf.h"
#include "requant.h"

static inline int nearest_int(float f) { return (int)lrintf(f); }

static uint16_t f2h(float f) {   // float -> IEEE half, round to nearest even
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000, e = (x >> 23) & 0xff, m = x & 0x7fffff;
    if (e == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
    int ee = (int)e - 127 + 15;
    if (ee >= 31) return (uint16_t)(s | 0x7c00);
    if (ee <= 0) {   // subnormal
        if (ee < -10) return (uint16_t)s;
        m |= 0x800000;
        int shift = 14 - ee;
        uint32_t h = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(s | h);
    }
    uint32_t h = s | ((uint32_t)ee << 10) | (m >> 13), rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (uint16_t)h;
}
static float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, f = h & 1023, u;
    if (e == 0) { float v = ldexpf((float)f, -24); return s ? -v : v; }
    if (e == 31) u = s | 0x7f800000 | (f << 13);
    else u = s | ((e + 112) << 23) | (f << 13);
    float r;
    memcpy(&r, &u, 4);
    return r;
}

// scale/min search for an asymmetric block: x ~ scale * L - min, L in [0, nmax]
static float make_qkx2_quants(int n, int nmax, const float *x, const float *w, uint8_t *L, float *the_min, uint8_t *Laux,
                              float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0], sum_w = w[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        memset(L, 0, n);
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min), scale = 1 / iscale, best = 0;
    for (int i = 0; i < n; i++) {
        int l = nearest_int(iscale * (x[i] - min));
        L[i] = (uint8_t)(l < 0 ? 0 : l > nmax ? nmax : l);
        float diff = scale * L[i] + min - x[i];
        best += w[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; is++) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; i++) {
            int l = nearest_int(iscale * (x[i] - min));
            l = l < 0 ? 0 : l > nmax ? nmax : l;
            Laux[i] = (uint8_t)l;
            sum_l += w[i] * l;
            sum_l2 += w[i] * l * l;
            sum_xl += w[i] * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D, this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0;
            for (int i = 0; i < n; i++) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                mad += w[i] * diff * diff;
            }
            if (mad < best) {
                memcpy(L, Laux, n);
                best = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

// symmetric block with an rmse-optimal scale: x ~ scale * (L - nmax), L in [0, 2 nmax)
static float make_qx_quants(int n, int nmax, const float *x, int8_t *L) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; i++) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < 1e-30f) {
        memset(L, 0, n);
        return 0.f;
    }
    float iscale = -nmax / max, sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; i++) {
        int l = nearest_int(iscale * x[i]);
        l = l < -nmax ? -nmax : l > nmax - 1 ? nmax - 1 : l;
        L[i] = (int8_t)(l + nmax);
        float w = x[i] * x[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.f, best = scale * sumlx;
    for (int is = -9; is <= 9; is++) {
        if (is == 0) continue;
        iscale = -(nmax + 0.1f * is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; i++) {
            int l = nearest_int(iscale * x[i]);
            l = l < -nmax ? -nmax : l > nmax - 1 ? nmax - 1 : l;
            float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; i++) {
                int l = nearest_int(iscale * x[i]);
                L[i] = (int8_t)(nmax + (l < -nmax ? -nmax : l > nmax - 1 ? nmax - 1 : l));
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Q4_K (144 B) and Q5_K (176 B) blocks of 256: fp16 d, dmin; 12 B of 6-bit sub-block scales/mins; [qh 32 B;] qs 128 B
static void quant_k45(const float *x, uint8_t *out, int five) {
    const int nmax = five ? 31 : 15;
    uint8_t L[256], Laux[32], sc[12] = {0};
    float w[32], mins[8], scales[8], max_scale = 0, max_min = 0, sum_x2 = 0;
    for (int l = 0; l < 256; l++) sum_x2 += x[l] * x[l];
    float av_x = sqrtf(sum_x2 / 256);
    for (int j = 0; j < 8; j++) {
        for (int l = 0; l < 32; l++) w[l] = av_x + fabsf(x[32 * j + l]);
        scales[j] = five ? make_qkx2_quants(32, nmax, x + 32 * j, w, L + 32 * j, &mins[j], Laux, -0.5f, 0.1f, 15)
                         : make_qkx2_quants(32, nmax, x + 32 * j, w, L + 32 * j, &mins[j], Laux, -1.f, 0.1f, 20);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }
    float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f, inv_min = max_min > 0 ? 63.f / max_min : 0.f;
    for (int j = 0; j < 8; j++) {
        int ls = nearest_int(inv_scale * scales[j]), lm = nearest_int(inv_min * mins[j]);
        ls = ls > 63 ? 63 : ls; lm = lm > 63 ? 63 : lm;
        if (j < 4) { sc[j] = (uint8_t)ls; sc[j + 4] = (uint8_t)lm; }
        else {
            sc[j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
            sc[j - 4] |= (uint8_t)((ls >> 4) << 6);
            sc[j] |= (uint8_t)((lm >> 4) << 6);
        }
    }
    uint16_t dh = f2h(max_scale / 63.f), mh = f2h(max_min / 63.f);
    float d = h2f(dh), dmin = h2f(mh);
    for (int j = 0; j < 8; j++) {
        uint8_t s, mm;
        get_scale_min_k4(j, sc, &s, &mm);
        float dd = d * s;
        if (!dd) continue;
        float dm = dmin * mm;
        for (int ii = 0; ii < 32; ii++) {
            int l = nearest_int((x[32 * j + ii] + dm) / dd);
            L[32 * j + ii] = (uint8_t)(l < 0 ? 0 : l > nmax ? nmax : l);
        }
    }
    memcpy(out, &dh, 2);
    memcpy(out + 2, &mh, 2);
    memcpy(out + 4, sc, 12);
    if (!five) {
        uint8_t *q = out + 16;
        for (int j = 0; j < 256; j += 64) {
            for (int l = 0; l < 32; l++) q[l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
            q += 32;
        }
    } else {
        uint8_t *qh = out + 16, *ql = out + 48;
        memset(qh, 0, 32);
        uint8_t m1 = 1, m2 = 2;
        for (int n = 0; n < 256; n += 64) {
            for (int j = 0; j < 32; j++) {
                int l1 = L[n + j], l2 = L[n + j + 32];
                if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
                if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
                ql[j] = (uint8_t)(l1 | (l2 << 4));
            }
            m1 <<= 2; m2 <<= 2;
            ql += 32;
        }
    }
}

// Q6_K (210 B) blocks of 256: ql 128 B, qh 64 B, 16 int8 scales, fp16 d
static void quant_k6(const float *x, uint8_t *out) {
    int8_t L[256];
    float scales[16], max_scale = 0, max_abs = 0;
    for (int ib = 0; ib < 16; ib++) {
        float s = make_qx_quants(16, 32, x + 16 * ib, L + 16 * ib);
        scales[ib] = s;
        if (fabsf(s) > max_abs) { max_abs = fabsf(s); max_scale = s; }
    }
    uint8_t *ql = out, *qh = out + 128;
    int8_t *sc = (int8_t *)(out + 192);
    if (max_abs < 1e-30f) {
        memset(out, 0, 210);
        return;
    }
    float iscale = -128.f / max_scale;
    uint16_t dh = f2h(1 / iscale);
    memcpy(out + 208, &dh, 2);
    float d = h2f(dh);
    for (int ib = 0; ib < 16; ib++) {
        int v = nearest_int(iscale * scales[ib]);
        sc[ib] = (int8_t)(v > 127 ? 127 : v);
    }
    uint8_t Lu[256];
    for (int j = 0; j < 16; j++) {
        float dd = d * sc[j];
        if (!dd) { memset(Lu + 16 * j, 32, 16); continue; }
        for (int ii = 0; ii < 16; ii++) {
            int l = nearest_int(x[16 * j + ii] / dd);
            l = l < -32 ? -32 : l > 31 ? 31 : l;
            Lu[16 * j + ii] = (uint8_t)(l + 32);
        }
    }
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; l++) {
            uint8_t q1 = Lu[j + l] & 0xF, q2 = Lu[j + l + 32] & 0xF, q3 = Lu[j + l + 64] & 0xF, q4 = Lu[j + l + 96] & 0xF;
            ql[l] = (uint8_t)(q1 | (q3 << 4));
            ql[l + 32] = (uint8_t)(q2 | (q4 << 4));
            qh[l] = (uint8_t)((Lu[j + l] >> 4) | ((Lu[j + l + 32] >> 4) << 2) | ((Lu[j + l + 64] >> 4) << 4) | ((Lu[j + l + 96] >> 4) << 6));
        }
        ql += 64;
        qh += 32;
    }
}

// one row of a GGUF tensor (Q8_0 / Q4_K / Q5_K / Q6_K / BF16 / F32) to floats
void dequant_row(int type, const uint8_t *src, float *dst, int64_t n) {
    if (type == GGML_Q8_0) {
        for (int64_t b = 0; b < n / 32; b++) {
            const uint8_t *s = src + b * 34;
            uint16_t dh;
            memcpy(&dh, s, 2);
            float d = h2f(dh);
            for (int i = 0; i < 32; i++) dst[b * 32 + i] = d * (int8_t)s[2 + i];
        }
    } else if (type == GGML_Q4_K || type == GGML_Q5_K) {
        int five = type == GGML_Q5_K, nb = five ? 176 : 144;
        for (int64_t b = 0; b < n / 256; b++) {
            const uint8_t *s = src + b * nb, *qh = s + 16, *ql = s + (five ? 48 : 16);
            uint16_t dh, mh;
            memcpy(&dh, s, 2); memcpy(&mh, s + 2, 2);
            float d = h2f(dh), dmin = h2f(mh);
            float *y = dst + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is, s + 4, &sc, &m);
                float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, s + 4, &sc, &m);
                float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; l++) y[j + l] = d1 * ((ql[l] & 0xF) + (five && (qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * ((ql[l] >> 4) + (five && (qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32;
                is += 2;
                u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (type == GGML_Q6_K) {
        for (int64_t b = 0; b < n / 256; b++) {
            const uint8_t *s = src + b * 210, *ql = s, *qh = s + 128;
            const int8_t *sc = (const int8_t *)(s + 192);
            uint16_t dh;
            memcpy(&dh, s + 208, 2);
            float d = h2f(dh), *y = dst + b * 256;
            for (int n2 = 0; n2 < 256; n2 += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[n2 + l] = d * sc[is] * q1;
                    y[n2 + l + 32] = d * sc[is + 2] * q2;
                    y[n2 + l + 64] = d * sc[is + 4] * q3;
                    y[n2 + l + 96] = d * sc[is + 6] * q4;
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
    } else if (type == GGML_BF16) {
        for (int64_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)((const uint16_t *)src)[i] << 16;
            memcpy(&dst[i], &u, 4);
        }
    } else if (type == GGML_F32) memcpy(dst, src, n * 4);
}

void quant_row(int type, const float *x, uint8_t *dst, int64_t n) {
    if (type == GGML_Q8_0) {   // 34 B blocks of 32: fp16 scale = amax / 127, int8 codes
        for (int64_t b = 0; b < n / 32; b++) {
            float amax = 0;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[b * 32 + i]));
            uint16_t dh = f2h(amax / 127.f);
            float d = h2f(dh), id = d ? 1.f / d : 0.f;
            memcpy(dst + b * 34, &dh, 2);
            for (int i = 0; i < 32; i++) {
                int q = nearest_int(x[b * 32 + i] * id);
                dst[b * 34 + 2 + i] = (uint8_t)(int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
            }
        }
        return;
    }
    for (int64_t b = 0; b < n / 256; b++) {
        if (type == GGML_Q6_K) quant_k6(x + b * 256, dst + b * 210);
        else quant_k45(x + b * 256, dst + b * (type == GGML_Q5_K ? 176 : 144), type == GGML_Q5_K);
    }
}

// QT_Q4D (the drafter's 4-bit GEMV, see k_df_gemv4 in drafter_kernels.cu): row r of a matrix of `cols` columns into the tiled
// code / scale planes. Per block of 32: the scale of the least squared error among amax / s, s = 7 .. 8.5 (either sign).
void q4d_put(uint8_t *w, uint16_t *s, int64_t r, int cols, const float *x) {
    int64_t tile = r / 16, np2 = cols / 64;
    int rr = (int)(r % 16), g = rr % 8, hi = rr / 8;
    for (int c = 0; c < cols / 32; c++) {
        const float *b = x + 32 * c;
        float amax = 0.f, mx = 0.f;
        for (int i = 0; i < 32; i++) if (fabsf(b[i]) > amax) { amax = fabsf(b[i]); mx = b[i]; }
        float bestd = 0.f, beste = INFINITY;
        for (int k = 0; k <= 12 && amax > 0.f; k++) {
            float d = h2f(f2h((k % 2 ? -mx : mx) / (7.f + 0.25f * (k / 2)))), e = 0.f;
            if (d == 0.f) continue;
            for (int i = 0; i < 32; i++) {
                int q = nearest_int(b[i] / d) + 8;
                q = q < 0 ? 0 : q > 15 ? 15 : q;
                float v = b[i] - d * (q - 8);
                e += v * v;
            }
            if (e < beste) { beste = e; bestd = d; }
        }
        int p = c / 2, h = c % 2;
        s[((tile * np2 + p) * 16 + rr) * 2 + h] = f2h(bestd);
        for (int t = 0; t < 4; t++) {
            uint32_t word = 0;
            for (int j = 0; j < 8; j++) {
                int q = bestd != 0.f ? nearest_int(b[8 * t + j] / bestd) + 8 : 8;
                q = q < 0 ? 0 : q > 15 ? 15 : q;
                word |= (uint32_t)q << (j < 4 ? 8 * j : 8 * (j - 4) + 4);
            }
            memcpy(w + (((tile * np2 + p) * 32 + g * 4 + t) * 4 + 2 * h + hi) * 4, &word, 4);
        }
    }
}
