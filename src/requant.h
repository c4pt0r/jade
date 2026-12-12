// CPU requantization helpers (see requant.c)
#pragma once
#include <stdint.h>

void dequant_row(int type, const uint8_t *src, float *dst, int64_t n);   // GGUF row -> floats
void quant_row(int type, const float *x, uint8_t *dst, int64_t n);       // floats -> Q4_K / Q5_K / Q6_K blocks
void q4d_put(uint8_t *w, uint16_t *s, int64_t r, int cols, const float *x);   // a row into the QT_Q4D planes
