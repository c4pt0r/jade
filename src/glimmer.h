// glimmer.h - the Muse Glimmer 1.5 (30B dense) model path: constants, weights, buffers, kernel interface.
//
// A second model in jade, selected by the GGUF architecture ("muse-glimmer", `jade --model FILE.gguf`). It shares
// jade's infrastructure (the GGUF reader, the int8-activation GEMVs and prefill GEMMs, argmax, the launch / PDL
// conventions) and has its own host module (glimmer.c) and kernels (glimmer_kernels.cu). docs/GLIMMER.md has the
// design. The model, per token (h: the residual stream, 6656 floats):
//   h = rms(embed[tok])                                            (weightless RMSNorm, eps 1e-5)
//   per layer l (52):
//     x = rms(h) * w_in                                            (the GGUF folds Gemma's 1 + w into w)
//     q, k, v, g = x Wq, x Wk, x Wv, x Wgate                       (32 q heads, 2 kv heads, head dim 128)
//     q = rms(q) * 3.87, k = rms(k)                                 (per head; GGUF: q_norm = 3.87, k_norm = 1)
//     rope(q, k) on local layers (interleaved pairs, theta 5e5); global layers (l % 4 == 3) are NoPE
//     a = softmax(q k^T / sqrt(128)) v, local layers over keys i-2047..i
//     h += rms(sigmoid(g) * a Wo) * w_post_attn                     (eps 1e-8)
//     h += rms(down(silu(y Wgate) * y Wup)) * w_post_ffn,  y = rms(h) * w_ffn   (post norm eps 1e-8)
//   logits = 20 tanh(lm_head(rms(h) * w_out) * 0.19611613 / 20)
#pragma once
#include <stdint.h>

#include "gguf.h"
#include "kernels.h"

#define GL_HID 6656
#define GL_FF 19968
#define GL_NL 52
#define GL_NH 32          // query heads
#define GL_NKV 2          // key / value heads (16 query heads each)
#define GL_HD 128
#define GL_QD (GL_NH * GL_HD)          // 4096
#define GL_KVD (GL_NKV * GL_HD)        // 256
#define GL_QKVG (2 * GL_QD + 2 * GL_KVD)   // in-projection row: [q 4096 | k 256 | v 256 | gate 4096]
#define GL_GOFF (GL_QD + 2 * GL_KVD)   // gate offset in the in-projection row
#define GL_VOCAB 202048
#define GL_WIN 2048       // sliding window of the local layers (keys i-2047..i)
#define GL_BOS 200000
#define GL_EOS 200001     // <|end_of_text|>
#define GL_EOT 200008     // <|eot|>
#define GL_EPS 1e-5f
#define GL_POST_EPS 1e-8f
#define GL_LOGIT_MUL 0.19611613513818404f
#define GL_SOFTCAP 20.0f
#define GL_ATT_SPLIT 256  // key splits of a decode attention launch on a global layer (grid x; their size is set on the device)
#define GL_ATT_SPLIT_LOCAL 64   // on a local layer (at most GL_WIN + 15 keys: one or two 32-key tiles a split)
#define GL_PF_CHUNK 4096  // default prefill chunk (GLIMMER_PF_CHUNK)

#ifdef __cplusplus
extern "C" {
#endif
// glimmer_kernels.cu
void gl_set_rope(double theta);
void gl_embed(const uint8_t *table, const int *tokens, const int *pos, float *h, int T, cudaStream_t st);
void gl_norm_quant(const float *h, const float *w, float eps, QX xq, float *xout, int T, cudaStream_t st);
void gl_add_norm_quant(float *h, const float *y, int ny, int64_t ys, const float *wpost, const float *wnext, QX xq, float *xout, int T,
                       cudaStream_t st);
// glimmer_gemv.cu
int gl_gemv(QW W, QX xq, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st);
void gl_qk_prep(const float *qkvg, const float *q_norm, const float *k_norm, const int *pos, int rope, void *Kc, void *Vc, int ring,
                void *qh, int T, cudaStream_t st);
void gl_attention(const void *qh, const void *Kc, const void *Vc, int ring, const int *pos, int local, int nsplit, float *part,
                  const float *qkvg, QX xq, float *out, int T, cudaStream_t st);
void gl_attention_ref(const void *qh, const void *Kc, const void *Vc, int ring, const int *pos, int local, float *part,
                      const float *qkvg, QX xq, float *out, int T, cudaStream_t st);
void gl_softcap(float *logits, int64_t n, cudaStream_t st);
void gl_nll(const float *logits, const int *target, int rows, float *nll, int *top1, cudaStream_t st);
void gl_rownorm(const float *h, int T, float *out, cudaStream_t st);
void gl_set_int(int *p, int v, cudaStream_t st);
void gl_add_int(int *p, int v, cudaStream_t st);
#ifdef __cplusplus
}
#endif

typedef struct {
    int local;                   // sliding-window layer (RoPE, ring cache) or global (NoPE, full cache)
    QW wqkvg, wo, wgu, wdown;    // wqkvg = [q; k; v; gate], wgu = [gate; up]
    float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm, *q_norm, *k_norm;
    uint16_t *K, *V;             // fp16 caches [ring][2 kv heads][128], position p at slot p % ring
    int ring;                    // slots: max_ctx (global) or GL_WIN + chunk (local, see glimmer.c)
} GLayer;

typedef struct {
    GGUF g;
    GLayer L[GL_NL];
    const uint8_t *embed;        // token_embd, Q4_K rows on the device
    QW lm_head;
    float *out_norm;
    int max_ctx, chunk;
    // decode window buffers (T <= MAXT) and prefill chunk buffers share these, sized for max(chunk, MAXT) rows
    float *h, *qkvg, *y, *gu, *part, *logits, *attn;
    void *qh;                    // fp16 queries after norm / RoPE [rows][32][128]
    QX xq, hq;                   // int8 activations: the matmul input; the SwiGLU output (prefill)
    int *tokens, *pos, *out_tok;
    Plan *plan[MAXT + 1];        // identity plans for the dense GEMVs
    int host_pos;
    cudaStream_t st;
    // validation
    float *rnorm;                // [GL_NL + 1][rows] residual norms of the current forward (NULL: off)
    const char *vocab_str[GL_VOCAB];
    int vocab_len[GL_VOCAB];
} GModel;

int glimmer_main(int argc, char **argv);
int glimmer_gguf(const char *path);   // 1 if the file is a muse-glimmer GGUF
