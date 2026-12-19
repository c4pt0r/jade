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
#include <stdlib.h>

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
#define GL_PATCH 200092   // <|patch|>: one image row (glimmer_serve.c, image input)
#define GL_EPS 1e-5f
#define GL_POST_EPS 1e-8f
#define GL_LOGIT_MUL 0.19611613513818404f
#define GL_SOFTCAP 20.0f
// decode attention splits (glimmer_kernels.cu gl_attn_k): groups of GL_ATT_TPS_* 32-key tiles at absolute positions
#define GL_ATT_TPS_LOCAL 2    // 64 keys a split: a local layer's window (<= GL_WIN + 15 keys, 67 tiles) takes <= 35
#define GL_ATT_SPLIT_LOCAL 35
#define GL_ATT_TPS_GLOBAL 8   // 256 keys a split; a window graph launches enough for its context bucket
// ... up to 16K keys: past them the global layers' splits grow (gl_gsplit_*: 32 tiles to 128K, 128 beyond), so that a
// 128K context takes 176 splits instead of 513 and 1M 400 instead of 4097 (the merge's cost grows with the splits).
// The groups sit at absolute key positions like the fixed ones: a row's partition depends on its position only.
#ifdef __CUDACC__
#define GL_HDF __host__ __device__ static inline
#else
#define GL_HDF static inline
#endif
GL_HDF int gl_gsplit_start(int j) { return j < 64 ? 8 * j : j < 176 ? 512 + 32 * (j - 64) : 4096 + 128 * (j - 176); }
GL_HDF int gl_gsplit_of(int tile) { return tile < 512 ? tile / 8 : tile < 4096 ? 64 + (tile - 512) / 32 : 176 + (tile - 4096) / 128; }
// (measured, T = 1 / 8 / 16 ms: local 4 tiles a split 10.42 / 11.52 / 12.95, 2: 10.21 / 11.32 / 12.91, 1: 10.27 / 11.57 /
// 13.25 at 363 tokens; global 4 tiles is 0.15 ms faster there but 0.2 - 0.35 ms slower at 16K)
#define GL_CTX_BUCKET 4096    // window graphs are captured per (width, context rounded up to this)
#define GL_PF_CHUNK 8192  // default prefill chunk (GLIMMER_PF_CHUNK)

// DFlash-2 drafter (Muse-Glimmer-1.5-30B-assistant, the dflash GGUF): 5 layers of the target's width, a block of 16
// rows (the pending token and 15 mask tokens), non-causal attention over the block and a 2048-key sliding window of
// its own K/V of the context, which it computes from the target's residual after layers 1, 13, 25, 37, 49 ("taps").
#define GD_L 5
#define GD_NQ 32
#define GD_NKV 8
#define GD_BLOCK 16
#define GD_NTAP 5
#define GD_TAPW (GD_NTAP * GL_HID)   // 33280: the taps of a row, concatenated in layer order
#define GD_MASK 201818
#define GD_RING 4096      // drafter K/V by position mod GD_RING (a draft reads at most 2047 + 16 back)
#define GD_TOPK 16
#define GD_RANK 256
#define GD_GROUPS (GL_HID / 16)   // conv coefficient groups (16 channels each)
#define GD_CONVW (4 * GD_GROUPS)  // kernel_projection rows: [side][tap][group]
#define GD_QKV (GD_NQ * GL_HD + 2 * GD_NKV * GL_HD)   // 6144: [q 4096 | k 1024 | v 1024]
#define GD_KV (2 * GD_NKV * GL_HD)                     // 2048: [k | v] of one layer
#define GD_NS 16          // key splits of a draft's attention

// NVFP4 weights (the ModelOpt checkpoint, docs/GLIMMER.md section 13): row r of a matrix is [e2m1 codes, cols / 2
// bytes, low nibble first | e4m3 block scales, one per 16 values, cols / 16 bytes]; a value is code x scale x g.
// perm: the W4A16 matrices (attention projections, lm_head) hold their codes permuted inside each 32-byte (64-value)
// chunk into the fp16 mma fragment order (gn_perm, glimmer_nv4.cu); the W4A4 ones (the FFN) are as in the checkpoint.
typedef struct {
    int rows, cols;
    uint8_t *w;
    float g;
    int perm;
} NW;
#define NW_LD(c) ((int64_t)(c) / 2 + (int64_t)(c) / 16)
// NVFP4 activation rows (the FFN's inputs): codes [rows][cols / 2], e4m3 scales [rows][cols / 16]; a row's values are
// code x scale x r[row] (r: the inverse of the row's global scale)
typedef struct {
    uint8_t *q, *s;
    float *r;
} XF4;
// fp16 activation rows (the W4A16 matmuls' inputs): x = h x r[row], r a power of two that keeps |h| <= 1/4
typedef struct {
    uint16_t *h;
    float *r;
} XH;
#define GN_HMAX 0.25f
// what a row kernel writes for the next matmul: int8 (the Q4_K path), fp16 rows or NVFP4 rows (a dynamic per-row global
// scale 2688 / amax, the checkpoint's recipe)
enum { GO_QX, GO_XH, GO_XF4, GO_F16 };
typedef struct {
    int kind;
    QX q;
    XH h;
    XF4 f;
    uint16_t *x;                 // GO_F16: unscaled fp16 rows (the decode windows' W4A16 inputs)
} GlOut;

// a byte range for the small kernels between two GEMVs to prefetch into L2 (gl_prefetch, glimmer_kernels.cu)
typedef struct {
    const void *p;
    int64_t n;
} GlPf;

#ifdef __cplusplus
extern "C" {
#endif
// glimmer_kernels.cu
void gl_set_rope(double theta, int npos);   // (positions 0 .. npos - 1)
void gl_embed(const uint8_t *table, const int *tokens, const int *pos, float *h, int T, cudaStream_t st);
void gl_norm_quant(const float *h, const float *w, float eps, QX xq, float *xout, int T, cudaStream_t st);
void gl_add_norm_quant(float *h, const float *y, int ny, int64_t ys, const float *wpost, const float *wnext, QX xq, float *xout, int T,
                       GlPf pf, cudaStream_t st);
void gl_swiglu_quant(const float *gu, int T, QX xq, GlPf pf, cudaStream_t st);
void gl_norm_out(const float *h, const float *w, float eps, GlOut o, int T, cudaStream_t st);
void gl_add_norm_out(float *h, const float *y, int ny, int64_t ys, const float *wpost, const float *wnext, GlOut o, int T, GlPf pf,
                     cudaStream_t st);
void gl_swiglu_f4(const float *gu, int T, float gs, XF4 o, GlPf pf, cudaStream_t st);   // gs <= 0: dynamic per row
void gl_merge_h(const float *part, int nsplit, const float *qkvg, int64_t gys, XH o, int T, cudaStream_t st);
void gl_merge_f(const float *part, int nsplit, const int *pos, int local, int tps, const float *qkvg, int64_t gys, uint16_t *out, int T,
                cudaStream_t st);
// glimmer_gemv.cu
int gl_gemv(QW W, QX xq, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st);
// glimmer_nv4.cu: the NVFP4 matmuls
int gn_gemv4(NW W, XF4 x, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st);   // decode, W4A4 (FFN)
int gn_gemvh(NW W, XH x, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st);    // decode, W4A16
int gn_gemvf(NW W, const uint16_t *x, int64_t ldx, int T, float *y, int64_t ldy, int64_t ys, cudaStream_t st);   // ... unscaled fp16 rows
void gn_gemm4(NW W, XF4 x, int T, float *y, int64_t ldy, cudaStream_t st);              // prefill, W4A4 -> fp32
void gn_gemm4_swiglu(NW W, XF4 x, int T, float gs, XF4 out, cudaStream_t st);           // prefill gate/up -> NVFP4
void gn_gemmh(NW W, XH x, int T, float *y, int64_t ldy, cudaStream_t st);               // prefill, W4A16 -> fp32
void gn_perm(uint8_t *w, int64_t rows, int cols, cudaStream_t st);
void gn_embed(NW E, const int *tokens, const int *pos, float *h, int T, int norm, const int *img_map, const uint16_t *img_rows,
              cudaStream_t st);
void gn_rows_h(const float *x, int64_t ldx, int cols, XH out, int T, cudaStream_t st);
void gn_add_parts(float *y, int64_t n, const float *p2, cudaStream_t st);
void gl_rows_f16(const float *x, int64_t n, uint16_t *out, cudaStream_t st);
void gl_qk_prep(const float *qkvg, int64_t ys, const float *q_norm, const float *k_norm, const int *pos, int rope, void *Kc, void *Vc,
                int ring, int kv4, void *qh, int T, GlPf pf, cudaStream_t st);
void gl_attention(const void *qh, const void *Kc, const void *Vc, int ring, const int *pos, int local, int nsplit, int tps, float *part,
                  const float *qkvg, QX xq, float *out, int T, GlPf pf, cudaStream_t st);
void gl_attn_splits(const void *qh, const void *Kc, const void *Vc, int ring, int kv4, const int *pos, int local, int nsplit, int tps,
                    float *part, int T, GlPf pf, cudaStream_t st);   // gl_attention without the merge (kv4: NVFP4 K / V)
void gl_attention_ref(const void *qh, const void *Kc, const void *Vc, int ring, const int *pos, int local, float *part,
                      const float *qkvg, QX xq, float *out, int T, cudaStream_t st);
void gl_softcap(float *logits, int64_t n, cudaStream_t st);
// glimmer_pfattn.cu: the prefill chunk's attention (one split, for gl_merge_h)
void gl_pf_attention(const void *qh, const void *Kc, const void *Vc, int ring, int kv4, const int *pos, int local, float *part, int T,
                     unsigned *counter, cudaStream_t st);
void gl_nll(const float *logits, const int *target, int rows, float *nll, int *top1, cudaStream_t st);
void gl_rownorm(const float *h, int T, float *out, cudaStream_t st);
void gl_set_int(int *p, int v, cudaStream_t st);
void gl_add_int(int *p, int v, cudaStream_t st);
// drafter kernels (glimmer_kernels.cu)
typedef struct { uint16_t *K[GD_L], *V[GD_L]; const float *kn[GD_L]; } GdCache;
void gd_embed(const uint8_t *table, const int *ids, float *h, int T, cudaStream_t st);
void gd_tap(const float *h, int T, QX taps, int k, cudaStream_t st);
void gd_rms(const float *x, int nx, int64_t xs, float *res, const float *w, float *out, QX xq, int T, cudaStream_t st);
void gd_conv(const float *x, const float *d, const float *base, float *out, QX xq, int T, cudaStream_t st);
void gd_conv_rms(const float *x, int nx, int64_t xs, const float *d, const float *base, float *res, const float *w, float *out, QX xq,
                 int T, cudaStream_t st);
void gd_qk(const float *src, int64_t ld, int layers, const float *q_norm, GdCache c, const int *pos, void *qh, int T, cudaStream_t st);
void gd_attention(const void *qh, const void *Kc, const void *Vc, const int *pos, float *part, float *out, QX xq, cudaStream_t st);
void gd_select(const float *unary, const int *cand, const float *hid, const void *A, const void *B, const int *anchor, int *out_tok,
               float *out_conf, cudaStream_t st);
#ifdef __cplusplus
}
#endif

typedef struct {
    int local;                   // sliding-window layer (RoPE, ring cache) or global (NoPE, full cache)
    QW wqkvg, wo, wgu, wdown;    // wqkvg = [q; k; v; gate], wgu = [gate; up] (the Q4_K GGUF)
    NW nqkvg, no, ngu, ndown;    // the same from the NVFP4 checkpoint (GModel.nv)
    float gs_down;               // NVFP4: the down projection's static input global scale (1 / input_scale)
    float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm, *q_norm, *k_norm;
    uint16_t *K, *V;             // fp16 caches [ring][2 kv heads][128], position p at slot p % ring (kv4: NVFP4, glimmer_nv4.cuh)
    int ring;                    // slots: max_ctx (global) or GL_WIN + chunk (local, see glimmer.c)
    int kv4;                     // the caches are NVFP4 (global layers with GLIMMER_KV4)
} GLayer;

typedef struct {
    GGUF g;
    QW fc, kv, qkv[GD_L], o[GD_L], gu[GD_L], down[GD_L];   // Q4_K (gl_gemv); kv = every layer's [k; v], for the context
    QW aconv[GD_L], mconv[GD_L], hproj;                      // Q8_0 (k_gemv), from the file's BF16
    float *hidden_norm, *norm, *in_norm[GD_L], *post_norm[GD_L], *q_norm[GD_L], *k_norm[GD_L], *abase[GD_L], *mbase[GD_L];
    void *A, *B;                 // selector codebooks, bf16 [vocab][256]
    uint16_t *Kc[GD_L], *Vc[GD_L];   // fp16 [GD_RING][8][128]
    QX taps;                     // int8 target taps [rows][GD_TAPW] of the rows whose context K/V is to be computed
    int tap_rows;                // rows taps holds (2048: the prefill needs at most the last 2048 positions)
    QX xq, cq;                   // the draft block's int8 activations; the context rows' (c)
    float *craw, *kvb, *x0, *res, *h, *t1, *t2, *d, *qkvb, *att, *gub, *out, *logits, *cv, *unary, *hid, *conf, *part;
    void *qh;
    uint16_t *xf;                // NVFP4 target: the 15 candidate rows as fp16 for its lm_head
    int *ci, *cand, *ids, *dpos, *path;
    cudaGraphExec_t graph;
    double ms;                   // measured cost of one draft (the window policy adds it to every window)
} GDrafter;

typedef struct {
    GGUF g;
    GLayer L[GL_NL];
    const uint8_t *embed;        // token_embd, Q4_K rows on the device (NVFP4: nembed)
    QW lm_head;
    int nv;                      // the weights come from the NVFP4 checkpoint (nqkvg .., nembed, nlm_head)
    NW nembed, nlm_head;
    XF4 x4, h4;                  // NVFP4: the FFN input rows; the down projection's input rows
    XH xh;                       // NVFP4: the attention projections' / lm_head's input rows (prefill)
    uint16_t *xf;                // NVFP4: the same for decode windows, unscaled fp16 [MAXT][GL_HID]
    int last_pf;                 // the last forward was a prefill chunk (its final-norm rows are in xh, else in xf)
    float *out_norm;
    int max_ctx, chunk;
    // decode window buffers (T <= MAXT) and prefill chunk buffers share these, sized for max(chunk, MAXT) rows
    float *h, *qkvg, *y, *gu, *part, *logits, *attn;
    void *qh;                    // fp16 queries after norm / RoPE [rows][32][128]
    QX xq, hq;                   // int8 activations: the matmul input; the SwiGLU output (prefill)
    int *tokens, *pos, *out_tok;
    unsigned *pa_cnt;            // gl_pf_attention's work counter
    int *img_map;                // [max_ctx]: the image row a position's embedding comes from (-1: its token's), image input
    uint16_t *img_rows;          // the request's image rows, bf16 [rows][GL_HID] (glimmer_serve.c)
    int img_cap;                 // rows img_rows holds
    Plan *plan[MAXT + 1];        // identity plans for the dense GEMVs
    int host_pos;
    SampleP *samp;               // device: the running request's sampling (k_sample)
    int *pos_tmp;                // device: a position for k_sample outside the window graph (the prompt's last row)
    GDrafter *gd;                // the drafter (NULL: none)
    int tap_r0;                  // the forward's rows from tap_r0 on write their taps (gd), up to gd->tap_rows of them
    cudaGraphExec_t *wgraph;     // verify windows [context bucket][width]: forward, head + sampling, the drafter's context K/V
    int att_ns;                  // splits of the global layers' decode attention (from the context bucket)
    cudaStream_t st;
    // validation
    float *rnorm;                // [GL_NL + 1][rows] residual norms of the current forward (NULL: off)
    const char *vocab_str[GL_VOCAB];
    int vocab_len[GL_VOCAB];
} GModel;

#ifndef __CUDACC__
// speculative decoding state of a request (glimmer.c)
#include "jade.h"
typedef struct {
    int spec, lookup, fixed;     // drafting on; prompt lookup on; a fixed number of DFlash drafts (0: the policy)
    Policy pol;
    Ngram ng;
    long passes, rows, accepted, drafts, lk_passes, lk_acc, hist[MAXT + 1];
    double draft_ms, verify_ms;
} GSpec;
void gl_pol_init(Policy *p);
void gl_verify(GModel *m, const int *win, int T, int *out);
int gl_prefill_run(GModel *m, int p0, int p1);
int gl_pass(GModel *m, GSpec *sp, int tok, int kmax, int *acc, int *next);
void glimmer_serve(GModel *m);
#endif
int glimmer_main(int argc, char **argv);
// glimmer_draft.c
GDrafter *gd_load(GModel *m, const char *path);
void gd_ctx(GModel *m, int n, int pf, const int *pos);
int gd_draft(GModel *m, int anchor, int p, int *tok, float *conf);
int glimmer_gguf(const char *path);   // 1 if the file is a muse-glimmer GGUF
