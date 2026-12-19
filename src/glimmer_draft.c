// glimmer_draft.c - the DFlash-2 drafter of Muse Glimmer 1.5 (Muse-Glimmer-1.5-30B-assistant; weights from the dflash
// GGUF, Q4_K as quantization-aware trained, the conv and selector projections BF16).
//
// One draft = one CUDA graph: the pending token and 15 mask tokens (id 201818) at positions p .. p + 15 through 5
// layers of the target's width (32 query / 8 K/V heads, SwiGLU 19968), each sub-block wrapped in a grouped dynamic conv
// over the block's rows; attention is non-causal over the block plus the drafter's own K/V of the context in a
// 2048-key window. The final rows 1..15 go through the target's lm_head (raw logits: the drafter has no softcap or
// scale), top 16 each, and the learned selector walks the 15 slots greedily (docs/GLIMMER.md, "DFlash-2").
// The context K/V of a position come from the target's residual after layers 1, 13, 25, 37, 49 (the GGUF's
// target_layers 2, 14, .., 50 are the inputs of the next layers): concatenated (33280), fc, RMSNorm * hidden_norm, then
// each layer's k (normed, roped) and v. They are computed for every verify-window row inside the window's graph, and
// for the last 2048 prompt positions by the prefill. A rejected row's K/V sit at positions a later block or window
// writes again before any draft reads them: drafts read context keys below their anchor only.
// Matmuls: the Q4_K ones on gl_gemv (glimmer_gemv.cu); the BF16 conv / selector projections requantized to Q8_0 at
// load, on jade's k_gemv. The drafter's precision only changes which drafts are proposed, never the output.
#include <math.h>
#include <stdarg.h>
#include <string.h>

#include "glimmer.h"
#include "jade.h"
#include "requant.h"

static const GTensor *gdt(GDrafter *d, const char *fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const GTensor *t = gguf_tensor(&d->g, name);
    if (!t) { fprintf(stderr, "dflash: missing tensor %s\n", name); exit(1); }
    return t;
}
static float *gd_vec(const GTensor *t, int64_t n) {
    int64_t ne = t->ne[0] * (t->ndim > 1 ? t->ne[1] : 1) * (t->ndim > 2 ? t->ne[2] : 1);
    if (t->type != GGML_F32 || ne != n) { fprintf(stderr, "dflash: %s: type %d, %lld values (want F32 x %lld)\n", t->name, t->type, (long long)ne, (long long)n); exit(1); }
    return upload(t->data, n * 4);
}
// Q4_K matrices of the same width stacked along rows
static QW gd_q4(int n, const GTensor **t) {
    int64_t cols = t[0]->ne[0], rows = 0;
    for (int k = 0; k < n; k++) {
        if (t[k]->type != GGML_Q4_K || t[k]->ne[0] != cols) { fprintf(stderr, "dflash: %s: type %d, not Q4_K x %lld\n", t[k]->name, t[k]->type, (long long)cols); exit(1); }
        rows += t[k]->ne[1];
    }
    size_t rb = ggml_row_bytes(GGML_Q4_K, cols);
    uint8_t *buf = malloc(rows * rb), *p = buf;
    for (int k = 0; k < n; k++) { memcpy(p, t[k]->data, t[k]->ne[1] * rb); p += t[k]->ne[1] * rb; }
    QW w = mat_from(NULL, t[0]->name, GGML_Q4_K, buf, rows, cols, (int)rows);
    free(buf);
    return w;
}
#define GD_Q4(...) gd_q4(sizeof((const GTensor *[]){__VA_ARGS__}) / sizeof(const GTensor *), (const GTensor *[]){__VA_ARGS__})
// a BF16 matrix as Q8_0 (jade's GEMVs take no BF16 int8 path)
static QW gd_q8(const GTensor *t) {
    if (t->type != GGML_BF16) { fprintf(stderr, "dflash: %s: type %d, not BF16\n", t->name, t->type); exit(1); }
    int64_t cols = t->ne[0], rows = t->ne[1];
    size_t rb = ggml_row_bytes(GGML_Q8_0, cols);
    uint8_t *q = malloc(rows * rb);
    const uint16_t *src = (const uint16_t *)t->data;
#pragma omp parallel
    {
        float *x = malloc(cols * 4);
#pragma omp for
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t c = 0; c < cols; c++) { uint32_t u = (uint32_t)src[r * cols + c] << 16; memcpy(&x[c], &u, 4); }
            quant_row(GGML_Q8_0, x, q + r * rb, cols);
        }
        free(x);
    }
    QW w = mat_from(NULL, t->name, GGML_Q8_0, q, rows, cols, (int)rows);
    free(q);
    return w;
}
// the conv kernel projections (BF16 in the file): Q4_K on gl_gemv by default (GLIMMER_DF_CONVQ=q8: Q8_0 on k_gemv)
static int conv_q4 = -1;
static QW gd_conv_w(const GTensor *t) {
    if (conv_q4 < 0) conv_q4 = !(getenv("GLIMMER_DF_CONVQ") && !strcmp(getenv("GLIMMER_DF_CONVQ"), "q8"));
    if (!conv_q4) return gd_q8(t);
    int64_t cols = t->ne[0], rows = t->ne[1];
    size_t rb = ggml_row_bytes(GGML_Q4_K, cols);
    uint8_t *q = malloc(rows * rb);
    const uint16_t *src = (const uint16_t *)t->data;
#pragma omp parallel
    {
        float *x = malloc(cols * 4);
#pragma omp for
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t c = 0; c < cols; c++) { uint32_t u = (uint32_t)src[r * cols + c] << 16; memcpy(&x[c], &u, 4); }
            quant_row(GGML_Q4_K, x, q + r * rb, cols);
        }
        free(x);
    }
    QW w = mat_from(NULL, t->name, GGML_Q4_K, q, rows, cols, (int)rows);
    free(q);
    return w;
}
static void gd_mm(GModel *m, QW W, QX xq, int T, float *y, int64_t ldy) {   // a conv / selector projection
    if (W.type == QT_Q4_K) { gl_gemv(W, xq, T, y, ldy, 0, m->st); return; }
    GemvOpt ep = {1};
    k_gemv(W, m->plan[T], 1, T, XM_NONE, NULL, 0, xq, y, ldy, 0, ep, m->st);
}
static QX gd_qx(int64_t rows, int64_t cols) {
    QX x = {dalloc(rows * cols), dalloc(rows * cols / 32 * 4), dalloc(rows * cols / 16 * 4)};
    return x;
}
static QX qx_off(QX x, int64_t r0, int cols) {
    QX r = {x.q + r0 * cols, x.d + r0 * (cols / 32), x.s + r0 * (cols / 16)};
    return r;
}

GDrafter *gd_load(GModel *m, const char *path) {
    GDrafter *d = calloc(1, sizeof(GDrafter));
    if (gguf_open(&d->g, path)) exit(1);
    const char *arch;
    uint64_t al = gguf_str(&d->g, "general.architecture", &arch);
    int64_t tl[8];
    int ok = al == 6 && !memcmp(arch, "dflash", 6) && gguf_int(&d->g, "dflash.block_count", 0) == GD_L &&
             gguf_int(&d->g, "dflash.embedding_length", 0) == GL_HID && gguf_int(&d->g, "dflash.feed_forward_length", 0) == GL_FF &&
             gguf_int(&d->g, "dflash.attention.head_count", 0) == GD_NQ && gguf_int(&d->g, "dflash.attention.head_count_kv", 0) == GD_NKV &&
             gguf_int(&d->g, "dflash.block_size", 0) == GD_BLOCK && gguf_int(&d->g, "dflash.selector_rank", 0) == GD_RANK &&
             gguf_int(&d->g, "dflash.selector_top_k", 0) == GD_TOPK && gguf_int(&d->g, "dflash.conv_kernel_size", 0) == 2 &&
             gguf_int(&d->g, "dflash.conv_group_size", 0) == 16 && gguf_int(&d->g, "dflash.attention.sliding_window", 0) == GL_WIN &&
             fabs(gguf_float(&d->g, "dflash.rope.freq_base", 0) - (m->nv ? 500000.0 : gguf_float(&m->g, "muse-glimmer.rope.freq_base_swa", 0))) < 1e-3 &&
             gguf_ints(&d->g, "dflash.target_layers", tl, 8) == GD_NTAP;
    for (int k = 0; ok && k < GD_NTAP; k++) ok = tl[k] == 2 + 12 * k;   // inputs of layers 2, 14, .., 50: outputs of 1, 13, .., 49
    if (!ok) { fprintf(stderr, "%s: not the Muse Glimmer 1.5 DFlash-2 drafter this build knows\n", path); exit(1); }
    d->fc = GD_Q4(gdt(d, "fc.weight"));
    d->hidden_norm = gd_vec(gdt(d, "enc.output_norm.weight"), GL_HID);
    d->norm = gd_vec(gdt(d, "output_norm.weight"), GL_HID);
    const GTensor *kv[2 * GD_L];
    for (int i = 0; i < GD_L; i++) {
        d->in_norm[i] = gd_vec(gdt(d, "blk.%d.attn_norm.weight", i), GL_HID);
        d->post_norm[i] = gd_vec(gdt(d, "blk.%d.ffn_norm.weight", i), GL_HID);
        d->q_norm[i] = gd_vec(gdt(d, "blk.%d.attn_q_norm.weight", i), GL_HD);
        d->k_norm[i] = gd_vec(gdt(d, "blk.%d.attn_k_norm.weight", i), GL_HD);
        d->abase[i] = gd_vec(gdt(d, "blk.%d.attn_conv_base", i), 4 * GL_HID);
        d->mbase[i] = gd_vec(gdt(d, "blk.%d.ffn_conv_base", i), 4 * GL_HID);
        kv[2 * i] = gdt(d, "blk.%d.attn_k.weight", i);
        kv[2 * i + 1] = gdt(d, "blk.%d.attn_v.weight", i);
        d->qkv[i] = GD_Q4(gdt(d, "blk.%d.attn_q.weight", i), kv[2 * i], kv[2 * i + 1]);
        d->o[i] = GD_Q4(gdt(d, "blk.%d.attn_output.weight", i));
        d->gu[i] = GD_Q4(gdt(d, "blk.%d.ffn_gate.weight", i), gdt(d, "blk.%d.ffn_up.weight", i));
        d->down[i] = GD_Q4(gdt(d, "blk.%d.ffn_down.weight", i));
        d->aconv[i] = gd_conv_w(gdt(d, "blk.%d.attn_conv_proj.weight", i));
        d->mconv[i] = gd_conv_w(gdt(d, "blk.%d.ffn_conv_proj.weight", i));
        d->Kc[i] = dalloc((size_t)GD_RING * GD_NKV * GL_HD * 2);
        d->Vc[i] = dalloc((size_t)GD_RING * GD_NKV * GL_HD * 2);
        fprintf(stderr, "\rdrafter layer %d/%d  vram %.1f GiB", i + 1, GD_L, vram_used / 1073741824.0);
    }
    d->kv = gd_q4(2 * GD_L, kv);
    d->hproj = gd_q8(gdt(d, "selector_hidden.weight"));
    const GTensor *a = gdt(d, "selector_predecessor.weight"), *b = gdt(d, "selector_successor.weight");
    if (a->type != GGML_BF16 || b->type != GGML_BF16 || a->ne[0] != GD_RANK || a->ne[1] != GL_VOCAB || b->ne[1] != GL_VOCAB) {
        fprintf(stderr, "dflash: selector codebooks\n");
        exit(1);
    }
    d->A = upload(a->data, a->nbytes);
    d->B = upload(b->data, b->nbytes);
    // context rows: at most the 2048 last prompt positions in one prefill chunk, or a verify window
    d->tap_rows = GL_WIN;
    d->taps = gd_qx(d->tap_rows, GD_TAPW);
    d->cq = gd_qx(d->tap_rows, GL_HID);
    d->craw = dalloc((size_t)d->tap_rows * GL_HID * 4);   // >= GD_NTAP x MAXT rows of fc partials
    d->kvb = dalloc((size_t)d->tap_rows * GD_L * GD_KV * 4);
    // the draft block
    d->xq = gd_qx(MAXT, GL_FF);
    const size_t B = GD_BLOCK;
    d->x0 = dalloc(B * GL_HID * 4); d->res = dalloc(B * GL_HID * 4); d->h = dalloc(B * GL_HID * 4); d->t1 = dalloc(B * GL_HID * 4);
    d->t2 = dalloc(3 * MAXT * GL_HID * 4); d->d = dalloc(B * GD_CONVW * 4); d->qkvb = dalloc(B * GD_QKV * 4);
    d->att = dalloc(B * GL_QD * 4); d->gub = dalloc(B * 2 * GL_FF * 4); d->out = dalloc(B * GL_HID * 4);
    d->qh = dalloc(B * GD_NQ * GL_HD * 2);
    d->part = dalloc((size_t)GD_NS * B * GD_NQ * (GL_HD + 2) * 4);
    d->logits = dalloc((size_t)(B - 1) * GL_VOCAB * 4 * (m->nv ? 2 : 1));   // NVFP4: lm_head's two K slices
    if (m->nv) { d->xh.h = dalloc(B * GL_HID * 2); d->xh.r = dalloc(B * 4); }
    const int nch = (GL_VOCAB + 2047) / 2048;   // k_df_topk's stage-1 chunks
    d->cv = dalloc((B - 1) * nch * GD_TOPK * 4); d->ci = dalloc((B - 1) * nch * GD_TOPK * 4);
    d->unary = dalloc((B - 1) * GD_TOPK * 4); d->cand = dalloc((B - 1) * GD_TOPK * 4); d->hid = dalloc((B - 1) * GD_RANK * 4);
    d->conf = dalloc(B * 4); d->path = dalloc(B * 4); d->ids = dalloc(B * 4); d->dpos = dalloc(4);
    d->ms = 1.0;
    CK(cudaDeviceSynchronize());
    fprintf(stderr, " done. VRAM %.1f GiB\n", vram_used / 1073741824.0);
    return d;
}

// The drafter's context K/V of n positions *pos .. *pos + n - 1 from rows 0 .. n - 1 of the taps (pf: a prefill run,
// on the prefill GEMMs; else a verify window of n <= MAXT rows, on gl_gemv).
void gd_ctx(GModel *m, int n, int pf, const int *pos) {
    GDrafter *d = m->gd;
    cudaStream_t st = m->st;
    int nf = 1;
    if (pf) k_pf_gemm(d->fc, n, NULL, NULL, 0, NULL, NULL, d->taps, d->craw, GL_HID, st);
    else nf = gl_gemv(d->fc, d->taps, n, d->craw, GL_HID, (int64_t)MAXT * GL_HID, st);
    gd_rms(d->craw, nf, (int64_t)MAXT * GL_HID, NULL, d->hidden_norm, NULL, d->cq, n, st);
    if (pf) k_pf_gemm(d->kv, n, NULL, NULL, 0, NULL, NULL, d->cq, d->kvb, GD_L * GD_KV, st);
    else gl_gemv(d->kv, d->cq, n, d->kvb, GD_L * GD_KV, 0, st);
    GdCache c;
    for (int i = 0; i < GD_L; i++) { c.K[i] = d->Kc[i]; c.V[i] = d->Vc[i]; c.kn[i] = d->k_norm[i]; }
    gd_qk(d->kvb, GD_L * GD_KV, GD_L, NULL, c, pos, NULL, n, st);
}

// GLIMMER_DPROF=1: drafts run uncaptured, each group timed with events (GPU time, summed per group, printed at exit)
static int dprof = -1;
static const char *dp_name[24];
static double dp_ms[24];
static long dp_n;
static cudaEvent_t dp_ev[2];
#define DP(name, stmt) do { if (!dprof) { stmt; break; } \
    if (!dp_ev[0]) { cudaEventCreate(&dp_ev[0]); cudaEventCreate(&dp_ev[1]); } \
    cudaEventRecord(dp_ev[0], st); stmt; cudaEventRecord(dp_ev[1], st); cudaEventSynchronize(dp_ev[1]); \
    float ms_; cudaEventElapsedTime(&ms_, dp_ev[0], dp_ev[1]); int k_ = 0; \
    while (k_ < 23 && dp_name[k_] && strcmp(dp_name[k_], name)) k_++; \
    dp_name[k_] = name; dp_ms[k_] += ms_; } while (0)
static void dp_report(void) {
    double tot = 0;
    for (int k = 0; k < 24 && dp_name[k]; k++) tot += dp_ms[k];
    fprintf(stderr, "draft groups (GPU time, %ld drafts): %.3f ms a draft\n", dp_n, tot / dp_n);
    for (int k = 0; k < 24 && dp_name[k]; k++) fprintf(stderr, "  %-12s %8.1f us\n", dp_name[k], 1000 * dp_ms[k] / dp_n);
}

// the draft block: ids = [anchor, mask x 15] at positions *dpos ..; result: 15 tokens in path, confidences in conf
static void gd_block(GModel *m) {
    GDrafter *d = m->gd;
    cudaStream_t st = m->st;
    const int B = GD_BLOCK;
    const int64_t ys = (int64_t)MAXT * GL_HID;
    GemvOpt ep = {1};
    if (m->nv) DP("embed", gn_embed(m->nembed, d->ids, NULL, d->x0, B, 0, st));
    else DP("embed", gd_embed(m->embed, d->ids, d->x0, B, st));
    DP("norm", gd_rms(d->x0, 1, 0, d->res, d->in_norm[0], d->h, d->xq, B, st));
    for (int i = 0; i < GD_L; i++) {
        GdCache c = {{d->Kc[i]}, {d->Vc[i]}, {d->k_norm[i]}};
        // attention sub-block: conv on its input and output, the output conv fused with the residual add and next norm
        DP("conv_proj", gd_mm(m, d->aconv[i], d->xq, B, d->d, GD_CONVW));
        DP("conv", gd_conv(d->h, d->d, d->abase[i], d->t1, d->xq, B, st));
        DP("qkv", gl_gemv(d->qkv[i], d->xq, B, d->qkvb, GD_QKV, 0, st));
        DP("qk", gd_qk(d->qkvb, GD_QKV, 0, d->q_norm[i], c, d->dpos, d->qh, B, st));
        DP("attention", gd_attention(d->qh, d->Kc[i], d->Vc[i], d->dpos, d->part, d->att, d->xq, st));
        DP("o_proj", gl_gemv(d->o[i], d->xq, B, d->t1, GL_HID, 0, st));
        DP("conv_rms", gd_conv_rms(d->t1, 1, 0, d->d, d->abase[i], d->res, d->post_norm[i], d->h, d->xq, B, st));
        // MLP sub-block, the same pattern; its output conv also feeds the next layer's input norm (or the final norm)
        DP("conv_proj", gd_mm(m, d->mconv[i], d->xq, B, d->d, GD_CONVW));
        DP("conv", gd_conv(d->h, d->d, d->mbase[i], d->t1, d->xq, B, st));
        DP("gate_up", gl_gemv(d->gu[i], d->xq, B, d->gub, 2 * GL_FF, 0, st));
        DP("swiglu", k_quant_x(d->gub, 2 * GL_FF, XM_SWIGLU, B, GL_FF, d->xq, st));
        int nd = 3;
        DP("down", nd = gl_gemv(d->down[i], d->xq, B, d->t2, GL_HID, ys, st));
        DP("conv_rms", gd_conv_rms(d->t2, nd, ys, d->d, d->mbase[i], d->res, i + 1 < GD_L ? d->in_norm[i + 1] : d->norm, i + 1 < GD_L ? d->h : d->out, d->xq, B, st));
    }
    // candidates: the target head on the 15 mask rows (int8 rows 1 .. 15 of xq), top 16 each; then the selector
    QX x15 = qx_off(d->xq, 1, GL_HID);
    DP("hproj", k_gemv(d->hproj, m->plan[B - 1], 1, B - 1, XM_NONE, NULL, 0, x15, d->hid, GD_RANK, 0, ep, st));
    if (m->nv) {   // the NVFP4 target's lm_head (W4A16): the 15 final-norm rows as fp16, two K slices added
        DP("lm_head", gn_rows_h(d->out + GL_HID, GL_HID, GL_HID, d->xh, B - 1, st);
           gn_gemvh(m->nlm_head, d->xh, B - 1, d->logits, GL_VOCAB, (int64_t)(B - 1) * GL_VOCAB, st);
           gn_add_parts(d->logits, (int64_t)(B - 1) * GL_VOCAB, d->logits + (size_t)(B - 1) * GL_VOCAB, st));
    } else DP("lm_head", gl_gemv(m->lm_head, x15, B - 1, d->logits, GL_VOCAB, 0, st));
    DP("topk", k_df_topk(d->logits, GL_VOCAB, NULL, d->cv, d->ci, d->unary, d->cand, B - 1, st));
    DP("select", gd_select(d->unary, d->cand, d->hid, d->A, d->B, d->ids, d->path, d->conf, st));
}

// draft after the pending token `anchor` at position p: 15 tokens and their confidences (host); returns 15
int gd_draft(GModel *m, int anchor, int p, int *tok, float *conf) {
    GDrafter *d = m->gd;
    int ids[GD_BLOCK];
    ids[0] = anchor;
    for (int i = 1; i < GD_BLOCK; i++) ids[i] = GD_MASK;
    CK(cudaMemcpyAsync(d->ids, ids, sizeof ids, cudaMemcpyHostToDevice, m->st));
    CK(cudaMemcpyAsync(d->dpos, &p, 4, cudaMemcpyHostToDevice, m->st));
    if (dprof < 0) {
        dprof = getenv("GLIMMER_DPROF") != NULL;
        if (dprof) atexit(dp_report);
    }
    if (dprof) {
        gd_block(m);
        dp_n++;
    } else if (!d->graph) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        gd_block(m);
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&d->graph, g, 0));
        cudaGraphDestroy(g);
    }
    if (!dprof) CK(cudaGraphLaunch(d->graph, m->st));
    CK(cudaMemcpyAsync(tok, d->path, (GD_BLOCK - 1) * 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaMemcpyAsync(conf, d->conf, (GD_BLOCK - 1) * 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    return GD_BLOCK - 1;
}
