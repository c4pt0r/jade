// glimmer.c - the Muse Glimmer 1.5 (30B dense) model path: GGUF load, the forward over a window of decode rows or a
// prefill chunk, logits, perplexity, and the developer CLI (`jade --model FILE.gguf --ids ...`). docs/GLIMMER.md has
// the design; glimmer.h the model.
//
// One forward serves both paths. A decode window (T <= MAXT rows, the CUDA-graph path) runs the matmuls on jade's
// int8-activation GEMVs (k_gemv: dp4a, tensor cores from 5 rows); a prefill chunk (up to GLIMMER_PF_CHUNK rows) runs
// them on jade's int8 tensor-core GEMMs (k_pf_gemm, with SwiGLU and the quantization of its output fused into the
// gate/up product). Everything else (norms, QK prep, attention) is the same kernels for both. There is no recurrent
// state: K/V rows are written at their positions, so a rejected verify row is simply overwritten later and a
// "commit" is only the position advancing.
#include <math.h>
#include <stdarg.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "glimmer.h"
#include "jade.h"

static int env_int(const char *k, int def) { return getenv(k) && *getenv(k) ? atoi(getenv(k)) : def; }

int glimmer_gguf(const char *path) {
    GGUF g;
    if (gguf_open(&g, path)) return 0;
    const char *s;
    uint64_t n = gguf_str(&g, "general.architecture", &s);
    int r = n == 12 && !memcmp(s, "muse-glimmer", 12);
    munmap(g.map, g.size);
    free(g.keys); free(g.vals); free(g.tensors);
    return r;
}

static const GTensor *gt(GModel *m, const char *fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const GTensor *t = gguf_tensor(&m->g, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    return t;
}
static float *vecf(const GTensor *t) {
    if (t->type != GGML_F32) { fprintf(stderr, "%s: type %d, not F32\n", t->name, t->type); exit(1); }
    return upload(t->data, t->ne[0] * 4);
}
// tensors of one type and width stacked along rows into one matrix (one GEMV computes all of them)
static QW stack(int n, const GTensor **t) {
    int64_t cols = t[0]->ne[0], rows = 0;
    size_t rb = ggml_row_bytes(t[0]->type, cols);
    for (int k = 0; k < n; k++) {
        if (t[k]->type != t[0]->type || t[k]->ne[0] != cols) { fprintf(stderr, "stack: %s mismatch\n", t[k]->name); exit(1); }
        rows += t[k]->ne[1];
    }
    uint8_t *buf = malloc(rows * rb), *d = buf;
    for (int k = 0; k < n; k++) { memcpy(d, t[k]->data, t[k]->ne[1] * rb); d += t[k]->ne[1] * rb; }
    QW w = mat_from(NULL, t[0]->name, t[0]->type, buf, rows, cols, (int)rows);
    free(buf);
    return w;
}
#define STACK(...) stack(sizeof((const GTensor *[]){__VA_ARGS__}) / sizeof(const GTensor *), (const GTensor *[]){__VA_ARGS__})

static void gl_load(GModel *m, const char *path) {
    if (gguf_open(&m->g, path)) exit(1);
    if (gguf_int(&m->g, "muse-glimmer.block_count", 0) != GL_NL || gguf_int(&m->g, "muse-glimmer.embedding_length", 0) != GL_HID ||
        gguf_int(&m->g, "muse-glimmer.attention.head_count", 0) != GL_NH || gguf_int(&m->g, "muse-glimmer.attention.head_count_kv", 0) != GL_NKV ||
        gguf_int(&m->g, "muse-glimmer.feed_forward_length", 0) != GL_FF || gguf_int(&m->g, "muse-glimmer.attention.sliding_window", 0) != GL_WIN ||
        gguf_int(&m->g, "muse-glimmer.vocab_size", 0) != GL_VOCAB) {
        fprintf(stderr, "%s: not the Muse Glimmer 1.5 30B shape this build knows\n", path);
        exit(1);
    }
    int64_t swa[GL_NL];
    if (gguf_ints(&m->g, "muse-glimmer.attention.sliding_window_pattern", swa, GL_NL) != GL_NL) { fprintf(stderr, "no sliding_window_pattern\n"); exit(1); }
    gl_set_rope(gguf_float(&m->g, "muse-glimmer.rope.freq_base_swa", 500000.0));
    // checks of the constants the kernels hard-code against the file
    double sc = gguf_float(&m->g, "muse-glimmer.final_logit_softcapping", 0), ls = gguf_float(&m->g, "muse-glimmer.logit_scale", 0);
    if (fabs(sc - GL_SOFTCAP) > 1e-6 || fabs(ls - GL_LOGIT_MUL) > 1e-6) { fprintf(stderr, "softcap %g / logit scale %g differ\n", sc, ls); exit(1); }
    for (int l = 0; l < GL_NL; l++) {
        GLayer *L = &m->L[l];
        L->local = (int)swa[l];
        L->wqkvg = STACK(gt(m, "blk.%d.attn_q.weight", l), gt(m, "blk.%d.attn_k.weight", l), gt(m, "blk.%d.attn_v.weight", l),
                         gt(m, "blk.%d.attn_gate.weight", l));
        L->wo = STACK(gt(m, "blk.%d.attn_output.weight", l));
        L->wgu = STACK(gt(m, "blk.%d.ffn_gate.weight", l), gt(m, "blk.%d.ffn_up.weight", l));
        L->wdown = STACK(gt(m, "blk.%d.ffn_down.weight", l));
        L->attn_norm = vecf(gt(m, "blk.%d.attn_norm.weight", l));
        L->post_attn_norm = vecf(gt(m, "blk.%d.post_attention_norm.weight", l));
        L->ffn_norm = vecf(gt(m, "blk.%d.ffn_norm.weight", l));
        L->post_ffn_norm = vecf(gt(m, "blk.%d.post_ffw_norm.weight", l));
        L->q_norm = vecf(gt(m, "blk.%d.attn_q_norm.weight", l));
        L->k_norm = vecf(gt(m, "blk.%d.attn_k_norm.weight", l));
        // K/V: a global layer keeps every position; a local one a ring big enough that writing a whole chunk's rows
        // overwrites no key its oldest row still reads (GL_WIN - 1 + chunk slots needed; GL_WIN + chunk)
        L->ring = L->local ? GL_WIN + m->chunk : m->max_ctx;
        L->K = dalloc((size_t)L->ring * GL_KVD * 2);
        L->V = dalloc((size_t)L->ring * GL_KVD * 2);
        fprintf(stderr, "\rloading layer %d/%d  vram %.1f GiB", l + 1, GL_NL, vram_used / 1073741824.0);
    }
    const GTensor *e = gt(m, "token_embd.weight");
    if (e->type != GGML_Q4_K) { fprintf(stderr, "token_embd: type %d, not Q4_K\n", e->type); exit(1); }
    m->embed = upload(e->data, e->nbytes);
    m->lm_head = STACK(gt(m, "output.weight"));
    m->out_norm = vecf(gt(m, "output_norm.weight"));

    const int R = m->chunk > MAXT ? m->chunk : MAXT;
    m->h = dalloc((size_t)R * GL_HID * 4);
    m->y = dalloc((size_t)R * GL_HID * 4);
    m->qkvg = dalloc((size_t)R * GL_QKVG * 4);
    m->qh = dalloc((size_t)R * GL_QD * 2);
    size_t pd = (size_t)GL_ATT_SPLIT * MAXT, pp = (size_t)m->chunk;
    m->part = dalloc((pd > pp ? pd : pp) * GL_NH * (GL_HD + 2) * 4);
    m->gu = dalloc((size_t)MAXT * 2 * GL_FF * 4);
    m->logits = dalloc((size_t)MAXT * GL_VOCAB * 4);
    size_t xn = (size_t)R * GL_HID > (size_t)MAXT * GL_FF ? (size_t)R * GL_HID : (size_t)MAXT * GL_FF;
    m->xq.q = dalloc(xn); m->xq.d = dalloc(xn / 32 * 4); m->xq.s = dalloc(xn / 16 * 4);
    xn = (size_t)m->chunk * GL_FF;
    m->hq.q = dalloc(xn); m->hq.d = dalloc(xn / 32 * 4); m->hq.s = dalloc(xn / 16 * 4);
    m->tokens = dalloc((size_t)m->max_ctx * 4);
    m->pos = dalloc(4);
    m->out_tok = dalloc(MAXT * 4);
    for (int T = 1; T <= MAXT; T++) {   // identity plans for the dense GEMVs
        Plan *p = calloc(1, sizeof(Plan));
        p->n_groups = 1; p->np[0] = T;
        for (int i = 0; i < T; i++) p->in_row[0][i] = p->out_row[0][i] = (short)i;
        m->plan[T] = upload(p, sizeof(Plan));
        free(p);
    }
    CK(cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking));
    k_pf_gemm_init();
    const char *s;
    uint64_t len = gguf_str_at(&m->g, "tokenizer.ggml.tokens", 0, &s);
    for (int i = 0; i < GL_VOCAB && len; i++) {   // walk the string array once
        m->vocab_str[i] = s;
        m->vocab_len[i] = (int)len;
        s += len;
        len = *(const uint64_t *)s;
        s += 8;
    }
    CK(cudaDeviceSynchronize());   // (dalloc's zero fills run on the legacy stream, which m->st does not wait for)
    fprintf(stderr, " done. VRAM %.1f GiB\n", vram_used / 1073741824.0);
}

// ---------------------------------------------------------------------------------------------------------------
// The forward
// ---------------------------------------------------------------------------------------------------------------
static int att_ref = -1;
// y = W . xq for T rows: the prefill GEMM (pf) or the decode GEMV (static plan: weights prefetched before the PDL wait)
// GLIMMER_GQ=0: decode windows on jade's generic k_gemv instead of gl_gemv (A/B)
static int use_gq = -1;
// returns the number of partial outputs (K slices of gl_gemv, ys = MAXT * ldy floats apart; 1 otherwise)
static int gl_mm(GModel *m, QW W, int T, QX xq, float *y, int64_t ldy, int pf) {
    if (pf) {
        if (!k_pf_gemm(W, T, NULL, NULL, 0, NULL, NULL, xq, y, ldy, m->st)) { fprintf(stderr, "prefill gemm: type %d\n", W.type); exit(1); }
        return 1;
    }
    if (use_gq < 0) use_gq = env_int("GLIMMER_GQ", 1);
    if (use_gq && W.type == QT_Q4_K) return gl_gemv(W, xq, T, y, ldy, (int64_t)MAXT * ldy, m->st);
    GemvOpt ep = {1};
    k_gemv(W, m->plan[T], 1, T, XM_NONE, NULL, 0, xq, y, ldy, 0, ep, m->st);
    return 1;
}
// QX of rows r0.. of x (cols wide)
static QX qx_rows(QX x, int64_t r0, int cols) {
    QX r = {x.q + r0 * cols, x.d + r0 * (cols / 32), x.s + r0 * (cols / 16)};
    return r;
}
// GLIMMER_PROF=1: the decode loop runs uncaptured and every kernel group is timed with events (GPU time, summed by
// group; the PDL overlap between kernels is lost, so the total is above the graph's step time)
static int gprof;
static const char *gp_name[16];
static double gp_ms[16];
static cudaEvent_t gp_ev[2];
#define GP(name, stmt) do { if (!gprof) { stmt; break; } \
    if (!gp_ev[0]) { cudaEventCreate(&gp_ev[0]); cudaEventCreate(&gp_ev[1]); } \
    cudaEventRecord(gp_ev[0], m->st); stmt; cudaEventRecord(gp_ev[1], m->st); cudaEventSynchronize(gp_ev[1]); \
    float ms_; cudaEventElapsedTime(&ms_, gp_ev[0], gp_ev[1]); int k_ = 0; \
    while (k_ < 15 && gp_name[k_] && strcmp(gp_name[k_], name)) k_++; \
    gp_name[k_] = name; gp_ms[k_] += ms_; } while (0)
static float *hdump;   // GLIMMER_RESID_OUT: the residual after the embedding and every layer, [GL_NL + 1][rows][GL_HID]
static int hdump_rows, hdump_r0;
static void after_layer(GModel *m, int l, int T) {   // l = 0: the embedding; l: the output of layer l - 1
    if (m->rnorm) gl_rownorm(m->h, T, m->rnorm + (size_t)l * (m->chunk > MAXT ? m->chunk : MAXT), m->st);
    if (hdump) {
        CK(cudaStreamSynchronize(m->st));
        CK(cudaMemcpy(hdump + ((size_t)l * hdump_rows + hdump_r0) * GL_HID, m->h, (size_t)T * GL_HID * 4, cudaMemcpyDeviceToHost));
    }
}
// One forward of T rows at device position *m->pos (tokens read from m->tokens[pos ..]). pf: a prefill chunk (GEMMs,
// attention in one split); otherwise a decode window (GEMVs, split attention). Leaves the final-norm rows in xq.
static void gl_forward(GModel *m, int T, int pf) {
    cudaStream_t st = m->st;
    if (att_ref < 0) att_ref = env_int("GLIMMER_ATT_REF", 0);
    GP("embed+norm", gl_embed(m->embed, m->tokens, m->pos, m->h, T, st));
    after_layer(m, 0, T);
    GP("embed+norm", gl_norm_quant(m->h, m->L[0].attn_norm, GL_EPS, m->xq, NULL, T, st));
    for (int l = 0; l < GL_NL; l++) {
        GLayer *L = &m->L[l];
        int ny = 1;
        GP("qkvg", gl_mm(m, L->wqkvg, T, m->xq, m->qkvg, GL_QKVG, pf));
        GP("qk_prep", gl_qk_prep(m->qkvg, L->q_norm, L->k_norm, m->pos, L->local, L->K, L->V, L->ring, m->qh, T, st));
        // decode: split the keys (a local layer has at most GL_WIN + T - 1 of them); prefill: the chunk's rows fill the GPU
        int ns = pf ? 1 : L->local ? GL_ATT_SPLIT_LOCAL : GL_ATT_SPLIT;
        if (att_ref) GP("attention", gl_attention_ref(m->qh, L->K, L->V, L->ring, m->pos, L->local, m->part, m->qkvg, m->xq, NULL, T, st));
        else GP(L->local ? "attn_local" : "attn_global", gl_attention(m->qh, L->K, L->V, L->ring, m->pos, L->local, ns, m->part, m->qkvg, m->xq, NULL, T, st));
        GP("o_proj", gl_mm(m, L->wo, T, m->xq, m->y, GL_HID, pf));
        GP("norms", gl_add_norm_quant(m->h, m->y, 1, 0, L->post_attn_norm, L->ffn_norm, m->xq, NULL, T, st));
        if (pf) {   // gate/up with silu(gate) * up quantized in the epilogue, then down
            if (!k_pf_gemm_swiglu(L->wgu, T, NULL, NULL, 0, NULL, m->xq, m->hq, 0, st)) { fprintf(stderr, "prefill swiglu gemm\n"); exit(1); }
            gl_mm(m, L->wdown, T, m->hq, m->y, GL_HID, 1);
        } else {
            GP("gate_up", gl_mm(m, L->wgu, T, m->xq, m->gu, 2 * GL_FF, 0));
            GP("swiglu_q", k_quant_x(m->gu, 2 * GL_FF, XM_SWIGLU, T, GL_FF, m->xq, st));
            GP("down", ny = gl_mm(m, L->wdown, T, m->xq, m->y, GL_HID, 0));
        }
        GP("norms", gl_add_norm_quant(m->h, m->y, ny, (int64_t)MAXT * GL_HID, L->post_ffn_norm, l + 1 < GL_NL ? m->L[l + 1].attn_norm : m->out_norm,
                                      m->xq, NULL, T, st));
        after_layer(m, l + 1, T);
    }
}
// logits (softcapped) of rows r0 .. r0 + n - 1 of the final-norm rows in xq into m->logits rows 0.., greedy ids into out_tok
static void gl_head(GModel *m, int r0, int n) {
    QX x = qx_rows(m->xq, r0, GL_HID);
    GP("lm_head", gl_mm(m, m->lm_head, n, x, m->logits, GL_VOCAB, 0));
    GP("softcap+argmax", gl_softcap(m->logits, (int64_t)n * GL_VOCAB, m->st); k_argmax(m->logits, GL_VOCAB, m->out_tok, n, m->st));
}

// the residual norms of a forward (GLIMMER_RNORM_OUT): device [GL_NL + 1][R], gathered into host [GL_NL + 1][np]
static float *rn_host;
static int rn_np;
static void rn_collect(GModel *m, int p0, int T) {
    if (!m->rnorm) return;
    const int R = m->chunk > MAXT ? m->chunk : MAXT;
    CK(cudaStreamSynchronize(m->st));
    for (int l = 0; l <= GL_NL; l++)
        CK(cudaMemcpy(rn_host + (size_t)l * rn_np + p0, m->rnorm + (size_t)l * R, T * 4, cudaMemcpyDeviceToHost));
}

// Prompt toks[0 .. n) from position 0: chunks through the prefill GEMMs (GLIMMER_PREFILL=0: windows of MAXT rows
// through the decode path, for cross-checks). Leaves the last row's logits in m->logits row 0 and returns its greedy
// token. dump_last > 0: the logits of the last dump_last rows go to dump ([dump_last][GL_VOCAB]).
static int gl_prefill(GModel *m, const int *toks, int n, int dump_last, float *dump) {
    CK(cudaMemcpyAsync(m->tokens, toks, (size_t)n * 4, cudaMemcpyHostToDevice, m->st));
    const int pf = env_int("GLIMMER_PREFILL", 1), C = pf ? m->chunk : MAXT;
    int p0 = 0, T = 0;
    while (p0 < n) {
        T = n - p0 < C ? n - p0 : C;
        gl_set_int(m->pos, p0, m->st);
        hdump_r0 = p0;
        gl_forward(m, T, pf && T > MAXT ? 1 : 0);
        rn_collect(m, p0, T);
        if (dump_last && p0 + T > n - dump_last) {   // rows of this chunk among the last dump_last
            for (int r = (n - dump_last > p0 ? n - dump_last - p0 : 0); r < T; r += MAXT) {
                int k = T - r < MAXT ? T - r : MAXT;
                gl_head(m, r, k);
                CK(cudaStreamSynchronize(m->st));   // (cudaMemcpy does not order after the non-blocking stream)
                CK(cudaMemcpy(dump + (size_t)(p0 + r - (n - dump_last)) * GL_VOCAB, m->logits, (size_t)k * GL_VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        p0 += T;
    }
    gl_head(m, T - 1, 1);
    m->host_pos = n;
    gl_set_int(m->pos, n, m->st);
    int tok;
    CK(cudaMemcpyAsync(&tok, m->out_tok, 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    return tok;
}

// ---------------------------------------------------------------------------------------------------------------
// Perplexity as llama-perplexity computes it, so the two engines can be compared on the same token ids: the ids are
// cut into chunks of GLIMMER_PPL_CTX (default 512) tokens, each evaluated from an empty cache with its first token
// replaced by BOS, and the second half of each chunk is scored (positions n_ctx / 2 .. n_ctx - 2 predict the next
// token). Prints PPL, the mean NLL and how often the greedy token is the actual next one.
// ---------------------------------------------------------------------------------------------------------------
#define PPL_SUB 512
static int gl_ppl(GModel *m, const int *ids, int np) {
    const int nctx = env_int("GLIMMER_PPL_CTX", 512), nchunk = np / nctx, first = nctx / 2;
    if (nchunk < 1 || nctx > m->max_ctx) { fprintf(stderr, "ppl: %d tokens, context %d\n", np, nctx); return 1; }
    float *lg = dalloc((size_t)PPL_SUB * GL_VOCAB * 4), *nll = dalloc((size_t)nctx * 4);
    int *tgt = dalloc((size_t)nctx * 4), *top = dalloc((size_t)nctx * 4);
    int *chunk = malloc((size_t)nctx * 4), *top_h = malloc((size_t)nctx * 4);
    float *nll_h = malloc((size_t)nctx * 4);
    CK(cudaDeviceSynchronize());   // dalloc's zero fill runs on the legacy stream, which m->st does not wait for
    double sum = 0;
    int count = 0, agree = 0;
    double t0 = now();
    for (int c = 0; c < nchunk; c++) {
        memcpy(chunk, ids + (size_t)c * nctx, (size_t)nctx * 4);
        chunk[0] = GL_BOS;
        CK(cudaMemcpyAsync(m->tokens, chunk, (size_t)nctx * 4, cudaMemcpyHostToDevice, m->st));
        CK(cudaMemcpyAsync(tgt, chunk + 1, (size_t)(nctx - 1) * 4, cudaMemcpyHostToDevice, m->st));   // row i's target: token i + 1
        for (int p0 = 0; p0 < nctx; p0 += m->chunk) {
            const int T = nctx - p0 < m->chunk ? nctx - p0 : m->chunk;
            gl_set_int(m->pos, p0, m->st);
            gl_forward(m, T, T > MAXT);
            // scored rows of this chunk: [max(first, p0), min(p0 + T, nctx - 1))
            for (int r = first > p0 ? first : p0; r < p0 + T && r < nctx - 1; r += PPL_SUB) {
                int k = p0 + T - r < PPL_SUB ? p0 + T - r : PPL_SUB;
                if (r + k > nctx - 1) k = nctx - 1 - r;
                QX x = qx_rows(m->xq, r - p0, GL_HID);
                if (k > MAXT) k_pf_gemm(m->lm_head, k, NULL, NULL, 0, NULL, NULL, x, lg, GL_VOCAB, m->st);
                else
                    for (int i = 0; i < k; i += MAXT) {
                        const int n = k - i < MAXT ? k - i : MAXT;
                        GemvOpt ep = {1};
                        k_gemv(m->lm_head, m->plan[n], 1, n, XM_NONE, NULL, 0, qx_rows(x, i, GL_HID), lg + (size_t)i * GL_VOCAB, GL_VOCAB, 0, ep, m->st);
                    }
                gl_nll(lg, tgt + r, k, nll + r, top + r, m->st);
            }
        }
        CK(cudaMemcpyAsync(nll_h, nll, (size_t)nctx * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaMemcpyAsync(top_h, top, (size_t)nctx * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        for (int r = first; r < nctx - 1; r++) {
            sum += nll_h[r];
            count++;
            agree += top_h[r] == chunk[r + 1];
        }
        fprintf(stderr, "[%d]%.4f ", c + 1, exp(sum / count));
    }
    fprintf(stderr, "\n");
    printf("ppl %.4f  nll %.5f  tokens %d  top1 %.4f  chunks %d x %d  (%.2f s)\n", exp(sum / count), sum / count, count,
           (double)agree / count, nchunk, nctx, now() - t0);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// GLIMMER_TBENCH=N: the verify-window cost curve. After the prompt's prefill, a window of T rows (T = 1..16, or the
// list in GLIMMER_TBENCH_T) is captured as the serve loop runs it (forward + head + argmax of every row) and launched N
// times at the same position; prints the median ms per launch. The window's rows re-read the prompt's last tokens, so
// the attention sees the prompt's context length.
// ---------------------------------------------------------------------------------------------------------------
static int gl_tbench(GModel *m, int iters) {
    int Ts[MAXT], nT = 0;
    const char *tl = getenv("GLIMMER_TBENCH_T");
    if (tl) for (const char *p = tl; *p && nT < MAXT;) { Ts[nT++] = atoi(p); while (*p && *p != ',') p++; if (*p) p++; }
    else for (int T = 1; T <= MAXT; T++) Ts[nT++] = T;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float *ms = malloc(iters * sizeof(float));
    const int p0 = m->host_pos - MAXT > 0 ? m->host_pos - MAXT : 0;
    printf("T  ms/window (median of %d), context %d\n", iters, m->host_pos);
    for (int k = 0; k < nT; k++) {
        const int T = Ts[k];
        if (T < 1 || T > MAXT) continue;
        gl_set_int(m->pos, p0, m->st);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        gl_forward(m, T, 0);
        gl_head(m, 0, T);
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        cudaGraphDestroy(g);
        for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ge, m->st));
        for (int i = 0; i < iters; i++) {
            cudaEventRecord(e0, m->st);
            CK(cudaGraphLaunch(ge, m->st));
            cudaEventRecord(e1, m->st);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms[i], e0, e1);
        }
        for (int i = 1; i < iters; i++)   // insertion sort for the median
            for (int j = i; j > 0 && ms[j] < ms[j - 1]; j--) { float t = ms[j]; ms[j] = ms[j - 1]; ms[j - 1] = t; }
        printf("%2d %7.3f\n", T, ms[iters / 2]);
        fflush(stdout);
        cudaGraphExecDestroy(ge);
        if (env_int("GLIMMER_TPROF", 0)) {   // per-group GPU time of this width (events, uncaptured)
            memset(gp_name, 0, sizeof gp_name);
            memset(gp_ms, 0, sizeof gp_ms);
            gprof = 1;
            for (int i = 0; i < 5; i++) { gl_set_int(m->pos, p0, m->st); gl_forward(m, T, 0); gl_head(m, 0, T); }
            gprof = 0;
            double tot = 0;
            for (int j = 0; j < 16 && gp_name[j]; j++) tot += gp_ms[j] / 5;
            for (int j = 0; j < 16 && gp_name[j]; j++) printf("     %-15s %8.1f us\n", gp_name[j], 1000 * gp_ms[j] / 5);
            printf("     total %.3f ms\n", tot);
        }
    }
    free(ms);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------------
static int byte_of_cp[512];
static void gl_print_token(GModel *m, int id) {   // GPT-2 byte-level BPE: code points back to bytes
    const unsigned char *s = (const unsigned char *)m->vocab_str[id];
    int n = m->vocab_len[id];
    if (n > 2 && s[0] == '<' && s[n - 1] == '>' && s[1] == '|') { fwrite(s, 1, n, stdout); return; }   // special token
    for (int i = 0; i < n;) {
        int cp, k;
        if (s[i] < 0x80) { cp = s[i]; k = 1; }
        else if ((s[i] & 0xE0) == 0xC0) { cp = ((s[i] & 0x1F) << 6) | (s[i + 1] & 0x3F); k = 2; }
        else if ((s[i] & 0xF0) == 0xE0) { cp = ((s[i] & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); k = 3; }
        else { cp = 0x110000; k = 4; }
        putchar(cp < 512 ? byte_of_cp[cp] : '?');
        i += k;
    }
}

static const char *gl_usage =
    "usage: jade --model FILE.gguf --ids 1,2,3 | --ids @file [options]   (Muse Glimmer 1.5, developer modes)\n"
    "  -n N              tokens to generate greedily (default 128)\n"
    "  --dump            write the last prompt row's logits (fp32 [202048]) to $GLIMMER_LOGITS_OUT (default /tmp/glimmer-logits.bin)\n"
    "  --ppl             perplexity as llama-perplexity computes it (GLIMMER_PPL_CTX tokens a chunk, default 512)\n"
    "settings: docs/ENV.md, \"Muse Glimmer\"\n";

int glimmer_main(int argc, char **argv) {
    const char *path = NULL, *ids_arg = NULL;
    int n_gen = 128, dump = 0, do_ppl = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) path = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_arg = argv[++i];
        else if (!strcmp(argv[i], "--dump")) dump = 1;
        else if (!strcmp(argv[i], "--ppl")) do_ppl = 1;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { fputs(gl_usage, stdout); return 0; }
    }
    if (!path || !ids_arg) { fputs(gl_usage, stderr); return 1; }
    static GModel model;
    GModel *m = &model;
    m->max_ctx = env_int("GLIMMER_MAX_CTX", 131072);
    m->chunk = env_int("GLIMMER_PF_CHUNK", GL_PF_CHUNK);
    if (m->chunk < 2 * MAXT) m->chunk = 2 * MAXT;
    if (m->chunk > PF_MAXT) m->chunk = PF_MAXT;
    m->chunk = (m->chunk + 15) / 16 * 16;
    int *prompt = malloc((size_t)m->max_ctx * 4), np = 0;
    if (ids_arg[0] == '@') {
        FILE *f = fopen(ids_arg + 1, "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", ids_arg + 1); return 1; }
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        char *buf = malloc(len + 1);
        fseek(f, 0, SEEK_SET);
        buf[fread(buf, 1, len, f)] = 0;
        fclose(f);
        ids_arg = buf;
    }
    for (const char *p = ids_arg; *p && np < m->max_ctx;) {
        prompt[np++] = atoi(p);
        while (*p && *p != ',') p++;
        if (*p) p++;
    }
    {
        int n = 0;
        for (int b = 0; b < 256; b++) {
            int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            byte_of_cp[printable ? b : 256 + n++] = b;
        }
    }
    double t0 = now();
    gl_load(m, path);
    fprintf(stderr, "loaded in %.1f s; context %d, prefill chunk %d\n", now() - t0, m->max_ctx, m->chunk);
    if (do_ppl) return gl_ppl(m, prompt, np);

    const char *rn_path = getenv("GLIMMER_RNORM_OUT"), *resid_path = getenv("GLIMMER_RESID_OUT");
    if (rn_path) {
        const int R = m->chunk > MAXT ? m->chunk : MAXT;
        m->rnorm = dalloc((size_t)(GL_NL + 1) * R * 4);
        rn_np = np;
        rn_host = calloc((size_t)(GL_NL + 1) * np, 4);
    }
    if (resid_path) {
        hdump_rows = np;
        hdump = malloc((size_t)(GL_NL + 1) * np * GL_HID * 4);
    }
    const int dump_last = env_int("GLIMMER_DUMP_LAST", 0) < np ? env_int("GLIMMER_DUMP_LAST", 0) : np;
    float *dl = dump_last ? malloc((size_t)dump_last * GL_VOCAB * 4) : NULL;
    if (np + n_gen > m->max_ctx) n_gen = m->max_ctx - np;

    t0 = now();
    int tok = gl_prefill(m, prompt, np, dump_last, dl);
    double t1 = now();
    fprintf(stderr, "prefill %d tokens: %.3f s = %.0f tok/s\n", np, t1 - t0, np / (t1 - t0));
    if (dump) {
        float *lg = malloc(GL_VOCAB * 4);
        CK(cudaStreamSynchronize(m->st));
        CK(cudaMemcpy(lg, m->logits, GL_VOCAB * 4, cudaMemcpyDeviceToHost));
        const char *out = getenv("GLIMMER_LOGITS_OUT") ? getenv("GLIMMER_LOGITS_OUT") : "/tmp/glimmer-logits.bin";
        FILE *f = fopen(out, "wb");
        if (f) { fwrite(lg, 4, GL_VOCAB, f); fclose(f); }
        free(lg);
    }
    if (dl) {
        FILE *f = fopen(getenv("GLIMMER_DUMP_LAST_OUT") ? getenv("GLIMMER_DUMP_LAST_OUT") : "/tmp/glimmer-last.bin", "wb");
        if (f) { fwrite(dl, 4, (size_t)dump_last * GL_VOCAB, f); fclose(f); }
    }
    if (rn_path) {
        FILE *f = fopen(rn_path, "wb");
        if (f) { fwrite(rn_host, 4, (size_t)(GL_NL + 1) * np, f); fclose(f); }
    }
    if (resid_path) {
        FILE *f = fopen(resid_path, "wb");
        if (f) { fwrite(hdump, 4, (size_t)(GL_NL + 1) * np * GL_HID, f); fclose(f); }
        free(hdump);
        hdump = NULL;
    }
    m->rnorm = NULL;
    if (env_int("GLIMMER_TBENCH", 0)) return gl_tbench(m, env_int("GLIMMER_TBENCH", 0));

    // greedy decode: one CUDA graph for the T = 1 window (embed .. argmax, then the position advances on the device)
    FILE *ids_out = getenv("GLIMMER_IDS_OUT") ? fopen(getenv("GLIMMER_IDS_OUT"), "w") : NULL;
    if (ids_out) for (int i = 0; i < np; i++) fprintf(ids_out, i ? ",%d" : "%d", prompt[i]);
    cudaGraphExec_t graph = NULL;
    if (!env_int("GLIMMER_PROF", 0)) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        gl_forward(m, 1, 0);
        gl_head(m, 0, 1);
        gl_add_int(m->pos, 1, m->st);
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&graph, g, 0));
        cudaGraphDestroy(g);
    }
    int ndec = 0;
    double t2 = now();
    for (; ndec < n_gen; ndec++) {
        if (tok == GL_EOS || tok == GL_EOT) break;
        gl_print_token(m, tok);
        fflush(stdout);
        if (ids_out) fprintf(ids_out, ",%d", tok);
        CK(cudaMemcpyAsync(m->tokens + m->host_pos, &tok, 4, cudaMemcpyHostToDevice, m->st));
        if (graph) CK(cudaGraphLaunch(graph, m->st));
        else {
            gprof = ndec > 0;   // (the first step is warm-up)
            gl_forward(m, 1, 0);
            gl_head(m, 0, 1);
            gl_add_int(m->pos, 1, m->st);
        }
        m->host_pos++;
        CK(cudaMemcpyAsync(&tok, m->out_tok, 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        if (ndec == 0) t2 = now();   // the first step pays for the graph's upload
    }
    double t3 = now();
    if (ids_out) { if (tok == GL_EOS || tok == GL_EOT) fprintf(ids_out, ",%d", tok); fclose(ids_out); }
    printf("\n");
    fprintf(stderr, "[prefill %d tok %.3f s = %.0f tok/s | decode %d tok %.3f s = %.1f tok/s]\n", np, t1 - t0, np / (t1 - t0), ndec - 1,
            t3 - t2, ndec > 1 ? (ndec - 1) / (t3 - t2) : 0.0);
    if (!graph && ndec > 1) {
        double tot = 0;
        for (int k = 0; k < 16 && gp_name[k]; k++) tot += gp_ms[k];
        fprintf(stderr, "per decode step (GPU time, events, %d steps): %.3f ms\n", ndec - 1, tot / (ndec - 1));
        for (int k = 0; k < 16 && gp_name[k]; k++)
            fprintf(stderr, "  %-15s %8.1f us  %5.1f%%\n", gp_name[k], 1000 * gp_ms[k] / (ndec - 1), 100 * gp_ms[k] / tot);
    }
    return 0;
}
