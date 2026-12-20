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
#include <sys/stat.h>
#include <unistd.h>

#include "glimmer.h"
#include "jade.h"
#include "safet.h"

static int env_int(const char *k, int def) { return getenv(k) && *getenv(k) ? atoi(getenv(k)) : def; }

int glimmer_gguf(const char *path) {
    struct stat sb;
    if (stat(path, &sb) == 0 && S_ISDIR(sb.st_mode)) {   // the NVFP4 checkpoint's directory: config.json names the model type
        char cp[1024], buf[4096] = {0};
        snprintf(cp, sizeof cp, "%s/config.json", path);
        FILE *f = fopen(cp, "r");
        if (!f) return 0;
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        buf[n] = 0;
        return strstr(buf, "\"muse_glimmer\"") != NULL;
    }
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

// global-layer attention splits that cover every position of the context (uncaptured runs, the plain decode graph)
static int gl_att_ns_max(GModel *m) { return gl_gsplit_of(m->max_ctx / 32) + 1; }
// ... for windows whose rows end before the context bucket of position p ends
static int gl_bucket(int p) { return (p + MAXT) / GL_CTX_BUCKET + 1; }
static int gl_att_ns(int bucket) { return gl_gsplit_of(bucket * GL_CTX_BUCKET / 32) + 1; }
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
    gl_set_rope(gguf_float(&m->g, "muse-glimmer.rope.freq_base_swa", 500000.0), m->max_ctx + 2 * MAXT);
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
    const char *s;
    uint64_t len = gguf_str_at(&m->g, "tokenizer.ggml.tokens", 0, &s);
    for (int i = 0; i < GL_VOCAB && len; i++) {   // walk the string array once
        m->vocab_str[i] = s;
        m->vocab_len[i] = (int)len;
        s += len;
        len = *(const uint64_t *)s;
        s += 8;
    }
}
static void gl_buffers(GModel *m) {

    const int R = m->chunk > MAXT ? m->chunk : MAXT;
    m->h = dalloc((size_t)R * GL_HID * 4);
    m->y = dalloc((size_t)R * GL_HID * 4);
    m->qkvg = dalloc((size_t)R * GL_QKVG * 4);
    m->qh = dalloc((size_t)R * GL_QD * 2);
    size_t pd = (size_t)(gl_att_ns_max(m) + 1) * MAXT, pp = (size_t)m->chunk;
    m->wgraph = calloc((size_t)(m->max_ctx / GL_CTX_BUCKET + 2) * (MAXT + 1), sizeof(cudaGraphExec_t));
    m->part = dalloc((pd > pp ? pd : pp) * GL_NH * (GL_HD + 2) * 4);
    m->gu = dalloc((size_t)MAXT * 2 * GL_FF * 4);
    m->logits = dalloc((size_t)MAXT * GL_VOCAB * 4 * (m->nv ? 2 : 1));   // NVFP4: lm_head's two K slices
    size_t xn = (size_t)R * GL_HID > (size_t)MAXT * GL_FF ? (size_t)R * GL_HID : (size_t)MAXT * GL_FF;
    m->xq.q = dalloc(xn); m->xq.d = dalloc(xn / 32 * 4); m->xq.s = dalloc(xn / 16 * 4);
    xn = (size_t)m->chunk * GL_FF;
    if (!m->nv) { m->hq.q = dalloc(xn); m->hq.d = dalloc(xn / 32 * 4); m->hq.s = dalloc(xn / 16 * 4); }
    if (m->nv) {   // the NVFP4 path's activation rows (the matmul inputs of a chunk or window)
        m->x4.q = dalloc((size_t)R * GL_HID / 2); m->x4.s = dalloc((size_t)R * GL_HID / 16); m->x4.r = dalloc((size_t)R * 4);
        m->h4.q = dalloc((size_t)R * GL_FF / 2); m->h4.s = dalloc((size_t)R * GL_FF / 16); m->h4.r = dalloc((size_t)R * 4);
        m->xh.h = dalloc((size_t)R * GL_HID * 2); m->xh.r = dalloc((size_t)R * 4);
        m->xf = dalloc((size_t)MAXT * GL_HID * 2);
    }
    m->tokens = dalloc((size_t)m->max_ctx * 4);
    m->pos = dalloc(4);
    m->pos_tmp = dalloc(4);
    m->pa_cnt = dalloc(4);
    if (m->nv) {   // image input: no position takes an image row until a request says so
        m->img_map = dalloc((size_t)m->max_ctx * 4);
        CK(cudaMemset(m->img_map, 0xFF, (size_t)m->max_ctx * 4));
    }
    m->samp = dalloc(sizeof(SampleP));   // zero: greedy
    m->tap_r0 = 1 << 30;
    m->att_ns = gl_att_ns_max(m);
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
    CK(cudaDeviceSynchronize());   // (dalloc's zero fills run on the legacy stream, which m->st does not wait for)
    fprintf(stderr, " done. VRAM %.1f GiB\n", vram_used / 1073741824.0);
}


// ---------------------------------------------------------------------------------------------------------------
// The NVFP4 checkpoint (ModelOpt safetensors, `--model DIR`): the same model, its QAT NVFP4 weights (docs/GLIMMER.md
// section 13). What the loader does to match the GGUF conventions the kernels follow: q / k rows go from the
// checkpoint's rotate-half layout to interleaved pairs (as llama.cpp's converter permutes them), the four layer norms
// become 1 + w, q_norm = qk_scale_factor and k_norm = ones are synthesized; matrices sharing an input are stacked (they
// share their tensor scale in this checkpoint, which the loader checks); the W4A16 matrices' codes are permuted into
// the fp16 fragment order on the device (gn_perm).
// ---------------------------------------------------------------------------------------------------------------
#define NV_SHARDS 16
static int gl_pol_nv;   // the loaded weights are NVFP4 (the window policy's cost table)
static SafeT nv_sh[NV_SHARDS];
static int nv_nsh;
static const void *nv_get(const char *name, const char *dt, int64_t *shape, int *nd) {
    char d[8];
    for (int i = 0; i < nv_nsh; i++) {
        const void *p = safet_get(&nv_sh[i], name, d, shape, nd);
        if (p) {
            if (dt && strcmp(d, dt)) { fprintf(stderr, "%s: dtype %s, expected %s\n", name, d, dt); exit(1); }
            return p;
        }
    }
    fprintf(stderr, "missing tensor %s\n", name);
    exit(1);
}
static float nv_f32(const char *name) {
    int64_t sh[4];
    int nd;
    return *(const float *)nv_get(name, "F32", sh, &nd);
}
static float bf16f(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
// a BF16 norm vector as fp32 (plus add: the layer norms' 1 + w)
static float *nv_vec(const char *name, float add) {
    int64_t sh[4];
    int nd;
    const uint16_t *p = nv_get(name, "BF16", sh, &nd);
    float *v = malloc(sh[0] * 4);
    for (int64_t i = 0; i < sh[0]; i++) v[i] = bf16f(p[i]) + add;
    float *d = upload(v, sh[0] * 4);
    free(v);
    return d;
}
// matrices of one width stacked along rows into one NW (rows [codes | scales]); qk: rows permuted per head of 128
// from rotate-half to interleaved pairs (row 2i + j of a head <- row 64 j + i)
static NW nv_mat(int n, const char **names, const int *qk, int perm) {
    int64_t rows = 0, cols = 0, sh[4];
    int nd;
    float g = 0.f;
    for (int k = 0; k < n; k++) {
        char nm[160];
        nv_get(names[k], "U8", sh, &nd);
        if (k && sh[1] * 2 != cols) { fprintf(stderr, "%s: width\n", names[k]); exit(1); }
        cols = sh[1] * 2;
        rows += sh[0];
        snprintf(nm, sizeof nm, "%s_scale_2", names[k]);
        const float gk = nv_f32(nm);
        if (k && gk != g) { fprintf(stderr, "%s: tensor scale %g differs from %g\n", names[k], gk, g); exit(1); }
        g = gk;
    }
    const int64_t ld = NW_LD(cols);
    uint8_t *buf = malloc(rows * ld);
    int64_t r0 = 0;
    for (int k = 0; k < n; k++) {
        char nm[160];
        const uint8_t *q = nv_get(names[k], "U8", sh, &nd);
        const int64_t nr = sh[0];
        snprintf(nm, sizeof nm, "%s_scale", names[k]);
        const uint8_t *sc = nv_get(nm, "F8_E4M3", sh, &nd);
        for (int64_t r = 0; r < nr; r++) {
            int64_t src = r;
            if (qk && qk[k]) { const int64_t hd = r / GL_HD, i = (r % GL_HD) / 2, j = r % 2; src = hd * GL_HD + j * (GL_HD / 2) + i; }
            memcpy(buf + (r0 + r) * ld, q + src * (cols / 2), cols / 2);
            memcpy(buf + (r0 + r) * ld + cols / 2, sc + src * (cols / 16), cols / 16);
        }
        r0 += nr;
    }
    NW w = {(int)rows, (int)cols, upload(buf, rows * ld), g, perm};
    free(buf);
    if (perm) gn_perm(w.w, rows, (int)cols, 0);
    return w;
}
// a JSON string's contents at p (just after its opening quote) unescaped into *o (advanced); returns the position just
// after the closing quote
static const char *jstr(const char *p, char **o) {
    char *d = *o;
    while (*p && *p != '"') {
        if (*p != '\\') { *d++ = *p++; continue; }
        p++;
        const char c = *p++;
        if (c != 'u') { *d++ = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c; continue; }
        char hx[5] = {p[0], p[1], p[2], p[3], 0};
        unsigned cp = (unsigned)strtoul(hx, NULL, 16);
        p += 4;
        if (cp >= 0xD800 && cp < 0xDC00 && p[0] == '\\' && p[1] == 'u') {   // a surrogate pair
            char lo[5] = {p[2], p[3], p[4], p[5], 0};
            cp = 0x10000 + ((cp - 0xD800) << 10) + ((unsigned)strtoul(lo, NULL, 16) - 0xDC00);
            p += 6;
        }
        if (cp < 0x80) *d++ = (char)cp;
        else if (cp < 0x800) { *d++ = (char)(0xC0 | cp >> 6); *d++ = (char)(0x80 | (cp & 63)); }
        else if (cp < 0x10000) { *d++ = (char)(0xE0 | cp >> 12); *d++ = (char)(0x80 | ((cp >> 6) & 63)); *d++ = (char)(0x80 | (cp & 63)); }
        else { *d++ = (char)(0xF0 | cp >> 18); *d++ = (char)(0x80 | ((cp >> 12) & 63)); *d++ = (char)(0x80 | ((cp >> 6) & 63)); *d++ = (char)(0x80 | (cp & 63)); }
    }
    *o = d;
    return *p ? p + 1 : p;
}
// the vocabulary's strings from tokenizer.json (model.vocab, then added_tokens), for printing tokens
static char *nv_vocab_buf;
static void nv_vocab(GModel *m, const char *dir) {
    char path[1024];
    snprintf(path, sizeof path, "%s/tokenizer.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "%s: no tokenizer.json, tokens print as ids\n", dir); return; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *js = malloc(n + 1);
    js[fread(js, 1, n, f)] = 0;
    fclose(f);
    nv_vocab_buf = malloc(n + 1);
    char *o = nv_vocab_buf;
    const char *v = strstr(js, "\"vocab\"");
    if (v && (v = strchr(v, '{'))) {
        for (v++;;) {
            while (*v && *v != '"' && *v != '}') v++;
            if (*v != '"') break;
            char *str = o;
            const char *p = jstr(v + 1, &o);
            while (*p == ':' || *p == ' ') p++;
            const long id = strtol(p, (char **)&v, 10);
            if (id >= 0 && id < GL_VOCAB) { m->vocab_str[id] = str; m->vocab_len[id] = (int)(o - str); }
        }
    }
    const char *a = strstr(js, "\"added_tokens\""), *e = a ? strchr(a, ']') : NULL;
    while (a && (a = strstr(a, "\"id\":")) && a < e) {   // (the array's entries hold no ']')
        const long id = strtol(a + 5, NULL, 10);
        const char *c = strstr(a, "\"content\":");
        if (!c) break;
        char *str = o;
        a = jstr(strchr(c + 10, '"') + 1, &o);
        if (id >= 0 && id < GL_VOCAB) { m->vocab_str[id] = str; m->vocab_len[id] = (int)(o - str); }
    }
    free(js);
}
// the global layers' K / V in NVFP4: GLIMMER_KV4=1 / 0, by default when the context limit is above 256K (fp16 K / V
// would not fit beside the weights much past that)
static int gl_kv4(const GModel *m) {
    static int v = -2;
    if (v == -2) v = getenv("GLIMMER_KV4") && *getenv("GLIMMER_KV4") ? atoi(getenv("GLIMMER_KV4")) : -1;
    return v >= 0 ? v : m->max_ctx > 262144;
}
static void gl_load_nv(GModel *m, const char *dir) {
    char path[1024];
    for (int i = 1; i <= NV_SHARDS; i++) {   // model-0000i-of-0000n.safetensors
        int found = 0;
        for (int n = i; n <= NV_SHARDS && !found; n++) {
            snprintf(path, sizeof path, "%s/model-%05d-of-%05d.safetensors", dir, i, n);
            if (access(path, R_OK) == 0) found = !safet_open(&nv_sh[nv_nsh++], path);
        }
        if (!found) break;
    }
    if (!nv_nsh) { fprintf(stderr, "%s: no model-*.safetensors\n", dir); exit(1); }
    m->nv = 1;
    gl_pol_nv = 1;
    gl_set_rope(500000.0, m->max_ctx + 2 * MAXT);
    const char *P = "model.language_model.";
    char nm[8][160];
    for (int l = 0; l < GL_NL; l++) {
        GLayer *L = &m->L[l];
        L->local = l % 4 != 3;
        const char *pq[4] = {"q", "k", "v", "gate"};
        const char *names[4];
        for (int k = 0; k < 4; k++) { snprintf(nm[k], 160, "%slayers.%d.self_attn.%s_proj.weight", P, l, pq[k]); names[k] = nm[k]; }
        const int qk[4] = {1, 1, 0, 0};
        L->nqkvg = nv_mat(4, names, qk, 1);
        snprintf(nm[0], 160, "%slayers.%d.self_attn.o_proj.weight", P, l);
        names[0] = nm[0];
        L->no = nv_mat(1, names, NULL, 1);
        snprintf(nm[0], 160, "%slayers.%d.mlp.gate_proj.weight", P, l);
        snprintf(nm[1], 160, "%slayers.%d.mlp.up_proj.weight", P, l);
        names[1] = nm[1];
        L->ngu = nv_mat(2, names, NULL, 0);
        snprintf(nm[0], 160, "%slayers.%d.mlp.down_proj.weight", P, l);
        L->ndown = nv_mat(1, names, NULL, 0);
        snprintf(nm[0], 160, "%slayers.%d.mlp.down_proj.input_scale", P, l);
        L->gs_down = 1.f / nv_f32(nm[0]);
        snprintf(nm[0], 160, "%slayers.%d.input_layernorm.weight", P, l);
        L->attn_norm = nv_vec(nm[0], 1.f);
        snprintf(nm[0], 160, "%slayers.%d.post_attention_layernorm.weight", P, l);
        L->post_attn_norm = nv_vec(nm[0], 1.f);
        snprintf(nm[0], 160, "%slayers.%d.pre_feedforward_layernorm.weight", P, l);
        L->ffn_norm = nv_vec(nm[0], 1.f);
        snprintf(nm[0], 160, "%slayers.%d.post_feedforward_layernorm.weight", P, l);
        L->post_ffn_norm = nv_vec(nm[0], 1.f);
        float qn[GL_HD], kn[GL_HD];
        for (int i = 0; i < GL_HD; i++) { qn[i] = 3.87f; kn[i] = 1.f; }
        L->q_norm = upload(qn, sizeof qn);
        L->k_norm = upload(kn, sizeof kn);
        L->ring = L->local ? GL_WIN + m->chunk : m->max_ctx;
        // GLIMMER_KV4=1: the global layers' K / V in NVFP4 (the checkpoint's trained KV recipe; 72 bytes a head instead
        // of 256): codes [ring][2][64], then scales [ring][2][8]
        L->kv4 = !L->local && gl_kv4(m);
        L->K = dalloc((size_t)L->ring * (L->kv4 ? GL_NKV * 72 : GL_KVD * 2));
        L->V = dalloc((size_t)L->ring * (L->kv4 ? GL_NKV * 72 : GL_KVD * 2));
        fprintf(stderr, "\rloading layer %d/%d  vram %.1f GiB", l + 1, GL_NL, vram_used / 1073741824.0);
    }
    const char *names[1] = {nm[0]};
    snprintf(nm[0], 160, "%sembed_tokens.weight", P);
    m->nembed = nv_mat(1, names, NULL, 0);
    snprintf(nm[0], 160, "lm_head.weight");
    m->nlm_head = nv_mat(1, names, NULL, 1);
    snprintf(nm[0], 160, "%snorm.weight", P);
    m->out_norm = nv_vec(nm[0], 0.f);
    nv_vocab(m, dir);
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
// GLIMMER_SKIP=group,group: those kernel groups are not launched (timing experiments only: the output is garbage)
static const char *gskip;
static int gl_skip(const char *name) {
    if (!gskip) gskip = getenv("GLIMMER_SKIP") ? getenv("GLIMMER_SKIP") : "";
    if (!*gskip) return 0;
    const char *p = strstr(gskip, name);
    return p && (p == gskip || p[-1] == ',') && (p[strlen(name)] == ',' || !p[strlen(name)]);
}
#define GP(name, stmt) do { if (gl_skip(name)) break; if (!gprof) { stmt; break; } \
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
// L2 prefetches of a decode window (gl_prefetch): MB of the next GEMV's first rows that the small kernels before it
// stream into L2. GLIMMER_PF=o,gu1,gu2,down,qkvg overrides (0: none). QK prep: o_proj; attention: gate/up; the norm
// after o_proj: more gate/up; SwiGLU: down; the norm after down: the next layer's q/k/v/gate (or lm_head).
static int pf_mb[5] = {-1};
static int64_t qw_bytes(QW W) { return (int64_t)W.rows * (W.cols / 256) * 144; }
static GlPf gl_pf(QW W, int64_t off, int mb) {
    GlPf r = {NULL, 0};
    int64_t n = (int64_t)mb << 20, tot = qw_bytes(W);
    if (mb <= 0 || off >= tot) return r;
    if (n > tot - off) n = tot - off;
    r.p = W.w + off;
    r.n = n & ~(int64_t)15;
    return r;
}
static void gl_forward_nv(GModel *m, int T, int pf);
static void gl_forward(GModel *m, int T, int pf) {
    if (m->nv) { gl_forward_nv(m, T, pf); return; }
    cudaStream_t st = m->st;
    if (att_ref < 0) att_ref = env_int("GLIMMER_ATT_REF", 0);
    if (pf_mb[0] < 0) {
        int d[5] = {16, 32, 8, 8, 8};
        if (getenv("GLIMMER_PF")) {
            memset(d, 0, sizeof d);
            sscanf(getenv("GLIMMER_PF"), "%d,%d,%d,%d,%d", &d[0], &d[1], &d[2], &d[3], &d[4]);
        }
        memcpy(pf_mb, d, sizeof d);
    }
    const GlPf none = {NULL, 0};
    GP("embed+norm", gl_embed(m->embed, m->tokens, m->pos, m->h, T, st));
    after_layer(m, 0, T);
    GP("embed+norm", gl_norm_quant(m->h, m->L[0].attn_norm, GL_EPS, m->xq, NULL, T, st));
    for (int l = 0; l < GL_NL; l++) {
        GLayer *L = &m->L[l];
        int ny = 1;
        GP("qkvg", gl_mm(m, L->wqkvg, T, m->xq, m->qkvg, GL_QKVG, pf));
        GP("qk_prep", gl_qk_prep(m->qkvg, 0, L->q_norm, L->k_norm, m->pos, L->local, L->K, L->V, L->ring, 0, m->qh, T,
                                 pf ? none : gl_pf(L->wo, 0, pf_mb[0]), st));
        // decode: split the keys (a local layer has at most GL_WIN + T - 1 of them); prefill: the chunk's rows fill the GPU
        int ns = pf ? 1 : L->local ? GL_ATT_SPLIT_LOCAL : m->att_ns, tps = pf ? 1 << 24 : L->local ? GL_ATT_TPS_LOCAL : 0;
        if (att_ref) GP("attention", gl_attention_ref(m->qh, L->K, L->V, L->ring, m->pos, L->local, m->part, m->qkvg, m->xq, NULL, T, st));
        else GP(L->local ? "attn_local" : "attn_global", gl_attention(m->qh, L->K, L->V, L->ring, m->pos, L->local, ns, tps, m->part, m->qkvg, m->xq,
                                                                      NULL, T, pf ? none : gl_pf(L->wgu, 0, pf_mb[1]), st));
        GP("o_proj", gl_mm(m, L->wo, T, m->xq, m->y, GL_HID, pf));
        GP("norms", gl_add_norm_quant(m->h, m->y, 1, 0, L->post_attn_norm, L->ffn_norm, m->xq, NULL, T,
                                      pf ? none : gl_pf(L->wgu, (int64_t)pf_mb[1] << 20, pf_mb[2]), st));
        if (pf) {   // gate/up with silu(gate) * up quantized in the epilogue, then down
            if (!k_pf_gemm_swiglu(L->wgu, T, NULL, NULL, 0, NULL, m->xq, m->hq, 0, st)) { fprintf(stderr, "prefill swiglu gemm\n"); exit(1); }
            gl_mm(m, L->wdown, T, m->hq, m->y, GL_HID, 1);
        } else {
            GP("gate_up", gl_mm(m, L->wgu, T, m->xq, m->gu, 2 * GL_FF, 0));
            GP("swiglu_q", gl_swiglu_quant(m->gu, T, m->xq, gl_pf(L->wdown, 0, pf_mb[3]), st));
            GP("down", ny = gl_mm(m, L->wdown, T, m->xq, m->y, GL_HID, 0));
        }
        GP("norms", gl_add_norm_quant(m->h, m->y, ny, (int64_t)MAXT * GL_HID, L->post_ffn_norm, l + 1 < GL_NL ? m->L[l + 1].attn_norm : m->out_norm,
                                      m->xq, NULL, T, pf ? none : gl_pf(l + 1 < GL_NL ? m->L[l + 1].wqkvg : m->lm_head, 0, pf_mb[4]), st));
        after_layer(m, l + 1, T);
        if (m->gd && l % 12 == 1 && m->tap_r0 < T)   // the drafter's taps: the residual after layers 1, 13, 25, 37, 49
            GP("taps", gd_tap(m->h + (size_t)m->tap_r0 * GL_HID, T - m->tap_r0, m->gd->taps, l / 12, st));
    }
}

// The forward on the NVFP4 weights: the same sequence as gl_forward with the NVFP4 matmuls (glimmer_nv4.cu). The
// attention projections take fp16 rows (XH, W4A16), the FFN NVFP4 rows (XF4, W4A4): the norm after o_proj writes the
// gate/up input with its dynamic per-row global scale, the down projection's input is quantized with the layer's
// static scale (in the gate/up GEMM's epilogue at prefill, gl_swiglu_f4 at decode). Decode GEMVs leave partial
// outputs (2 K slices for W4A16, 3 for down) that their consumers add in order.
static int down_dyn = -1;   // GLIMMER_DOWN_DYN=1: decode windows quantize the down input with its dynamic row scale (A/B)
// an NVFP4 matrix's byte range for gl_prefetch (as gl_pf for Q4_K)
static GlPf nw_pf(NW W, int64_t off, int mb) {
    GlPf r = {NULL, 0};
    int64_t n = (int64_t)mb << 20, tot = (int64_t)W.rows * NW_LD(W.cols);
    if (mb <= 0 || off >= tot) return r;
    if (n > tot - off) n = tot - off;
    r.p = W.w + off;
    r.n = n & ~(int64_t)15;
    return r;
}
static void gl_forward_nv(GModel *m, int T, int pf) {
    cudaStream_t st = m->st;
    m->last_pf = pf;
    if (att_ref < 0) att_ref = env_int("GLIMMER_ATT_REF", 0);
    if (pf_mb[0] < 0) {   // (GLIMMER_PF, as gl_forward; on these GEMVs, which issue 3 - 5 tiles before the grid-dependency
                          // wait, only gate/up's first 16 MB during attention pays: T = 1 9.70 -> 9.61 ms, all: 9.68)
        int d[5] = {0, 16, 0, 0, 0};
        if (getenv("GLIMMER_PF")) {
            memset(d, 0, sizeof d);
            sscanf(getenv("GLIMMER_PF"), "%d,%d,%d,%d,%d", &d[0], &d[1], &d[2], &d[3], &d[4]);
        }
        memcpy(pf_mb, d, sizeof d);
    }
    if (down_dyn < 0) down_dyn = env_int("GLIMMER_DOWN_DYN", 0);
    const GlPf none = {NULL, 0};
    GlOut oh = {GO_XH}, o4 = {GO_XF4}, of = {GO_F16};
    oh.h = m->xh;
    o4.f = m->x4;
    of.x = m->xf;
    const GlOut oa = pf ? oh : of;   // the attention projections' input: scaled fp16 rows (prefill GEMM) or unscaled (decode GEMV)
    const int64_t qys = pf ? 0 : (int64_t)MAXT * GL_QKVG, yys = (int64_t)MAXT * GL_HID;
    GP("embed+norm", gn_embed(m->nembed, m->tokens, m->pos, m->h, T, 1, m->img_map, m->img_rows, st));
    after_layer(m, 0, T);
    GP("embed+norm", gl_norm_out(m->h, m->L[0].attn_norm, GL_EPS, oa, T, st));
    for (int l = 0; l < GL_NL; l++) {
        GLayer *L = &m->L[l];
        int ny = 1;
        if (pf) GP("qkvg", gn_gemmh(L->nqkvg, m->xh, T, m->qkvg, GL_QKVG, st));
        else GP("qkvg", gn_gemvf(L->nqkvg, m->xf, GL_HID, T, m->qkvg, GL_QKVG, qys, st));
        GP("qk_prep", gl_qk_prep(m->qkvg, qys, L->q_norm, L->k_norm, m->pos, L->local, L->K, L->V, L->ring, L->kv4, m->qh, T,
                                 pf ? none : nw_pf(L->no, 0, pf_mb[0]), st));
        const int ns = pf ? 1 : L->local ? GL_ATT_SPLIT_LOCAL : m->att_ns, tps = pf ? 1 << 24 : L->local ? GL_ATT_TPS_LOCAL : 0;
        if (pf && !att_ref) GP(L->local ? "attn_local" : "attn_global", gl_pf_attention(m->qh, L->K, L->V, L->ring, L->kv4, m->pos, L->local, m->part, T, m->pa_cnt, st));
        else GP(L->local ? "attn_local" : "attn_global", gl_attn_splits(m->qh, L->K, L->V, L->ring, L->kv4, m->pos, L->local, ns, tps, m->part, T,
                                                                        pf ? none : nw_pf(L->ngu, 0, pf_mb[1]), st));
        if (pf) GP("merge", gl_merge_h(m->part, ns, m->qkvg, qys, m->xh, T, st));
        else GP("merge", gl_merge_f(m->part, ns, m->pos, L->local, tps, m->qkvg, qys, m->xf, T, st));
        if (pf) GP("o_proj", gn_gemmh(L->no, m->xh, T, m->y, GL_HID, st));
        else GP("o_proj", ny = gn_gemvf(L->no, m->xf, GL_QD, T, m->y, GL_HID, yys, st));
        GP("norms", gl_add_norm_out(m->h, m->y, ny, yys, L->post_attn_norm, L->ffn_norm, o4, T,
                                    pf ? none : nw_pf(L->ngu, (int64_t)pf_mb[1] << 20, pf_mb[2]), st));
        if (pf) {
            GP("gate_up", gn_gemm4_swiglu(L->ngu, m->x4, T, L->gs_down, m->h4, st));
            GP("down", gn_gemm4(L->ndown, m->h4, T, m->y, GL_HID, st));
            ny = 1;
        } else {
            GP("gate_up", gn_gemv4(L->ngu, m->x4, T, m->gu, 2 * GL_FF, 0, st));
            GP("swiglu_q", gl_swiglu_f4(m->gu, T, down_dyn ? 0.f : L->gs_down, m->h4, nw_pf(L->ndown, 0, pf_mb[3]), st));
            GP("down", ny = gn_gemv4(L->ndown, m->h4, T, m->y, GL_HID, yys, st));
        }
        GP("norms", gl_add_norm_out(m->h, m->y, ny, yys, L->post_ffn_norm, l + 1 < GL_NL ? m->L[l + 1].attn_norm : m->out_norm, oa, T,
                                    pf ? none : nw_pf(l + 1 < GL_NL ? m->L[l + 1].nqkvg : m->nlm_head, 0, pf_mb[4]), st));
        after_layer(m, l + 1, T);
        if (m->gd && l % 12 == 1 && m->tap_r0 < T)
            GP("taps", gd_tap(m->h + (size_t)m->tap_r0 * GL_HID, T - m->tap_r0, m->gd->taps, l / 12, st));
    }
}
// NVFP4: lm_head of rows r0 .. r0 + n - 1 of the final-norm rows into m->logits (raw; two K slices added): scaled
// fp16 rows after a prefill chunk (pf), unscaled after a decode window
static void gl_lm_nv(GModel *m, int r0, int n, int pf) {
    XH x = {m->xh.h + (size_t)r0 * GL_HID, m->xh.r + r0};
    if (pf) gn_gemvh(m->nlm_head, x, n, m->logits, GL_VOCAB, (int64_t)MAXT * GL_VOCAB, m->st);
    else gn_gemvf(m->nlm_head, m->xf + (size_t)r0 * GL_HID, GL_HID, n, m->logits, GL_VOCAB, (int64_t)MAXT * GL_VOCAB, m->st);
    gn_add_parts(m->logits, (int64_t)n * GL_VOCAB, m->logits + (size_t)MAXT * GL_VOCAB, m->st);
}
// logits (softcapped) of rows r0 .. r0 + n - 1 of the final-norm rows in xq into m->logits rows 0.., greedy ids into out_tok
static void gl_head(GModel *m, int r0, int n) {
    QX x = qx_rows(m->xq, r0, GL_HID);
    if (m->nv) GP("lm_head", gl_lm_nv(m, r0, n, m->last_pf));
    else GP("lm_head", gl_mm(m, m->lm_head, n, x, m->logits, GL_VOCAB, 0));
    GP("softcap+argmax", gl_softcap(m->logits, (int64_t)n * GL_VOCAB, m->st); k_argmax(m->logits, GL_VOCAB, m->out_tok, n, m->st));
}

// rows r0 .. r0 + n - 1 of the final-norm rows: logits (softcapped) and the request's sampling (greedy: argmax) into
// out_tok; row r draws with the uniform of position *pos + r (the position it is computed at, as every window does)
static void gl_head_sample(GModel *m, int r0, int n, const int *pos) {
    QX x = qx_rows(m->xq, r0, GL_HID);
    if (m->nv) GP("lm_head", gl_lm_nv(m, r0, n, m->last_pf));
    else GP("lm_head", gl_mm(m, m->lm_head, n, x, m->logits, GL_VOCAB, 0));
    GP("softcap+sample", gl_softcap(m->logits, (int64_t)n * GL_VOCAB, m->st); k_sample(m->logits, GL_VOCAB, m->out_tok, n, m->samp, pos, m->st));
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
        m->tap_r0 = n - GL_WIN - p0 > 0 ? n - GL_WIN - p0 : 0;   // the drafter needs the context of the last GL_WIN positions
        gl_forward(m, T, pf && T > MAXT ? 1 : 0);
        if (m->gd && m->tap_r0 < T) {
            gl_set_int(m->pos_tmp, p0 + m->tap_r0, m->st);
            gd_ctx(m, T - m->tap_r0, pf && T > MAXT, m->pos_tmp);
        }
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
                if (m->nv) {
                    XH xh = {m->xh.h + (size_t)(r - p0) * GL_HID, m->xh.r + (r - p0)};
                    if (k > MAXT) gn_gemmh(m->nlm_head, xh, k, lg, GL_VOCAB, m->st);
                    else {
                        gn_gemvh(m->nlm_head, xh, k, lg, GL_VOCAB, (int64_t)MAXT * GL_VOCAB, m->st);
                        gn_add_parts(lg, (int64_t)k * GL_VOCAB, lg + (size_t)MAXT * GL_VOCAB, m->st);
                    }
                } else if (k > MAXT) k_pf_gemm(m->lm_head, k, NULL, NULL, 0, NULL, NULL, x, lg, GL_VOCAB, m->st);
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
        m->att_ns = gl_att_ns(gl_bucket(p0));
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        gl_forward(m, T, 0);
        gl_head(m, 0, T);
        if (m->gd) { m->tap_r0 = 0; gd_ctx(m, T, 0, m->pos); }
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
// Speculative decoding. A pass verifies a window of T = 1 + k rows at host_pos: the pending token and k drafts. The
// window's graph (one per T, captured on first use) runs the forward with the drafter's taps, the head with the
// request's sampling on every row, and the drafter's context K/V of the T rows. Drafts are accepted while they equal
// the target's own token for their row; the first mismatch is replaced by the target's token. A row's token is drawn
// with the uniform of (seed, its position), so a re-verified position draws the same token: the loop samples exactly
// from the target, greedy or not. No state to commit: K/V are positional and a rejected row is overwritten later.
// Drafts: a prompt-lookup match of 8+ tokens is verified as is (pol_lookup sizes it), otherwise DFlash-2 proposes 15
// tokens and pol_window picks how many to verify from their confidences and the fixed window cost table below.
// ---------------------------------------------------------------------------------------------------------------
// verify window cost (ms) by width, RTX 5090, short context, with the drafter's context K/V (GLIMMER_TBENCH with
// --draft): the policy's fixed table, to which the draft's cost is added (output must not depend on timing:
// docs/DEVELOPMENT.md)
static const double gl_cost[MAXT + 1] = {0, 10.07, 10.08, 10.21, 10.38, 10.56, 10.71, 10.93, 11.18, 11.69, 11.83, 11.89, 12.10, 12.32,
                                         12.46, 12.59, 12.75};
// the same on the NVFP4 weights (flatter: the W4A4 GEMV's cost hardly grows with the width)
static const double gl_cost_nv[MAXT + 1] = {0, 9.61, 9.67, 9.88, 9.92, 10.11, 10.21, 10.32, 10.43, 10.73, 10.79, 10.88, 10.93, 10.98,
                                            11.06, 11.14, 11.23};
#define GL_DRAFT_MS 1.85
void gl_pol_init(Policy *p) {
    pol_init(p);
    for (int t = 1; t <= MAXT; t++) p->base[t] = (gl_pol_nv ? gl_cost_nv : gl_cost)[t] + GL_DRAFT_MS;
}
static cudaGraphExec_t gl_wgraph(GModel *m, int T) {
    const int b = gl_bucket(m->host_pos);
    cudaGraphExec_t *ge = &m->wgraph[(size_t)b * (MAXT + 1) + T];
    if (!*ge) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        m->tap_r0 = 0;
        m->att_ns = gl_att_ns(b);
        gl_forward(m, T, 0);
        gl_head_sample(m, 0, T, m->pos);
        if (m->gd) gd_ctx(m, T, 0, m->pos);
        CK(cudaStreamEndCapture(m->st, &g));
        // a new context bucket changes only launch dimensions and arguments: update the nearest bucket's graph of the same
        // width in place and move it here (RTX 5090: ~0.1 ms instead of a 0.5-1 ms instantiate per width)
        cudaGraphExec_t *src = NULL;
        const int nb = m->max_ctx / GL_CTX_BUCKET + 2;
        for (int d = 1; d < nb && !src; d++) {
            if (b - d >= 0 && m->wgraph[(size_t)(b - d) * (MAXT + 1) + T]) src = &m->wgraph[(size_t)(b - d) * (MAXT + 1) + T];
            else if (b + d < nb && m->wgraph[(size_t)(b + d) * (MAXT + 1) + T]) src = &m->wgraph[(size_t)(b + d) * (MAXT + 1) + T];
        }
        cudaGraphExecUpdateResultInfo info;
        if (src && cudaGraphExecUpdate(*src, g, &info) == cudaSuccess) {
            *ge = *src;
            *src = NULL;
        } else {
            (void)cudaGetLastError();
            CK(cudaGraphInstantiate(ge, g, 0));
        }
        cudaGraphDestroy(g);
        m->att_ns = gl_att_ns_max(m);
    }
    return *ge;
}
// verify win[0 .. T) at host_pos (the tokens are copied into place); out[i]: the target's token after row i
double gl_vgpu_ms;   // GLIMMER_PASSPROF: GPU time of the verify graphs (events around the launch)
void gl_verify(GModel *m, const int *win, int T, int *out) {
    static int pp = -1;
    static cudaEvent_t e0, e1;
    if (pp < 0 && (pp = getenv("GLIMMER_PASSPROF") != NULL)) { cudaEventCreate(&e0); cudaEventCreate(&e1); }
    CK(cudaMemcpyAsync(m->tokens + m->host_pos, win, T * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaMemcpyAsync(m->pos, &m->host_pos, 4, cudaMemcpyHostToDevice, m->st));
    cudaGraphExec_t ge = gl_wgraph(m, T);
    if (pp) cudaEventRecord(e0, m->st);
    CK(cudaGraphLaunch(ge, m->st));
    if (pp) {
        cudaEventRecord(e1, m->st);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        gl_vgpu_ms += ms;
    }
    CK(cudaMemcpyAsync(out, m->out_tok, T * 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
}
// Prompt positions p0 .. p1 - 1 (m->tokens holds them from p0 on): prefill chunks, the drafter's context of the last
// GL_WIN of them; then the token after position p1 - 1, sampled as a window row at that position would be. host_pos = p1.
int gl_prefill_run(GModel *m, int p0, int p1) {
    int T = 0, c0 = p0;
    while (c0 < p1) {
        T = p1 - c0 < m->chunk ? p1 - c0 : m->chunk;
        gl_set_int(m->pos, c0, m->st);
        m->tap_r0 = p1 - GL_WIN - c0 > 0 ? p1 - GL_WIN - c0 : 0;
        gl_forward(m, T, T > MAXT);
        if (m->gd && m->tap_r0 < T) {
            gl_set_int(m->pos_tmp, c0 + m->tap_r0, m->st);
            gd_ctx(m, T - m->tap_r0, T > MAXT, m->pos_tmp);
        }
        c0 += T;
    }
    m->tap_r0 = 1 << 30;
    gl_set_int(m->pos_tmp, p1 - 1, m->st);
    gl_head_sample(m, T - 1, 1, m->pos_tmp);
    int tok;
    CK(cudaMemcpyAsync(&tok, m->out_tok, 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    m->host_pos = p1;
    return tok;
}
// One pass after the pending token tok at host_pos: drafts (up to kmax), verification. acc: tok then the accepted
// drafts (returns their number, >= 1); *next: the target's token after them. Commits: host_pos advances past acc.
int gl_pass(GModel *m, GSpec *sp, int tok, int kmax, int *acc, int *next) {
    int win[MAXT], out[MAXT], k = 0, match = 0, lookup = 0;
    float conf[GD_BLOCK];
    win[0] = tok;
    ng_push(&sp->ng, tok);   // the lookup index holds the committed tokens and the pending one
    if (kmax > MAXT - 1) kmax = MAXT - 1;
    if (sp->spec && kmax > 0) {
        k = sp->lookup ? ng_draft(&sp->ng, kmax, win + 1, &match) : 0;
        if (k && (!m->gd || match >= 8)) {
            k = pol_lookup(&sp->pol, k, match);
            lookup = k > 0;
        } else k = 0;
        if (!lookup && m->gd) {
            double t0 = now();
            gd_draft(m, tok, m->host_pos, win + 1, conf);
            sp->draft_ms += (now() - t0) * 1e3;
            sp->drafts++;
            k = sp->fixed ? sp->fixed : pol_window(&sp->pol, conf, kmax);
            if (k > kmax) k = kmax;
        }
    }
    const int T = 1 + k;
    double t0 = now();
    gl_verify(m, win, T, out);
    sp->verify_ms += (now() - t0) * 1e3;
    int a = 0;
    while (a < k && win[1 + a] == out[a]) a++;
    pol_observe(&sp->pol, T, 0, a, lookup ? NULL : conf, lookup, match);
    for (int i = 0; i <= a; i++) {
        acc[i] = win[i];
        if (i) ng_push(&sp->ng, win[i]);
    }
    *next = out[a];
    m->host_pos += a + 1;
    sp->passes++;
    sp->rows += T;
    sp->accepted += a;
    if (lookup) { sp->lk_passes++; sp->lk_acc += a; }
    if (T <= MAXT) sp->hist[T]++;
    return a + 1;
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
    "  --draft FILE      the DFlash-2 drafter GGUF (dflash-*.gguf; default $GLIMMER_DRAFT)\n"
    "  --spec            speculative decoding (DFlash-2 + prompt lookup), prints acceptance and speed\n"
    "  --nolookup        no prompt-lookup drafts\n"
    "  --serve           serve protocol v1 on stdin / stdout (docs/serve-protocol.md), with --draft if given\n"
    "settings: docs/ENV.md, \"Muse Glimmer\"\n";

// --spec: the serve loop's passes on one prompt, greedy (GLIMMER_TEMP / GLIMMER_SEED: sampled); GLIMMER_SPEC_FIXED=k
// verifies k DFlash drafts every pass instead of the policy's choice (acceptance measurements)
static int gl_spec_cli(GModel *m, const int *prompt, int np, int n_gen, int lookup) {
    static GSpec sp;
    sp.spec = 1;
    sp.lookup = lookup;
    sp.fixed = env_int("GLIMMER_SPEC_FIXED", 0);
    SampleP smp = {0.f, 1.f, 0, 0};
    if (getenv("GLIMMER_TEMP")) smp.temp = (float)atof(getenv("GLIMMER_TEMP"));
    smp.seed = env_int("GLIMMER_SEED", 0);
    CK(cudaMemcpyAsync(m->samp, &smp, sizeof smp, cudaMemcpyHostToDevice, m->st));
    gl_pol_init(&sp.pol);
    ng_init(&sp.ng, m->max_ctx);
    for (int i = 0; i < np; i++) ng_push(&sp.ng, prompt[i]);
    CK(cudaMemcpyAsync(m->tokens, prompt, (size_t)np * 4, cudaMemcpyHostToDevice, m->st));
    double t0 = now();
    int tok = gl_prefill_run(m, 0, np);
    double t1 = now();
    {   // capture every window width's graph for this context bucket, and the draft's, before the clock starts
        const int hp = m->host_pos;
        int win[MAXT] = {0}, out[MAXT], dt[GD_BLOCK];
        float dc[GD_BLOCK];
        for (int T = 1; T <= MAXT; T++) gl_wgraph(m, T);
        if (m->gd) gd_draft(m, tok, hp, dt, dc);
        (void)win; (void)out;
        m->host_pos = hp;
    }
    FILE *ids_out = getenv("GLIMMER_IDS_OUT") ? fopen(getenv("GLIMMER_IDS_OUT"), "w") : NULL;
    if (ids_out) for (int i = 0; i < np; i++) fprintf(ids_out, i ? ",%d" : "%d", prompt[i]);
    int emitted = 0, acc[MAXT], next, stop = 0;
    double t2 = 0;
    while (emitted < n_gen && !stop && m->host_pos + MAXT < m->max_ctx) {
        if (tok == GL_EOS || tok == GL_EOT) break;
        int n = gl_pass(m, &sp, tok, n_gen - emitted - 1, acc, &next);
        if (emitted == 0) t2 = now();   // (the first pass captures its graphs)
        for (int i = 0; i < n && !stop; i++) {
            if (acc[i] == GL_EOS || acc[i] == GL_EOT) {
                if (ids_out) fprintf(ids_out, ",%d", acc[i]);
                stop = 1;
                break;
            }
            gl_print_token(m, acc[i]);
            if (ids_out) fprintf(ids_out, ",%d", acc[i]);
            emitted++;
        }
        fflush(stdout);
        tok = next;
    }
    double t3 = now();
    if (ids_out) { if (tok == GL_EOS || tok == GL_EOT) fprintf(ids_out, ",%d", tok); fclose(ids_out); }
    printf("\n");
    fprintf(stderr, "[prefill %d tok %.3f s | %d tokens in %ld passes: %.2f a pass (lookup passes %ld, %.2f), %.1f tok/s after the first pass;"
                    " verify %.2f ms, draft %.2f ms a pass]\n", np, t1 - t0, emitted, sp.passes, (double)(sp.accepted + sp.passes) / sp.passes,
            sp.lk_passes, sp.lk_passes ? (double)sp.lk_acc / sp.lk_passes + 1 : 0.0, sp.passes > 1 ? (emitted - 1) / (t3 - t2) : 0.0,
            sp.verify_ms / sp.passes, sp.drafts ? sp.draft_ms / sp.drafts : 0.0);
    extern double gl_vgpu_ms;
    if (getenv("GLIMMER_PASSPROF")) fprintf(stderr, "wall %.2f ms a pass; verify graphs %.2f ms GPU a pass\n", (t3 - t2) * 1e3 / (sp.passes - 1), gl_vgpu_ms / sp.passes);
    fprintf(stderr, "window widths:");
    for (int t = 1; t <= MAXT; t++) if (sp.hist[t]) fprintf(stderr, " %d:%ld", t, sp.hist[t]);
    fprintf(stderr, "\n");
    return 0;
}

int glimmer_main(int argc, char **argv) {
    const char *path = NULL, *ids_arg = NULL, *draft = getenv("GLIMMER_DRAFT");
    int n_gen = 128, dump = 0, do_ppl = 0, spec = 0, lookup = 1, serve = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) path = argv[++i];
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) draft = argv[++i];
        else if (!strcmp(argv[i], "--spec")) spec = 1;
        else if (!strcmp(argv[i], "--nolookup")) lookup = 0;
        else if (!strcmp(argv[i], "--serve")) serve = 1;
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_arg = argv[++i];
        else if (!strcmp(argv[i], "--dump")) dump = 1;
        else if (!strcmp(argv[i], "--ppl")) do_ppl = 1;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { fputs(gl_usage, stdout); return 0; }
    }
    if (!path || (!ids_arg && !serve)) { fputs(gl_usage, stderr); return 1; }
    if (!ids_arg) ids_arg = "";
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
    struct stat sb;
    if (stat(path, &sb) == 0 && S_ISDIR(sb.st_mode)) gl_load_nv(m, path);
    else gl_load(m, path);
    gl_buffers(m);
    fprintf(stderr, "loaded in %.1f s; context %d, prefill chunk %d\n", now() - t0, m->max_ctx, m->chunk);
    if (serve) {
        if (draft && *draft) m->gd = gd_load(m, draft);
        glimmer_serve(m);
        return 0;
    }
    if (do_ppl) return gl_ppl(m, prompt, np);
    if (draft && *draft && (spec || env_int("GLIMMER_TBENCH", 0))) m->gd = gd_load(m, draft);
    if (spec) return gl_spec_cli(m, prompt, np, n_gen, lookup);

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

    if (env_int("GLIMMER_PFPROF", 0)) {   // per-group GPU time of a prefill (events, uncaptured; after a warm-up prefill)
        gl_prefill(m, prompt, np, 0, NULL);
        memset(gp_name, 0, sizeof gp_name);
        memset(gp_ms, 0, sizeof gp_ms);
        gprof = 1;
        gl_prefill(m, prompt, np, 0, NULL);
        gprof = 0;
        double tot = 0;
        for (int j = 0; j < 16 && gp_name[j]; j++) tot += gp_ms[j];
        for (int j = 0; j < 16 && gp_name[j]; j++) fprintf(stderr, "  %-15s %9.2f ms  %5.1f%%\n", gp_name[j], gp_ms[j], 100 * gp_ms[j] / tot);
        fprintf(stderr, "  total %.2f ms (%d tokens)\n", tot, np);
    }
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
