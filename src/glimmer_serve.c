// glimmer_serve.c - `jade --model FILE.gguf --serve`: the Muse Glimmer engine behind the server, protocol v1
// (docs/serve-protocol.md) on stdin / stdout, as serve.c is for Qwen4:
//   G id=.. max=.. temp=.. top_p=.. top_k=.. seed=.. stop=a,b ck=p,q ids=a,b,...   ->  T id=.. a,b,...  (per verify pass)
//   C id=..                                                                    ->  E id=.. reason=.. reused=.. ...
// The engine always stops at <|end_of_text|> (200001) and <|eot|> (200008); stop ids are not emitted.
//
// Prefix reuse. The model has no recurrent state: a position's K/V stay in the cache until something overwrites them,
// so a checkpoint is a token sequence the cache holds, plus what the rings forget: the 39 sliding-window layers keep
// positions mod (2048 + chunk) and the drafter its K/V mod GD_RING, so a slot keeps copies of both rings' rows of its
// 2048 positions below n (78 + 40 MB). A slot is restored when its tokens are a proper prefix of the prompt, the global
// layers' cache still holds them (kv[0, n) are its tokens: no prompt wrote over them since) and they were computed with
// the same prefill cuts (kv_at, as in serve.c: the prefill's rounding depends on where its runs start and end). The
// slots: the conversation's prompt and, after the reply, prompt + reply (whose rows come from verify windows, a cut no
// prefill makes), 4 of them LRU; and 3 for the shared prefixes the server names (ck=, the end of the system turn).
// Repeatability: the window policy and the lookup index start afresh with every request, and every window computes
// a row's bits independently of its width (gl_gemv, attention splits at absolute positions), so a request gives the
// same ids whatever ran before it, and greedy output equals plain greedy decoding's.
#include <poll.h>
#include <string.h>
#include <unistd.h>

#include "glimmer.h"
#include "jade.h"

#define GS_SLOTS 4
#define GS_PREFIX 3
#define GS_CK 4
typedef struct {
    uint16_t *lk, *lv;         // local layers' K / V rows of positions n - GL_WIN .. n - 1: [layer][GL_WIN][256] fp16
    uint16_t *dk, *dv;         // drafter K / V of the same positions: [GD_L][GL_WIN][8 x 128] fp16
    int *tok, n;
    uint64_t at;               // the hash chain of the prefill cuts that computed the K/V below n
    long long used;
} GSlot;
typedef struct {
    char *buf;
    size_t len, cap;
    int eof;
} GIn;
static char *gs_line(GIn *in, int wait) {   // the next complete line, or NULL: none yet (wait = 0) or end of input
    for (;;) {
        char *nl = in->len ? memchr(in->buf, '\n', in->len) : NULL;
        if (nl) {
            size_t n = nl - in->buf;
            char *l = malloc(n + 1);
            memcpy(l, in->buf, n);
            l[n] = 0;
            memmove(in->buf, nl + 1, in->len - n - 1);
            in->len -= n + 1;
            return l;
        }
        if (in->eof) return NULL;
        if (!wait) {
            struct pollfd pf = {0, POLLIN, 0};
            if (poll(&pf, 1, 0) <= 0) return NULL;
        }
        if (in->cap - in->len < 65536) in->buf = realloc(in->buf, in->cap = in->cap * 2 + 65536);
        ssize_t r = read(0, in->buf + in->len, in->cap - in->len);
        if (r <= 0) in->eof = 1;
        else in->len += r;
    }
}
static const char *gs_val(const char *line, const char *key) {
    size_t k = strlen(key);
    for (const char *p = line; (p = strstr(p, key)); p++)
        if ((p == line || p[-1] == ' ') && p[k] == '=') return p + k + 1;
    return NULL;
}
static int gs_ids(const char *v, int *out, int max) {
    int n = 0;
    while (v && *v && *v != ' ' && n < max) {
        char *e;
        long x = strtol(v, &e, 10);
        if (e == v) break;
        out[n++] = (int)x;
        v = *e == ',' ? e + 1 : e;
    }
    return n;
}
static uint64_t gs_chain(uint64_t h, int cut) {
    uint64_t z = h + 0x9E3779B97F4A7C15ull * (uint64_t)(cut + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
// rows of positions lo .. n - 1 between a ring (row bytes rb, ring slots) and a slot's linear copy
static void gs_ring(GModel *m, uint16_t *keep, uint16_t *ring, int slots, size_t rb, int lo, int n, int save) {
    for (int p = lo; p < n;) {
        const int r = p % slots, c = n - p < slots - r ? n - p : slots - r;
        uint8_t *a = (uint8_t *)keep + (size_t)(p - lo) * rb, *b = (uint8_t *)ring + (size_t)r * rb;
        CK(cudaMemcpyAsync(save ? a : b, save ? b : a, (size_t)c * rb, cudaMemcpyDeviceToDevice, m->st));
        p += c;
    }
}
static void gs_copy(GModel *m, GSlot *s, int save) {
    const int lo = s->n > GL_WIN ? s->n - GL_WIN : 0;
    int k = 0;
    for (int l = 0; l < GL_NL; l++) {
        GLayer *L = &m->L[l];
        if (!L->local) continue;
        gs_ring(m, s->lk + (size_t)k * GL_WIN * GL_KVD, L->K, L->ring, GL_KVD * 2, lo, s->n, save);
        gs_ring(m, s->lv + (size_t)k * GL_WIN * GL_KVD, L->V, L->ring, GL_KVD * 2, lo, s->n, save);
        k++;
    }
    for (int i = 0; m->gd && i < GD_L; i++) {
        gs_ring(m, s->dk + (size_t)i * GL_WIN * GD_NKV * GL_HD, m->gd->Kc[i], GD_RING, GD_NKV * GL_HD * 2, lo, s->n, save);
        gs_ring(m, s->dv + (size_t)i * GL_WIN * GD_NKV * GL_HD, m->gd->Vc[i], GD_RING, GD_NKV * GL_HD * 2, lo, s->n, save);
    }
}

// Image input (img=FILE, docs/GLIMMER.md section 16): the server's vision encoder wrote one bf16 row of the text
// width per <|patch|> id, image after image ("MGIMG1\0\0", u32 images, u32 6656, u32 rows per image, the rows). Image
// k's rows go to the k-th run of <|patch|> ids through img_map (the embedding reads a mapped position's row instead of
// its token's). Returns the first image position, or -1 if the file does not match the prompt.
static int gs_images(GModel *m, const char *path, const int *prompt, int np) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8];
    uint32_t hd[2];
    int ok = fread(magic, 1, 8, f) == 8 && !memcmp(magic, "MGIMG1\0\0", 8) && fread(hd, 4, 2, f) == 2 && hd[1] == GL_HID && hd[0] > 0 &&
             hd[0] < 4096;
    uint32_t *rows = ok ? malloc(hd[0] * 4) : NULL;
    ok = ok && fread(rows, 4, hd[0], f) == hd[0];
    int *map = malloc((size_t)np * 4), first = -1;
    int64_t total = 0;
    uint32_t k = 0;
    for (int p = 0; ok && p < np; p++) {
        map[p] = -1;
        if (prompt[p] != GL_PATCH) continue;
        int e = p;
        while (e < np && prompt[e] == GL_PATCH) e++;
        if (k >= hd[0] || (uint32_t)(e - p) != rows[k]) { ok = 0; break; }
        if (first < 0) first = p;
        for (int q = p; q < e; q++) map[q] = (int)(total + q - p);
        total += rows[k++];
        p = e - 1;
    }
    ok = ok && k == hd[0];
    if (ok && total > m->img_cap) {
        if (m->img_rows) cudaFree(m->img_rows);
        CK(cudaMalloc((void **)&m->img_rows, (size_t)total * GL_HID * 2));
        m->img_cap = (int)total;
    }
    uint16_t *buf = ok ? malloc((size_t)total * GL_HID * 2) : NULL;
    ok = ok && fread(buf, 2, (size_t)total * GL_HID, f) == (size_t)total * GL_HID;
    fclose(f);
    if (ok) {
        CK(cudaMemcpy(m->img_rows, buf, (size_t)total * GL_HID * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m->img_map, map, (size_t)np * 4, cudaMemcpyHostToDevice));
    }
    free(rows); free(map); free(buf);
    return ok ? first : -1;
}

void glimmer_serve(GModel *m) {
    int nlocal = 0;
    for (int l = 0; l < GL_NL; l++) nlocal += m->L[l].local;
    static GSlot slot[GS_SLOTS + GS_PREFIX];
    for (int k = 0; k < GS_SLOTS + GS_PREFIX; k++) {
        slot[k].lk = dalloc((size_t)nlocal * GL_WIN * GL_KVD * 2);
        slot[k].lv = dalloc((size_t)nlocal * GL_WIN * GL_KVD * 2);
        if (m->gd) {
            slot[k].dk = dalloc((size_t)GD_L * GL_WIN * GD_NKV * GL_HD * 2);
            slot[k].dv = dalloc((size_t)GD_L * GL_WIN * GD_NKV * GL_HD * 2);
        }
        slot[k].tok = malloc((size_t)m->max_ctx * 4);
    }
    CK(cudaDeviceSynchronize());
    fprintf(stderr, "serve: %d + %d prefix slots, VRAM %.1f GiB\n", GS_SLOTS, GS_PREFIX, vram_used / 1073741824.0);
    long long clock_ = 0;
    int *prompt = malloc((size_t)m->max_ctx * 4), stop_ids[64], ck[GS_CK];
    int *kv = malloc((size_t)m->max_ctx * 4), kv_n = 0;
    uint64_t *kv_at = calloc((size_t)m->max_ctx + 1, 8);
    static GSpec sp;
    sp.spec = 1;
    sp.lookup = getenv("GLIMMER_NOLOOKUP") == NULL;
    sp.fixed = getenv("GLIMMER_SPEC_FIXED") ? atoi(getenv("GLIMMER_SPEC_FIXED")) : 0;
    if (getenv("GLIMMER_NOSPEC")) sp.spec = 0;
    GIn in = {0};
    char *queue[256];
    int nq = 0;
    printf("R ready max_ctx=%d\n", m->max_ctx);
    fflush(stdout);
    for (;;) {
        char *line = nq ? queue[0] : gs_line(&in, 1);
        if (nq) memmove(queue, queue + 1, --nq * sizeof *queue);
        if (!line) break;
        if (line[0] != 'G') { free(line); continue; }
        const char *v;
        unsigned long id = (v = gs_val(line, "id")) ? strtoul(v, NULL, 10) : 0;
        int n_gen = (v = gs_val(line, "max")) ? atoi(v) : 256;
        SampleP smp = {0.f, 1.f, 0, 0};
        if ((v = gs_val(line, "temp"))) smp.temp = (float)atof(v);
        if ((v = gs_val(line, "top_p"))) smp.top_p = (float)atof(v);
        if ((v = gs_val(line, "top_k"))) smp.top_k = atoi(v);
        if ((v = gs_val(line, "seed"))) smp.seed = strtoull(v, NULL, 10);
        int nstop = gs_ids(gs_val(line, "stop"), stop_ids, 62), np = gs_ids(gs_val(line, "ids"), prompt, m->max_ctx);
        stop_ids[nstop++] = GL_EOS;
        stop_ids[nstop++] = GL_EOT;
        int nck = gs_ids(gs_val(line, "ck"), ck, GS_CK);
        char img_path[1024] = {0};
        if ((v = gs_val(line, "img"))) sscanf(v, "%1023s", img_path);
        free(line);
        int lim = np;   // checkpoints may cover positions below lim only: an image's rows are not in its token ids
        if (img_path[0] && np && np + MAXT < m->max_ctx) {
            lim = m->nv ? gs_images(m, img_path, prompt, np) : -1;
            if (lim < 0) fprintf(stderr, "request %lu: image rows that do not match the prompt (or a Q4_K model)\n", id);
        }
        if (np == 0 || np + MAXT >= m->max_ctx || lim < 0) {
            printf("E id=%lu reason=%s reused=0 prompt=%d prefill_ms=0 gen=0 gen_ms=0\n", id, np && lim >= 0 ? "context" : "error", np);
            fflush(stdout);
            continue;
        }
        double t0 = now();
        int use = -1, reuse = 0;   // the longest slot that is a proper prefix of the prompt and that the cache still holds
        for (int k = 0; k < GS_SLOTS + GS_PREFIX; k++)
            if (slot[k].n > reuse && slot[k].n < np && slot[k].n <= lim && slot[k].n <= kv_n && !memcmp(slot[k].tok, prompt, (size_t)slot[k].n * 4) &&
                !memcmp(slot[k].tok, kv, (size_t)slot[k].n * 4) && kv_at[slot[k].n] == slot[k].at) {
                use = k;
                reuse = slot[k].n;
            }
        if (use >= 0) {
            gs_copy(m, &slot[use], 0);
            if (use >= GS_SLOTS) slot[use].used = ++clock_;
        }
        CK(cudaMemcpyAsync(m->samp, &smp, sizeof smp, cudaMemcpyHostToDevice, m->st));
        CK(cudaMemcpyAsync(m->tokens + reuse, prompt + reuse, (size_t)(np - reuse) * 4, cudaMemcpyHostToDevice, m->st));
        memset(kv_at + reuse + 1, 0, (size_t)((kv_n > np ? kv_n : np) - reuse) * 8);
        uint64_t chain = use >= 0 ? slot[use].at : 0x9E3779B97F4A7C15ull;
        // the shared prefixes past the restored position: prefill up to each, then save it into a prefix slot
        int at = reuse;
        for (int j = 0; j < nck; j++) {
            const int c = ck[j];
            if (c <= at || c >= np || c > lim) continue;
            gl_prefill_run(m, at, c);
            at = c;
            kv_at[c] = chain = gs_chain(chain, c);
            int d = GS_SLOTS;
            for (int k = GS_SLOTS; k < GS_SLOTS + GS_PREFIX; k++) {
                if (slot[k].n == c && !memcmp(slot[k].tok, prompt, (size_t)c * 4)) { d = k; break; }
                if (slot[k].used < slot[d].used) d = k;
            }
            slot[d].n = c;
            slot[d].at = chain;
            gs_copy(m, &slot[d], 1);
            memcpy(slot[d].tok, prompt, (size_t)c * 4);
            slot[d].used = ++clock_;
        }
        int tok = gl_prefill_run(m, at, np);
        kv_at[np] = chain = gs_chain(chain, np);
        int dst = use;   // the prompt's checkpoint: into the conversation's slot, else the least recently used one
        if (dst < 0 || dst >= GS_SLOTS) {
            dst = 0;
            for (int k = 1; k < GS_SLOTS; k++) if (slot[k].used < slot[dst].used) dst = k;
        }
        if (lim < np) {   // images: their positions map back to token rows, and no checkpoint holds them
            CK(cudaMemsetAsync(m->img_map, 0xFF, (size_t)np * 4, m->st));
            dst = -1;
        } else {
            slot[dst].n = np;
            slot[dst].at = chain;
            gs_copy(m, &slot[dst], 1);
            memcpy(slot[dst].tok, prompt, (size_t)np * 4);
            slot[dst].used = ++clock_;
        }
        memcpy(kv, prompt, (size_t)np * 4);
        kv_n = np;
        CK(cudaStreamSynchronize(m->st));
        double t1 = now();
        // per request: the window policy and the lookup index (its choices depend on this request alone)
        gl_pol_init(&sp.pol);
        ng_init(&sp.ng, m->max_ctx);
        for (int i = 0; i < np; i++) ng_push(&sp.ng, prompt[i]);
        int emitted = 0, acc[MAXT], next;
        const char *reason = "length";
        while (emitted < n_gen) {
            for (char *l; (l = gs_line(&in, 0));) {   // a cancel of this request ends it; a cancel of a queued one drops it
                if (l[0] == 'C' && (v = gs_val(l, "id")) && strtoul(v, NULL, 10) == id) { reason = "cancel"; free(l); }
                else if (l[0] == 'C' && (v = gs_val(l, "id"))) {
                    unsigned long cid = strtoul(v, NULL, 10);
                    for (int k = 0; k < nq; k++) {
                        const char *qv = gs_val(queue[k], "id");
                        if (qv && strtoul(qv, NULL, 10) == cid) {
                            free(queue[k]);
                            memmove(queue + k, queue + k + 1, (--nq - k) * sizeof *queue);
                            printf("E id=%lu reason=cancel reused=0 prompt=0 prefill_ms=0 gen=0 gen_ms=0\n", cid);
                            break;
                        }
                    }
                    free(l);
                } else if (nq < 256) queue[nq++] = l;
                else free(l);
            }
            if (!strcmp(reason, "cancel")) break;
            int is_stop = 0;
            for (int k = 0; k < nstop; k++) is_stop |= tok == stop_ids[k];
            if (is_stop) { reason = "stop"; break; }
            if (emitted + 1 >= n_gen) {   // the budget's last token needs no pass of its own
                printf("T id=%lu %d\n", id, tok);
                fflush(stdout);
                emitted++;
                break;
            }
            if (m->host_pos + MAXT >= m->max_ctx) { reason = "context"; break; }
            const int hp = m->host_pos;
            int n = gl_pass(m, &sp, tok, n_gen - emitted - 1, acc, &next);
            for (int i = 0; i < n; i++) kv[hp + i] = acc[i];
            kv_n = m->host_pos;
            int na = 1, stop = 0;   // tok, then the accepted drafts up to a stop id
            for (int i = 1; i < n && !stop; i++) {
                for (int k = 0; k < nstop; k++) stop |= acc[i] == stop_ids[k];
                if (!stop) na++;
            }
            printf("T id=%lu", id);
            for (int i = 0; i < na; i++) printf(i ? ",%d" : " %d", acc[i]);
            printf("\n");
            fflush(stdout);
            emitted += na;
            tok = next;
            if (stop) { reason = "stop"; break; }
        }
        double t2 = now();
        // the post-reply checkpoint: prompt + reply as far as the cache holds it, in another conversation slot (the
        // prompt's own stays for a turn that drops the reasoning or regenerates); its rows come from verify windows
        if (kv_n > np && lim == np && !getenv("GLIMMER_NOPOSTCK")) {
            kv_at[kv_n] = chain = gs_chain(chain, -kv_n);
            int post = -1;
            for (int k = 0; k < GS_SLOTS; k++)
                if (k != dst && (post < 0 || slot[k].used < slot[post].used)) post = k;
            slot[post].n = kv_n;
            slot[post].at = chain;
            gs_copy(m, &slot[post], 1);
            memcpy(slot[post].tok, kv, (size_t)kv_n * 4);
            slot[post].used = ++clock_;
            CK(cudaStreamSynchronize(m->st));
        }
        printf("E id=%lu reason=%s reused=%d prompt=%d prefill_ms=%.1f gen=%d gen_ms=%.1f\n", id, reason, reuse, np, (t1 - t0) * 1e3,
               emitted, (t2 - t1) * 1e3);
        fflush(stdout);
        if (getenv("GLIMMER_SERVE_STATS"))
            fprintf(stderr, "request %lu: %d tokens, %ld passes (%.2f a pass), draft %.2f ms, verify %.2f ms a pass\n", id, emitted, sp.passes,
                    sp.passes ? (double)(sp.accepted + sp.passes) / sp.passes : 0.0, sp.drafts ? sp.draft_ms / sp.drafts : 0.0,
                    sp.passes ? sp.verify_ms / sp.passes : 0.0);
        memset(&sp.passes, 0, (char *)&sp.verify_ms + sizeof sp.verify_ms - (char *)&sp.passes);
    }
}
