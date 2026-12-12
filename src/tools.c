// tools.c - measurement and debugging tools (off the production path; all selected by env vars or flags, docs/ENV.md):
// QWEN4_BENCH (single kernels), QWEN4_CHECK (int8 vs fp32 matrices, DeltaNet window vs reference), QWEN4_TBENCH
// (verify window cost curve, with QWEN4_STAMP / QWEN4_PROF breakdowns), --ppl, --dfeval and the drafter's timelines.
#include <math.h>
#include <stddef.h>
#include <string.h>

#include "jade.h"

// --bench: effective bandwidth of single kernels (back-to-back launches, no dependencies between iterations)
static void bench_one(Model *m, const char *name, double bytes, void (*fn)(Model *, void *), void *arg) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 10; i++) fn(m, arg);
    cudaEventRecord(a, m->st);
    int n = 200;
    for (int i = 0; i < n; i++) fn(m, arg);
    cudaEventRecord(b, m->st);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    double us = 1000.0 * ms / n;
    fprintf(stderr, "  %-28s %8.2f us  %7.1f GB/s\n", name, us, bytes / us / 1e3);
}
static int bench_T = 1;
// the matmul alone: the input (and its int8 copy) is set up once by bench() before timing
static void b_gemv(Model *m, void *arg) { gemv(m, *(QW *)arg, bench_T, m->logits, VOCAB); }
static void b_gemv8k(Model *m, void *arg) { gemv(m, *(QW *)arg, bench_T, m->o[0], HC_O); }
static void b_exp(Model *m, void *arg) { mm(m, *(QW *)arg, m->plan_gu, 8, bench_T, m->gu, 1024); }
static void b_expd(Model *m, void *arg) { mm(m, *(QW *)arg, m->plan_down, 8, bench_T, m->ye, 2048); }
static void b_route(Model *m, void *arg) { k_moe_route(m->mlog, bench_T, m->plan_gu, m->plan_down, m->wts, m->st); }
static void b_argmax(Model *m, void *arg) { k_argmax(m->logits, VOCAB, m->out_tok, bench_T, m->st); }
static void b_hcnorm(Model *m, void *arg) { k_hc_write_norm_moe(m->h, m->sh, m->ye, m->wts, m->mlog, m->o[1], m->out_norm, m->xn, qx(m), bench_T, m->st); }
static void b_dnwin(Model *m, void *arg) { Layer *L = arg; k_dn_window(L->qkvz_buf, L->qkvz_buf + 12288, L->conv_w, L->conv_hist, L->A, L->dt_bias, L->ssm_norm, L->S, L->rec, m->dn_out, qx(m), bench_T, 0, m->st); }
static void b_hcold(Model *m, void *arg) {
    Layer *L = arg;
    k_hc_write_norm_moe(m->h, m->sh, m->ye, m->wts, m->mlog, m->o[1], L->hc_norm[0], m->xn, qx(m), bench_T, m->st);
    input(m, m->xn, 8192, XM_NONE, 0, 8192);
    gemv(m, L->hc_down[0], bench_T, m->o[0], HC_O);
}
static void b_hcup(Model *m, void *arg) {
    Layer *L = arg;
    k_hc_up_mix(L->hc_up[0], m->o[0], m->xn, NULL, NULL, NULL, m->x, qx(m), bench_T, m->st);
}
// cold-cache GEMV: each call uses the next layer's matrix (offset = byte offset of the QW field inside Layer)
static int rot_i;
static size_t rot_off;
static void b_rot(Model *m, void *arg) {
    int n = 0, want = rot_i++ % 30;
    for (int l = 0; l < NLAYER; l++) {
        if (!m->L[l].recurrent) continue;
        if (n++ == want) { gemv(m, *(QW *)((char *)&m->L[l] + rot_off), bench_T, m->logits, VOCAB); return; }
    }
}
static int bench_sel;
static void b_attn(Model *m, void *arg) {
    Layer *L = arg;
    k_attention(m->qbuf, L->kv, m->pos, m->sel, m->sw, bench_sel, m->part, m->qg, m->attn_out, qx(m), bench_T, m->st);
}
static void b_index(Model *m, void *arg) {
    Layer *L = arg;
    k_indexer(m->iqbuf, L->bkc, m->pos, m->score, m->ss, m->sel, m->sw, bench_T, idx_grid(6000 + bench_T), m->st);
}
static void b_quant(Model *m, void *arg) { k_quant_x(m->x, 2048, XM_NONE, bench_T, 2048, m->xq, m->st); }
static void b_empty(Model *m, void *arg) { k_add_pos(m->nkeep + 0, m->nkeep, m->st); }
static double qbytes(QW w, int rows) {
    double per = w.type == QT_Q8_0 ? 34.0 / 32 : w.type == QT_Q4_K ? 144.0 / 256 : w.type == QT_Q5_K ? 176.0 / 256 : w.type == QT_Q6_K ? 210.0 / 256 : w.type == QT_BF16 ? 2 : 4;
    return per * rows * w.cols;
}
// int8 vs fp32 path on one matrix: relative L2 error of y over T rows (x must hold real activations)
static void check_one(Model *m, const char *name, QW W, const float *x, int64_t ldx, int mode, int T, int cols) {
    int rows = W.rows;
    float *a = malloc((size_t)T * rows * 4), *b = malloc((size_t)T * rows * 4);
    int save = m->int8;
    CK(cudaMemset(m->logits, 0, (size_t)T * rows * 4));
    m->int8 = 0; input(m, x, ldx, mode, T, cols); gemv(m, W, T, m->logits, rows);
    CK(cudaStreamSynchronize(m->st)); CK(cudaGetLastError());
    CK(cudaMemcpy(a, m->logits, (size_t)T * rows * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemset(m->logits, 0, (size_t)T * rows * 4));
    m->int8 = ~0; input(m, x, ldx, mode, T, cols); gemv(m, W, T, m->logits, rows);
    CK(cudaStreamSynchronize(m->st)); CK(cudaGetLastError());
    CK(cudaMemcpy(b, m->logits, (size_t)T * rows * 4, cudaMemcpyDeviceToHost));
    m->int8 = save;
    double e = 0, n = 0;
    for (size_t i = 0; i < (size_t)T * rows; i++) { e += (a[i] - b[i]) * (double)(a[i] - b[i]); n += a[i] * (double)a[i]; }
    fprintf(stderr, "  %-28s rel err %.5f  (y[0] %.4f vs %.4f)\n", name, sqrt(e / n), a[0], b[0]);
    free(a); free(b);
}
void check(Model *m) {
    // fill x-like inputs with the activations of a short prefill
    int toks[16] = {248045, 846, 198, 1025, 314, 2715, 16451, 19, 508, 471, 264, 16866, 3074, 55267, 16401, 4560};
    step(m, toks, 16);
    int CT = getenv("QWEN4_CHECK_T") ? atoi(getenv("QWEN4_CHECK_T")) : 4;
    CK(cudaStreamSynchronize(m->st));
    Layer *L = &m->L[39];
    check_one(m, "qkvz/q Q8_0 (x)", L->recurrent ? L->qkvz : L->wq, m->x, 2048, XM_NONE, CT, 2048);
    check_one(m, "hc down Q8_0 (xn)", L->hc_down[0], m->xn, 8192, XM_NONE, CT, 8192);
    check_one(m, "hc up Q8_0 (o)", L->hc_up[0], m->o[0], HC_O, XM_SILU4, CT, HC_RANK);
    check_one(m, "sh down Q8_0 (shgu)", L->sh_down, m->gu + 4 * 8 * 1024, 1024, XM_SWIGLU, CT, 512);
    check_one(m, "lm_head Q6_K (x)", m->lm_head, m->x, 2048, XM_NONE, CT, 2048);
    QW g = L->gate; g.rows = g.rows;   // expert 0 of the stack
    check_one(m, "expert0 gate (x)", g, m->x, 2048, XM_NONE, CT, 2048);
    check_one(m, "expert0 down (gu)", L->down, m->gu, 1024, XM_SWIGLU, CT, 512);
    fprintf(stderr, "types: gate %d down %d lm %d\n", L->gate.type, L->down.type, m->lm_head.type);
    // DeltaNet window kernel vs the reference version, on the state and inputs left by the prefill (no state write)
    for (int l = 0; l < NLAYER; l++) {
        Layer *D = &m->L[l];
        if (!D->recurrent) continue;
        int T = 4;
        size_t n = (size_t)T * 4096;
        float *a = malloc(n * 4), *b = malloc(n * 4), *ra = malloc((size_t)T * 32 * 258 * 4), *rb = malloc((size_t)T * 32 * 258 * 4);
        QX none = {0};
        k_dn_window_ref(D->qkvz_buf, D->qkvz_buf + 12288, D->conv_w, D->conv_hist, D->A, D->dt_bias, D->ssm_norm, D->S, D->rec, m->dn_out, none, T, 0, m->st);
        CK(cudaStreamSynchronize(m->st));
        CK(cudaMemcpy(a, m->dn_out, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ra, D->rec, (size_t)T * 32 * 258 * 4, cudaMemcpyDeviceToHost));
        k_dn_window(D->qkvz_buf, D->qkvz_buf + 12288, D->conv_w, D->conv_hist, D->A, D->dt_bias, D->ssm_norm, D->S, D->rec, m->dn_out, none, T, 0, m->st);
        CK(cudaStreamSynchronize(m->st));
        CK(cudaMemcpy(b, m->dn_out, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rb, D->rec, (size_t)T * 32 * 258 * 4, cudaMemcpyDeviceToHost));
        double e = 0, nn = 0, er = 0;
        for (size_t i = 0; i < n; i++) { e += (a[i] - b[i]) * (double)(a[i] - b[i]); nn += a[i] * (double)a[i]; }
        for (size_t i = 0; i < (size_t)T * 32 * 258; i++) er = fmax(er, fabs(ra[i] - rb[i]));
        fprintf(stderr, "  dn_window layer %2d: rel err %.2e, rec max diff %.2e\n", l, sqrt(e / nn), er);
        free(a); free(b); free(ra); free(rb);
        if (l > 8) break;
    }
}
void bench(Model *m) {
    // a routing plan with 8 distinct experts
    Plan *p = calloc(1, sizeof(Plan));
    p->n_groups = 8;
    for (int g = 0; g < 8; g++) { p->expert[g] = g * 31; p->np[g] = 1; p->in_row[g][0] = 0; p->out_row[g][0] = g; }
    CK(cudaMemcpy(m->plan_gu, p, sizeof(Plan), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m->plan_down, p, sizeof(Plan), cudaMemcpyHostToDevice));
    Layer *L = &m->L[0];
    int T_list[] = {1, 2, 4, 8, 16};
    for (int ti = 0; ti < 5; ti++) {
        bench_T = T_list[ti];
        fprintf(stderr, "T = %d (%s)\n", bench_T, m->int8 ? "int8" : "fp32");
        bench_one(m, "empty kernel", 0, b_empty, NULL);
        bench_one(m, "quantize 2048", 0, b_quant, NULL);
        bench_one(m, "moe_route", 0, b_route, NULL);
        bench_one(m, "argmax", 0, b_argmax, NULL);
        bench_one(m, "hc_write_norm_moe", 0, b_hcnorm, NULL);
        bench_one(m, "dn_window", 0, b_dnwin, L);
        input(m, m->x, 2048, XM_NONE, bench_T, 2048);
        rot_off = offsetof(Layer, qkvz); bench_one(m, "COLD dn qkvz x30 layers", qbytes(L->qkvz, 12352), b_rot, NULL);
        rot_off = offsetof(Layer, sh_gate); bench_one(m, "COLD shared gate+up", qbytes(L->sh_gate, 1024), b_rot, NULL);
        input(m, m->xn, 8192, XM_NONE, bench_T, 8192);
        rot_off = offsetof(Layer, hc_down); bench_one(m, "COLD hc down", qbytes(L->hc_down[0], 260), b_rot, NULL);
        input(m, m->dn_out, 4096, XM_NONE, bench_T, 4096);
        rot_off = offsetof(Layer, ssm_out); bench_one(m, "COLD dn out", qbytes(L->ssm_out, 2048), b_rot, NULL);
        bench_one(m, "hc norm + down (2 kernels)", 0, b_hcold, L);
        bench_one(m, "hc up_mix", 0, b_hcup, L);
        {   // attention / indexer at 6000 tokens of (garbage) context
            Layer *A = &m->L[3];
            int p6 = 6000;
            CK(cudaMemcpy(m->pos, &p6, 4, cudaMemcpyHostToDevice));
            bench_sel = 0; bench_one(m, "attention dense @6000", 0, b_attn, A);
            bench_one(m, "indexer @6000", 0, b_index, A);
            bench_sel = 1; bench_one(m, "attention QSA @6000", 0, b_attn, A);
            p6 = 0;
            CK(cudaMemcpy(m->pos, &p6, 4, cudaMemcpyHostToDevice));
        }
        input(m, m->x, 2048, XM_NONE, bench_T, 2048);
        bench_one(m, "dn qkvz Q8_0 12288x2048", qbytes(L->qkvz, 12288), b_gemv, &L->qkvz);
        bench_one(m, "shared gate+up Q8_0 1024x2048", qbytes(L->sh_gate, 1024), b_gemv, &L->sh_gate);
        bench_one(m, "router F32 257x2048", qbytes(L->router, 257), b_gemv, &L->router);
        bench_one(m, "8 experts gate+up Q4_K", 8 * qbytes(L->gate, 1024), b_exp, &L->gate);
        bench_one(m, "lm_head Q6_K", qbytes(m->lm_head, VOCAB), b_gemv, &m->lm_head);
        input(m, m->dn_out, 4096, XM_NONE, bench_T, 4096);
        bench_one(m, "dn out Q8_0 2048x4096", qbytes(L->ssm_out, 2048), b_gemv, &L->ssm_out);
        input(m, m->xn, 8192, XM_NONE, bench_T, 8192);
        bench_one(m, "hc down Q8_0 260x8192", qbytes(L->hc_down[0], 260), b_gemv8k, &L->hc_down[0]);
        input(m, m->o[0], HC_O, XM_SILU4, bench_T, HC_RANK);
        bench_one(m, "hc up Q8_0 8192x256", qbytes(L->hc_up[0], 8192), b_gemv, &L->hc_up[0]);
        input(m, m->gu, 1024, XM_SWIGLU, bench_T * 8, 512);
        bench_one(m, "8 experts down Q5_K", 8 * qbytes(L->down, 2048), b_expd, &L->down);
    }
}


// QWEN4_TBENCH: the cost of one verify window (write_state = 0) against its width T, as a CUDA graph, at a context of
// QWEN4_TBENCH_CTX tokens (0: the prompt, prefilled); with QWEN4_STAMP the in-graph timeline of width QWEN4_TBENCH, with
// QWEN4_PROF its per-group breakdown without a graph
int tbench(Model *m, const int *prompt, int np) {
    int toks[MAXT];
    for (int i = 0; i < MAXT; i++) toks[i] = np > MAXT ? prompt[np - MAXT + i] : 1000 + i;   // real text: real expert overlap
    int warm = getenv("QWEN4_TBENCH_CTX") ? atoi(getenv("QWEN4_TBENCH_CTX")) / MAXT : 4;   // context length
    if (warm * MAXT + MAXT >= m->max_ctx) warm = m->max_ctx / MAXT - 2;
    if (warm == 0) {   // QWEN4_TBENCH_CTX=0: the context is the prompt itself (prefilled)
        int last;
        prefill(m, prompt, np, &last);
        memset(prof_ms, 0, sizeof prof_ms);
    }
    for (int i = 0; i < warm && i < 256; i++) step(m, toks, MAXT);
    if (warm > 256) {   // past 4096 tokens: tile the prefix's K/V, indexer keys and tokens over the rest (timing only)
        size_t n0 = m->host_pos, n = (size_t)warm * MAXT;
        size_t cb = kv_code_bytes(m->kvfmt), sb = kv_scale_bytes(m->kvfmt);
        for (int l = 0; l < NLAYER; l++) {
            Layer *L = &m->L[l];
            if (L->recurrent) continue;
            for (size_t q = n0; q < n; q += n0) {
                size_t c = n - q < n0 ? n - q : n0;
                CK(cudaMemcpyAsync((char *)L->kv.k + q * cb, L->kv.k, c * cb, cudaMemcpyDeviceToDevice, m->st));
                CK(cudaMemcpyAsync((char *)L->kv.v + q * cb, L->kv.v, c * cb, cudaMemcpyDeviceToDevice, m->st));
                if (sb) {
                    CK(cudaMemcpyAsync((char *)L->kv.ks + q * sb, L->kv.ks, c * sb, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync((char *)L->kv.vs + q * sb, L->kv.vs, c * sb, cudaMemcpyDeviceToDevice, m->st));
                }
                CK(cudaMemcpyAsync((char *)L->bkc + q / 4 * 256, L->bkc, c / 4 * 256, cudaMemcpyDeviceToDevice, m->st));
            }
        }
        for (size_t q = n0; q < n; q += n0) CK(cudaMemcpyAsync(m->tokens + q, m->tokens, (n - q < n0 ? n - q : n0) * 4, cudaMemcpyDeviceToDevice, m->st));
        m->host_pos = (int)n;
        CK(cudaMemcpyAsync(m->pos, &m->host_pos, 4, cudaMemcpyHostToDevice, m->st));
    }
    int indexed = m->host_pos + 1 > IDX_TOP * 4 + 3;   // as decode: QSA past 2051 tokens
    if (getenv("QWEN4_TBENCH_TEMP")) {   // sampled windows (temperature QWEN4_TBENCH_TEMP, top_p 0.95, top_k 20)
        SampleP sp = {(float)atof(getenv("QWEN4_TBENCH_TEMP")), 0.95f, 20, 1234};
        CK(cudaMemcpyAsync(m->samp, &sp, sizeof sp, cudaMemcpyHostToDevice, m->st));
    }
    CK(cudaMemcpyAsync(m->tokens + m->host_pos, toks, MAXT * 4, cudaMemcpyHostToDevice, m->st));
    if (getenv("QWEN4_STAMP")) {   // in-graph timeline of one window of width QWEN4_TBENCH
        int T = atoi(getenv("QWEN4_TBENCH"));
        CK(cudaMalloc((void **)&stamp_dev, 4096 * 8));
        cudaGraph_t g;
        cudaGraphExec_t ge;
        stamp_n = 0;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeGlobal));
        forward(m, T, 0, indexed);
        stamp(m, "end");
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        int n = stamp_n;
        unsigned long long *t = malloc(n * 8);
        const char *names[64] = {0};
        double sum[64] = {0}, cnt[64] = {0};
        for (int it = 0; it < 20; it++) {
            CK(cudaGraphLaunch(ge, m->st));
            CK(cudaStreamSynchronize(m->st));
            if (it < 5) continue;
            CK(cudaMemcpy(t, stamp_dev, n * 8, cudaMemcpyDeviceToHost));
            for (int i = 0; i + 1 < n; i++) {
                int k = 0;
                while (names[k] && strcmp(names[k], stamp_name[i])) k++;
                names[k] = stamp_name[i];
                sum[k] += (t[i + 1] - t[i]) * 1e-3;
                cnt[k] += 1;
            }
        }
        double tot = 0;
        for (int k = 0; names[k]; k++) tot += sum[k] / 15;
        fprintf(stderr, "window T=%d in-graph timeline (incl. ~0.5 us per probe, %d probes): total %.3f ms\n", T, n, tot / 1e3);
        for (int k = 0; names[k]; k++)
            fprintf(stderr, "  %-12s %7.1f us  %4.0f x %5.2f us\n", names[k], sum[k] / 15, cnt[k] / 15, sum[k] / cnt[k]);
        return 0;
    }
    if (prof) {   // per-group breakdown of one window of width QWEN4_TBENCH, without a graph
        int T = atoi(getenv("QWEN4_TBENCH"));
        for (int i = 0; i < 20; i++) { forward(m, T, 0, indexed); prof_collect(); }
        double tot = 0;
        for (int k = 0; k < NPROF && prof_name[k]; k++) tot += prof_ms[k];
        fprintf(stderr, "window T=%d (GPU time, events): total %.3f ms\n", T, tot / 20);
        for (int k = 0; k < NPROF && prof_name[k]; k++)
            fprintf(stderr, "  %-12s %7.1f us  %5.1f%%\n", prof_name[k], 1000 * prof_ms[k] / 20, 100 * prof_ms[k] / tot);
        return 0;
    }
    int Ts[] = {1, 2, 3, 4, 6, 8, 12, 16};
    for (int k = 0; k < 8; k++) {
        int T = Ts[k];
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeGlobal));
        forward(m, T, 0, indexed);
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 5; i++) CK(cudaGraphLaunch(ge, m->st));
        CK(cudaStreamSynchronize(m->st));
        double t = now();
        for (int i = 0; i < 50; i++) CK(cudaGraphLaunch(ge, m->st));
        CK(cudaStreamSynchronize(m->st));
        t = (now() - t) / 50;
        static double t1; if (T == 1) t1 = t;
        fprintf(stderr, "T=%2d  %.3f ms  %.2fx T=1  %.0f tok-slots/s\n", T, t * 1e3, t / t1, T / t);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }
    return 0;
}

// --dfeval START: offline DFlash2 acceptance (as dflash_ref.py). Teacher-force the sequence, then draft at every 3rd
// anchor from START on (or the positions of QWEN4_DF_ANCHORS), last first, and count the drafts that match
int dfeval(Model *m, const int *prompt, int np, int start) {
    if (np > DF_RING) { fprintf(stderr, "--dfeval: at most %d tokens (the draft K/V ring)\n", DF_RING); return 1; }
    int last;
    prefill(m, prompt, np, &last);
    int nacc = 0, hist[8] = {0}, cnt = 0;
    int *anc = malloc((size_t)m->max_ctx * 4), na = 0;   // anchors: QWEN4_DF_ANCHORS file (one position per line), else every 3rd
    FILE *af = getenv("QWEN4_DF_ANCHORS") ? fopen(getenv("QWEN4_DF_ANCHORS"), "r") : NULL;
    if (af) { while (na < m->max_ctx && fscanf(af, "%d%*[^\n]", &anc[na]) == 1) na++; fclose(af); }
    else for (int p = start; p + 8 <= np; p += 3) anc[na++] = p;
    for (int ai = na - 1; ai >= 0; ai--) {
        int p = anc[ai];
        if (p + 8 > np) continue;
        int dt[7];
        float dc[7];
        df_draft(m, prompt[p], p, dt, dc);
        int a = 0;
        while (a < 7 && dt[a] == prompt[p + 1 + a]) a++;
        nacc += a; hist[a]++; cnt++;
    }
    printf("%d anchors: accepted per pass %.2f; hist", cnt, (double)nacc / cnt);
    for (int i = 0; i < 8; i++) printf(" %d", hist[i]);
    printf("\n");
    return 0;
}

// --ppl: perplexity of the prompt under teacher forcing (windows of QWEN4_PPL_T rows, or QWEN4_PPL_PF=1: batched chunks)
int ppl(Model *m, const int *prompt, int np) {
    float *lg = malloc((size_t)MAXT * VOCAB * 4);
    double nll = 0;
    int n = 0;
    int W = getenv("QWEN4_PPL_T") ? atoi(getenv("QWEN4_PPL_T")) : MAXT;   // window size
    int batched = getenv("QWEN4_PPL_PF") && atoi(getenv("QWEN4_PPL_PF")) && pf_supported(m);
    if (batched) W = pf_chunk(m);
    for (int i = 0; i + 1 < np; i += W) {
        int T = np - 1 - i < W ? np - 1 - i : W;
        if (batched) pf_run(m, prompt + i, T);
        else step(m, prompt + i, T);
        for (int r = 0; r < T; r += MAXT) {   // logits of rows r .. r + nr - 1
            int nr = T - r < MAXT ? T - r : MAXT;
            if (batched) pf_logits(m, r, nr);
            CK(cudaMemcpyAsync(lg, m->logits + (size_t)(batched ? 0 : r) * VOCAB, (size_t)nr * VOCAB * 4, cudaMemcpyDeviceToHost, m->st));
            CK(cudaStreamSynchronize(m->st));
            for (int t = 0; t < nr; t++) {
                float *l = lg + (size_t)t * VOCAB, mx = -1e30f;
                for (int v = 0; v < VOCAB; v++) mx = l[v] > mx ? l[v] : mx;
                double z = 0;
                for (int v = 0; v < VOCAB; v++) z += exp(l[v] - mx);
                nll += log(z) + mx - l[prompt[i + r + t + 1]];
                n++;
            }
        }
    }
    printf("ppl %.4f over %d tokens\n", exp(nll / n), n);
    return 0;
}

// QWEN4_DF_STAMP: in-graph timeline of one draft block
void df_timeline(Model *m) {
    CK(cudaMalloc((void **)&stamp_dev, 4096 * 8));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    stamp_n = 0;
    CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeGlobal));
    df_block(m);
    stamp(m, "end");
    CK(cudaStreamEndCapture(m->st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    int n = stamp_n;
    unsigned long long *t = malloc(n * 8);
    const char *names[64] = {0};
    double sum[64] = {0}, cnt[64] = {0};
    for (int it = 0; it < 20; it++) {
        CK(cudaGraphLaunch(ge, m->st));
        CK(cudaStreamSynchronize(m->st));
        if (it < 5) continue;
        CK(cudaMemcpy(t, stamp_dev, n * 8, cudaMemcpyDeviceToHost));
        for (int i = 0; i + 1 < n; i++) {
            int k = 0;
            while (names[k] && strcmp(names[k], stamp_name[i])) k++;
            names[k] = stamp_name[i];
            sum[k] += (t[i + 1] - t[i]) * 1e-3;
            cnt[k] += 1;
        }
    }
    double tot = 0;
    for (int k = 0; names[k]; k++) tot += sum[k] / 15;
    fprintf(stderr, "draft block in-graph timeline (%d probes): total %.1f us\n", n, tot);
    for (int k = 0; names[k]; k++)
        fprintf(stderr, "  %-14s %7.1f us  %4.0f x %5.2f us\n", names[k], sum[k] / 15, cnt[k] / 15, sum[k] / cnt[k]);
}

// QWEN4_DF_BENCH: the draft graph alone, the draft attention's parts, and the draft block's groups (events, uncaptured)
void df_bench(Model *m) {
    CK(cudaStreamSynchronize(m->st));
    double tb = now();
    for (int i = 0; i < 100; i++) CK(cudaGraphLaunch(m->df->graph, m->st));
    CK(cudaStreamSynchronize(m->st));
    fprintf(stderr, "draft graph alone: %.3f ms\n", (now() - tb) * 10);
    for (int w = 1; w <= 2; w++) {
        Drafter *df = m->df;
        tb = now();
        for (int i = 0; i < 200; i++) k_df_attn_only(df->qkvb, 2560, df->Kc[0], df->Vc[0], df->dpos, df->part, w, m->st);
        CK(cudaStreamSynchronize(m->st));
        fprintf(stderr, "attention part %d alone: %.1f us\n", w, (now() - tb) * 5e3);
    }
    prof = 1;
    for (int i = 0; i < 10; i++) { df_block(m); prof_collect(); }
    double tot = 0;
    for (int k = 0; k < NPROF && prof_name[k]; k++) tot += prof_ms[k];
    for (int k = 0; k < NPROF && prof_name[k]; k++) fprintf(stderr, "  %-14s %7.1f us\n", prof_name[k], 100 * prof_ms[k]);
    fprintf(stderr, "  (events, uncaptured) total %.1f us\n", 100 * tot);
}
