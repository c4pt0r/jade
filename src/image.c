// image.c - image input for the serve path. The vision tower runs in the Python server (server/vision.py, on the
// second GPU); the engine receives its output rows and splices them into the prompt.
#include <string.h>

#include "jade.h"

// ---------------------------------------------------------------------------------------------------------------
// Image input. The frontend runs the vision tower and sends its rows in a file (docs/serve-protocol.md): per image the
// merged grid (gh, gw), then all rows, bf16 [rows][2048], in prompt order. Image k is the k-th run of IMG_TOKEN in the
// prompt and has gh * gw cells; the runs' rows are written over the token embeddings at prefill.
// ---------------------------------------------------------------------------------------------------------------
void img_inject(Model *m, float *h, int p0, int T) {   // the window's cells p0 .. p0 + T - 1
    Img *I = &m->img;
    for (int k = 0; k < I->n; k++) {
        int lo = I->start[k] > p0 ? I->start[k] : p0, end = I->start[k] + I->gh[k] * I->gw[k];
        int hi = end < p0 + T ? end : p0 + T;
        if (lo < hi)
            P("embed", k_img_embed(I->emb_dev + (I->off[k] + lo - I->start[k]) * HIDDEN, h + (size_t)(lo - p0) * HIDDEN * HC, hi - lo, m->st));
    }
}
// read the rows file for prompt ids[0..n); 0, or -1 with *err set (m->img.n is 0 then)
int img_load(Model *m, const char *path, const int *ids, int n, const char **err) {
    Img *I = &m->img;
    I->n = 0;
    FILE *f = fopen(path, "rb");
    if (!f) { *err = "cannot open the image file"; return -1; }
    char magic[8];
    uint32_t hd[2];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "MLIMG1\0\0", 8) || fread(hd, 4, 2, f) != 2 || hd[1] != HIDDEN || hd[0] == 0 ||
        hd[0] > IMG_MAX) {
        fclose(f);
        *err = "bad image file header";
        return -1;
    }
    int nimg = hd[0], at = 0;
    size_t rows = 0;
    for (int k = 0; k < nimg; k++) {
        uint32_t g[2];
        if (fread(g, 4, 2, f) != 2 || g[0] == 0 || g[1] == 0 || (size_t)g[0] * g[1] > (size_t)m->max_ctx) { fclose(f); *err = "bad image grid"; return -1; }
        while (at < n && ids[at] != IMG_TOKEN) at++;   // the image's run of pad tokens
        int len = 0;
        while (at + len < n && ids[at + len] == IMG_TOKEN) len++;
        if (len == 0) { fclose(f); *err = "the prompt has fewer image runs than the image file"; return -1; }
        if ((size_t)len != (size_t)g[0] * g[1]) { fclose(f); *err = "an image run's length differs from its grid"; return -1; }
        I->start[k] = at;
        I->gh[k] = g[0];
        I->gw[k] = g[1];
        I->off[k] = rows;
        rows += len;
        at += len;
    }
    while (at < n && ids[at] != IMG_TOKEN) at++;
    if (at < n) { fclose(f); *err = "the prompt has more image runs than the image file"; return -1; }
    if (rows > I->cap) {
        if (I->emb) CK(cudaFreeHost(I->emb));
        I->cap = rows + rows / 2;
        CK(cudaHostAlloc((void **)&I->emb, I->cap * HIDDEN * 2, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void **)&I->emb_dev, I->emb, 0));
    }
    size_t got = fread(I->emb, (size_t)HIDDEN * 2, rows, f);
    fclose(f);
    if (got != rows) { *err = "the image file is short"; return -1; }
    for (int k = 0; k < nimg; k++) {   // FNV-1a over the grid and the rows
        uint64_t h = 1469598103934665603ull ^ ((uint64_t)I->gh[k] << 32 | (uint64_t)I->gw[k]);
        const uint64_t *w = (const uint64_t *)(I->emb + I->off[k] * HIDDEN);
        for (size_t i = 0, nw = (size_t)I->gh[k] * I->gw[k] * HIDDEN / 4; i < nw; i++) h = (h ^ w[i]) * 1099511628211ull;
        I->hash[k] = h;
    }
    I->n = nimg;
    return 0;
}
// M-RoPE (HF get_rope_index): a text cell at position p is (p, p, p); image row j of a gh x gw grid that starts at
// position p is (p, p + j / gw, p + j % gw), and the text after it continues at p + max(gh, gw). Rotary frequency i
// (of 32) turns by the t, h or w position as i % 3 is 0, 1 or 2 (mrope_section [11, 11, 10], interleaved). The kernels
// read the table by cell, so from the first image on its rows are rebuilt for the prompt's images (m->img), from the
// plain table: frequency i of a row is that of the plain row of the position its component names. Text-only prompts
// read the plain table; rows change only when the image runs differ from those the table was built for.
void img_rope(Model *m) {
    Img *I = &m->img;
    int k = 0;
    while (k < I->n && k < I->tn && I->start[k] == I->tstart[k] && I->gh[k] == I->tgh[k] && I->gw[k] == I->tgw[k]) k++;
    if (k == I->n && k == I->tn) return;
    int d = k < I->n ? I->start[k] : m->max_ctx;   // the first cell whose row changes
    if (k < I->tn && I->tstart[k] < d) d = I->tstart[k];
    int delta = 0;   // position - cell, up to cell d
    for (int j = 0; j < k; j++) delta += (I->gh[j] > I->gw[j] ? I->gh[j] : I->gw[j]) - I->gh[j] * I->gw[j];
    size_t need = 0;
    for (int j = k; j < I->n; j++) need += (size_t)I->gh[j] * I->gw[j];
    if (need > I->stage_cap) {
        if (I->stage) CK(cudaFreeHost(I->stage));
        I->stage_cap = need;
        CK(cudaHostAlloc((void **)&I->stage, need * ROPE_DIM * 4, cudaHostAllocDefault));
    }
    float *st = I->stage;
    int c = d;
    for (int j = k; j <= I->n; j++) {
        int s = j < I->n ? I->start[j] : m->max_ctx;
        if (s > c)   // text cells c .. s - 1: plain rows, shifted
            CK(cudaMemcpyAsync(m->rope + (size_t)c * ROPE_DIM, m->rope_host + (size_t)(c + delta) * ROPE_DIM, (size_t)(s - c) * ROPE_DIM * 4,
                               cudaMemcpyHostToDevice, m->st));
        if (j == I->n) break;
        int p = s + delta, rows = I->gh[j] * I->gw[j];
        for (int r = 0; r < rows; r++) {
            int ps[3] = {p, p + r / I->gw[j], p + r % I->gw[j]};
            float *o = st + (size_t)r * ROPE_DIM;
            for (int i = 0; i < ROPE_DIM / 2; i++) {
                const float *src = m->rope_host + (size_t)ps[i % 3] * ROPE_DIM;
                o[i] = src[i];
                o[ROPE_DIM / 2 + i] = src[ROPE_DIM / 2 + i];
            }
        }
        CK(cudaMemcpyAsync(m->rope + (size_t)s * ROPE_DIM, st, (size_t)rows * ROPE_DIM * 4, cudaMemcpyHostToDevice, m->st));
        st += (size_t)rows * ROPE_DIM;
        delta += (I->gh[j] > I->gw[j] ? I->gh[j] : I->gw[j]) - rows;
        c = s + rows;
    }
    CK(cudaStreamSynchronize(m->st));   // the staging rows are reused by the next call
    I->tn = I->n;
    memcpy(I->tstart, I->start, sizeof I->start);
    memcpy(I->tgh, I->gh, sizeof I->gh);
    memcpy(I->tgw, I->gw, sizeof I->gw);
}
