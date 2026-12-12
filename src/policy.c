// policy.c - what to verify each pass: the prompt-lookup drafter (a coding agent's output repeats its context: file
// contents, edits, tool arguments) and the policy that picks the window width from the drafters' proposals.
//
// Which drafter (serve and --drafter hybrid): a prompt-lookup match of 8+ tokens is verified as is (its length chosen
// by pol_lookup); otherwise the DFlash2 drafter proposes 7 tokens and pol_window chooses how many to verify.
#include <math.h>
#include <string.h>

#include "jade.h"

// Prompt-lookup drafter: the token history is indexed by trigram (hash chains, most recent first). The draft is the
// continuation of the earlier occurrence of the current last 3 tokens that agrees longest further back.
#define NG_HASH (1 << 20)
static uint32_t ng_hash(const int *t) { return ((uint32_t)t[0] * 2654435761u ^ (uint32_t)t[1] * 40503u ^ (uint32_t)t[2] * 2246822519u) & (NG_HASH - 1); }
void ng_init(Ngram *g, int cap) {   // empty, for up to cap tokens (the arrays are kept across calls)
    if (!g->tok) {
        g->cap = cap;
        g->tok = malloc((size_t)cap * 4); g->next = malloc((size_t)cap * 4); g->head = malloc(NG_HASH * 4);
    }
    g->n = 0;
    memset(g->head, 0xff, NG_HASH * 4);
}
void ng_push(Ngram *g, int t) {
    if (g->n >= g->cap) return;
    g->tok[g->n++] = t;
    if (g->n >= 3) {   // index the trigram that ends here, by its start position
        int q = g->n - 3;
        uint32_t h = ng_hash(g->tok + q);
        g->next[q] = g->head[h];
        g->head[h] = q;
    }
}
// up to kmax drafted tokens into out; *match = length of the agreeing context of the chosen occurrence
int ng_draft(const Ngram *g, int kmax, int *out, int *match) {
    *match = 0;
    int n = g->n;
    if (n < 4 || kmax <= 0) return 0;
    const int *s = g->tok + n - 3;
    int best = -1, bestL = 0, tries = 0;
    for (int q = g->head[ng_hash(s)]; q >= 0 && tries < 32; q = g->next[q], tries++) {
        if (q + 3 >= n || g->tok[q] != s[0] || g->tok[q + 1] != s[1] || g->tok[q + 2] != s[2]) continue;
        int L = 3;
        while (L < 64 && q - (L - 2) >= 0 && g->tok[q - (L - 2)] == g->tok[n - 3 - (L - 2)]) L++;
        if (L > bestL) { bestL = L; best = q; }
    }
    if (best < 0) return 0;
    int k = 0;
    for (int i = best + 3; i < n && k < kmax; i++) out[k++] = g->tok[i];
    *match = bestL;
    return k;
}

// Draft-window policy (choosing the window by expected tokens per millisecond, a technique also used by other
// engines). A window of t rows costs cost(t) ms = scale x base[t], base being the measured verify curve (spec-loop
// medians). By default the costs stay fixed: learning them from
// wall-clock time (QWEN4_POL_LEARN=1: the scale follows every pass fast, each size's base its own passes slowly) made
// the window choice, and through it the rounding, depend on timing. A drafter's stated confidence is calibrated online
// per bin (drafts accepted / tested, decayed), a prompt-lookup draft's chance per bucket of match length; both start
// afresh with every request. The window maximizes the expected tokens per ms, 1 + sum_i prod_{j<=i} p_j over
// cost(1 + i).
const float pol_edge[POL_BINS - 1] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
static const double pol_lprior[4] = {0.75, 0.88, 0.93, 0.96};
void pol_init(Policy *p) {
    static const double seed[POL_MAXT + 1] = {0, 2.82, 3.27, 3.64, 3.93, 4.35, 4.80, 5.10, 5.40, 6.25, 7.10, 7.90, 8.76, 9.10, 9.45, 9.80, 10.15};
    memset(p, 0, sizeof *p);
    for (int t = 0; t <= POL_MAXT; t++) p->base[t] = seed[t];
    p->scale = 1.0;
}
double pol_cost(const Policy *p, int t) { return p->scale * p->base[t < 1 ? 1 : t > POL_MAXT ? POL_MAXT : t]; }
static int pol_bin(float c) {
    int b = 0;
    while (b < POL_BINS - 1 && c >= pol_edge[b]) b++;
    return b;
}
static double pol_rate(const Policy *p, float c) {   // calibrated chance of a draft the drafter states c for
    static int raw = -1;
    if (raw < 0) raw = getenv("QWEN4_POL_RAW") != NULL;   // A/B: the stated confidence^1.5, uncalibrated
    if (raw) return powf(c, 1.5f);
    int b = pol_bin(c);
    double cc = c < 0 ? 0 : c > 1 ? 1 : c;
    return (p->c_ok[b] + 10.0 * cc) / (p->c_n[b] + 10.0);
}
static int pol_bucket(int match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }
static double pol_lrate(const Policy *p, int match) {
    int b = pol_bucket(match);
    return (p->l_ok[b] + 4.0 * pol_lprior[b]) / (p->l_ok[b] + p->l_bad[b] + 4.0);
}
// drafts to verify (window t - 1) for drafter confidences conf[0..n)
int pol_window(const Policy *p, const float *conf, int n) {
    double e = 1.0, all = 1.0, best = 1.0 / pol_cost(p, 1);
    int bt = 1;
    for (int t = 2; t <= n + 1 && t <= POL_MAXT; t++) {
        all *= pol_rate(p, conf[t - 2]);
        e += all;
        if (e / pol_cost(p, t) > best) { best = e / pol_cost(p, t); bt = t; }
    }
    return bt - 1;
}
// drafts to verify from a prompt-lookup proposal of n tokens with the given match length
int pol_lookup(const Policy *p, int n, int match) {
    double q = pol_lrate(p, match), e = 1.0, qi = 1.0, best = 1.0 / pol_cost(p, 1);
    int bt = 1;
    for (int k = 1; k <= n && k + 1 <= POL_MAXT; k++) {
        qi *= q;
        e += qi;
        if (e / pol_cost(p, k + 1) > best) { best = e / pol_cost(p, k + 1); bt = k + 1; }
    }
    return bt - 1;
}
// after a pass: a window of t rows took ms; `accepted` of its t - 1 drafts were taken (lookup: from a match of `match`)
void pol_observe(Policy *p, int t, double ms, int accepted, const float *conf, int lookup, int match) {
    // costs stay the seeded (measured) table: learning them from wall-clock time made the window choice, and so the
    // window-width-dependent rounding of the target's logits, differ between identical requests (greedy output did
    // not repeat); QWEN4_POL_LEARN=1 learns them anyway
    static int learn = -1;
    if (learn < 0) learn = getenv("QWEN4_POL_LEARN") != NULL;
    if (t >= 1 && t <= POL_MAXT && ms > 0 && learn) {
        p->scale += 0.2 * (ms / p->base[t] - p->scale);
        p->base[t] = 0.9 * p->base[t] + 0.1 * ms / p->scale;
    }
    if (lookup) {
        int b = pol_bucket(match);
        p->l_ok[b] = 0.97 * p->l_ok[b] + accepted;
        p->l_bad[b] = 0.97 * p->l_bad[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else if (conf) {   // drafts 0 .. accepted - 1 were taken, draft `accepted` (if verified) was not, later ones untested
        int tested = t - 1 < accepted + 1 ? t - 1 : accepted + 1;
        for (int i = 0; i < tested; i++) {
            int b = pol_bin(conf[i]);
            p->c_ok[b] = 0.98 * p->c_ok[b] + (i < accepted ? 1.0 : 0.0);
            p->c_n[b] = 0.98 * p->c_n[b] + 1.0;
        }
    }
}
