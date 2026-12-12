// prof.c - instrumentation behind the P(name, stmt) macro (jade.h) and the clock. Everything here is off by default.
#include <string.h>
#include <time.h>

#include "jade.h"

// QWEN4_STAMP (with QWEN4_TBENCH=T): a timestamp kernel before every group inside the captured forward graph
unsigned long long *stamp_dev;
const char *stamp_name[4096];
int stamp_n;
void stamp(Model *m, const char *name) {
    if (!stamp_dev || stamp_n >= 4095) return;
    stamp_name[stamp_n] = name;
    k_stamp(stamp_dev, stamp_n++, m->st);
}
int sync_debug = -1;   // QWEN4_SYNC=1: synchronize and check after every group (find the kernel that faults)

// QWEN4_PROF=1: time every kernel group of a decode step with CUDA events (no graph), print a table at exit
int prof;
const char *prof_name[NPROF];
double prof_ms[NPROF];
static cudaEvent_t prof_ev[2 * 4096];
static int prof_slot[4096];
int prof_n;
void prof_mark(Model *m, const char *name, int begin) {
    if (!prof) return;
    if (begin) {
        int k = 0;
        while (k < NPROF && prof_name[k] && strcmp(prof_name[k], name)) k++;
        prof_name[k] = name;
        prof_slot[prof_n] = k;
    }
    if (!prof_ev[2 * prof_n + !begin]) cudaEventCreate(&prof_ev[2 * prof_n + !begin]);
    cudaEventRecord(prof_ev[2 * prof_n + !begin], m->st);
    if (!begin && prof_n < 4095) prof_n++;
}
// QWEN4_PROF=1: the batched prefill's groups (GPU time, events; with QWEN4_PF_LANES=1, else the lanes' times overlap)
void prof_prefill(int np) {
    double tot = 0;
    for (int k = 0; k < NPROF && prof_name[k]; k++) tot += prof_ms[k];
    fprintf(stderr, "prefill %d tok (GPU time, events): total %.1f ms\n", np, tot);
    for (int k = 0; k < NPROF && prof_name[k]; k++)
        fprintf(stderr, "  %-12s %8.2f ms  %5.1f%%\n", prof_name[k], prof_ms[k], 100 * prof_ms[k] / tot);
    memset(prof_ms, 0, sizeof prof_ms);
}
void prof_collect(void) {
    cudaDeviceSynchronize();
    for (int i = 0; i < prof_n; i++) {
        float ms;
        cudaEventElapsedTime(&ms, prof_ev[2 * i], prof_ev[2 * i + 1]);
        prof_ms[prof_slot[i]] += ms;
    }
    prof_n = 0;
}
// QWEN4_SKIP=name,name: leave those groups out (wrong results; for measuring a group's cost inside the graph)
const char *skip;
int skipped(const char *name) {
    if (!skip) return 0;
    size_t n = strlen(name);
    for (const char *p = strstr(skip, name); p; p = strstr(p + 1, name))
        if ((p == skip || p[-1] == ',') && (p[n] == 0 || p[n] == ',')) return 1;
    return 0;
}

double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
