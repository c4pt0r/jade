// GGUF v3 layout:
//   "GGUF" u32 version, u64 n_tensors, u64 n_kv
//   n_kv x (string key, u32 type, value)
//   n_tensors x (string name, u32 n_dims, u64 ne[n_dims], u32 type, u64 offset)
//   padding to general.alignment, then the tensor data
#include "gguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const int SCALAR_SIZE[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};   // by gguf value type

size_t ggml_row_bytes(int type, int64_t cols) {
    switch (type) {
    case GGML_F32: return cols * 4;
    case GGML_F16: case GGML_BF16: return cols * 2;
    case GGML_Q8_0: return cols / 32 * 34;
    case GGML_IQ4_NL: return cols / 32 * 18;
    case GGML_Q4_K: return cols / 256 * 144;
    case GGML_Q5_K: return cols / 256 * 176;
    case GGML_Q6_K: return cols / 256 * 210;
    }
    fprintf(stderr, "unsupported ggml type %d\n", type);
    exit(1);
}

// advance p past one value of the given type
static const uint8_t *skip_value(const uint8_t *p, int type) {
    if (type == 8) return p + 8 + *(const uint64_t *)p;
    if (type == 9) {
        int et = *(const uint32_t *)p;
        uint64_t n = *(const uint64_t *)(p + 4);
        p += 12;
        if (et == 8 || et == 9) {
            for (uint64_t i = 0; i < n; i++) p = skip_value(p, et);
            return p;
        }
        return p + n * SCALAR_SIZE[et];
    }
    return p + SCALAR_SIZE[type];
}

int gguf_open(GGUF *g, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    fstat(fd, &st);
    g->size = st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { perror("mmap"); return -1; }
    const uint8_t *p = g->map;
    if (memcmp(p, "GGUF", 4) || *(const uint32_t *)(p + 4) != 3) { fprintf(stderr, "%s: not GGUF v3\n", path); return -1; }
    g->n_tensors = (int)*(const uint64_t *)(p + 8);
    g->n_kv = (int)*(const uint64_t *)(p + 16);
    p += 24;
    g->keys = calloc(g->n_kv, sizeof *g->keys);
    g->vals = calloc(g->n_kv, sizeof *g->vals);
    int64_t align = 32;
    for (int i = 0; i < g->n_kv; i++) {
        uint64_t len = *(const uint64_t *)p;
        memcpy(g->keys[i], p + 8, len < 127 ? len : 127);
        p += 8 + len;
        GValue *v = &g->vals[i];
        v->type = *(const uint32_t *)p;
        p += 4;
        v->p = p;
        if (v->type == 9) {
            v->elem_type = *(const uint32_t *)p;
            v->n = *(const uint64_t *)(p + 4);
        }
        p = skip_value(p, v->type);
        if (!strcmp(g->keys[i], "general.alignment")) align = *(const uint32_t *)v->p;
    }
    g->tensors = calloc(g->n_tensors, sizeof *g->tensors);
    uint64_t *offs = calloc(g->n_tensors, sizeof *offs);
    for (int i = 0; i < g->n_tensors; i++) {
        GTensor *t = &g->tensors[i];
        uint64_t len = *(const uint64_t *)p;
        memcpy(t->name, p + 8, len < 95 ? len : 95);
        p += 8 + len;
        t->ndim = *(const uint32_t *)p;
        p += 4;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (int d = 0; d < t->ndim; d++, p += 8) t->ne[d] = *(const uint64_t *)(p);
        t->type = *(const uint32_t *)p;
        offs[i] = *(const uint64_t *)(p + 4);
        p += 12;
        t->nbytes = ggml_row_bytes(t->type, t->ne[0]) * t->ne[1] * t->ne[2] * t->ne[3];
    }
    size_t base = ((size_t)(p - (const uint8_t *)g->map) + align - 1) / align * align;
    for (int i = 0; i < g->n_tensors; i++) g->tensors[i].data = (const uint8_t *)g->map + base + offs[i];
    free(offs);
    return 0;
}

const GTensor *gguf_tensor(const GGUF *g, const char *name) {
    for (int i = 0; i < g->n_tensors; i++)
        if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}

static const GValue *find(const GGUF *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++)
        if (!strcmp(g->keys[i], key)) return &g->vals[i];
    return NULL;
}

static int64_t read_int(const uint8_t *p, int type) {
    switch (type) {
    case 0: return *(const uint8_t *)p;   case 1: return *(const int8_t *)p;
    case 2: return *(const uint16_t *)p;  case 3: return *(const int16_t *)p;
    case 4: return *(const uint32_t *)p;  case 5: return *(const int32_t *)p;
    case 7: return *(const uint8_t *)p;
    case 10: return (int64_t)*(const uint64_t *)p; case 11: return *(const int64_t *)p;
    }
    return 0;
}

int64_t gguf_int(const GGUF *g, const char *key, int64_t def) {
    const GValue *v = find(g, key);
    return v ? read_int(v->p, v->type) : def;
}

double gguf_float(const GGUF *g, const char *key, double def) {
    const GValue *v = find(g, key);
    if (!v) return def;
    if (v->type == 6) return *(const float *)v->p;
    if (v->type == 12) return *(const double *)v->p;
    return (double)read_int(v->p, v->type);
}

int64_t gguf_ints(const GGUF *g, const char *key, int64_t *out, int64_t max) {
    const GValue *v = find(g, key);
    if (!v || v->type != 9) return -1;
    const uint8_t *p = v->p + 12;
    for (uint64_t i = 0; i < v->n && (int64_t)i < max; i++) out[i] = read_int(p + i * SCALAR_SIZE[v->elem_type], v->elem_type);
    return (int64_t)v->n;
}

uint64_t gguf_str_at(const GGUF *g, const char *key, uint64_t i, const char **s) {
    const GValue *v = find(g, key);
    if (!v || v->type != 9 || v->elem_type != 8 || i >= v->n) return 0;
    const uint8_t *p = v->p + 12;
    for (uint64_t k = 0; k < i; k++) p += 8 + *(const uint64_t *)p;   // linear scan: callers cache the results
    *s = (const char *)p + 8;
    return *(const uint64_t *)p;
}

uint64_t gguf_str(const GGUF *g, const char *key, const char **s) {
    const GValue *v = find(g, key);
    if (!v || v->type != 8) return 0;
    *s = (const char *)v->p + 8;
    return *(const uint64_t *)v->p;
}
