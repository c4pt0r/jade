// Minimal GGUF reader: mmap the file, parse metadata and the tensor directory.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum {
    GGML_F32 = 0, GGML_F16 = 1, GGML_Q8_0 = 8, GGML_Q4_K = 12, GGML_Q5_K = 13,
    GGML_Q6_K = 14, GGML_IQ4_NL = 20, GGML_BF16 = 30,
};

typedef struct {
    char name[96];
    int type;           // ggml type id
    int ndim;
    int64_t ne[4];      // ggml order: ne[0] is the contiguous (innermost) dimension
    const uint8_t *data;
    size_t nbytes;
} GTensor;

typedef struct {
    int type;           // gguf value type
    const uint8_t *p;   // points at the raw value inside the mmap
    uint64_t n;         // array length (arrays only)
    int elem_type;      // array element type (arrays only)
} GValue;

typedef struct {
    void *map;
    size_t size;
    int n_kv, n_tensors;
    char (*keys)[128];
    GValue *vals;
    GTensor *tensors;
} GGUF;

int gguf_open(GGUF *g, const char *path);
const GTensor *gguf_tensor(const GGUF *g, const char *name);   // NULL if missing
int64_t gguf_int(const GGUF *g, const char *key, int64_t def);
double gguf_float(const GGUF *g, const char *key, double def);
// copy up to max integer elements of an array value; returns the array length (or -1)
int64_t gguf_ints(const GGUF *g, const char *key, int64_t *out, int64_t max);
// string array element i (not NUL-terminated): returns its length and sets *s
uint64_t gguf_str_at(const GGUF *g, const char *key, uint64_t i, const char **s);
// a string value (not NUL-terminated): returns its length and sets *s; 0 if missing
uint64_t gguf_str(const GGUF *g, const char *key, const char **s);
size_t ggml_row_bytes(int type, int64_t cols);
