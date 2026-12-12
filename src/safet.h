// safet.h - minimal reader for one .safetensors file (mmap; tensors looked up by name)
#pragma once
#include <stdint.h>

typedef struct {
    const uint8_t *base;   // start of the data section
    const char *json;      // header
    uint64_t json_len;
} SafeT;

int safet_open(SafeT *f, const char *path);
// pointer to the tensor's data, its dtype ("BF16", "F32", ...) in dtype[8] and up to 4 dims; NULL if missing
const void *safet_get(const SafeT *f, const char *name, char *dtype, int64_t *shape, int *ndim);
