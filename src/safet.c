// safet.c - see safet.h. The header is JSON: {"name": {"dtype": "BF16", "shape": [..], "data_offsets": [a, b]}, ...}
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "safet.h"

int safet_open(SafeT *f, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    fstat(fd, &st);
    const uint8_t *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return -1;
    memcpy(&f->json_len, p, 8);
    f->json = (const char *)p + 8;
    f->base = p + 8 + f->json_len;
    return 0;
}

const void *safet_get(const SafeT *f, const char *name, char *dtype, int64_t *shape, int *ndim) {
    char key[256];
    snprintf(key, sizeof key, "\"%s\":", name);
    const char *e = f->json + f->json_len, *k = f->json;
    for (;;) {   // match the key exactly (names may be prefixes of others)
        k = strstr(k, key);
        if (!k || k >= e) return NULL;
        if (k[-1] == '{' || k[-1] == ',' || k[-1] == ' ') break;
        k++;
    }
    const char *d = strstr(k, "\"dtype\":"), *s = strstr(k, "\"shape\":"), *o = strstr(k, "\"data_offsets\":");
    sscanf(strchr(d + 8, '"') + 1, "%7[^\"]", dtype);
    *ndim = 0;
    for (const char *q = strchr(s, '[') + 1; *q != ']' && *ndim < 4;) {
        shape[(*ndim)++] = strtoll(q, (char **)&q, 10);
        while (*q == ',' || *q == ' ') q++;
    }
    long long a = strtoll(strchr(o, '[') + 1, NULL, 10);
    return f->base + a;
}
