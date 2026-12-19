// The logits llama.cpp computes for the last N positions of a prompt given as token ids, written like jade's
// GLIMMER_DUMP_LAST_OUT ([N][n_vocab] f32), so tools/glimmer_compare.py can put both engines next to the reference.
// Build against a llama.cpp checkout (docs/GLIMMER.md, "Validation"):
//   g++ -O2 -std=c++17 tools/glimmer_llama_logits.cpp -I$LL/include -I$LL/ggml/include -L$LL/build/bin -lllama \
//       -Wl,-rpath,$LL/build/bin -o /tmp/glimmer_llama_logits
//   glimmer_llama_logits MODEL.gguf IDS_FILE N OUT
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "llama.h"

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s MODEL.gguf IDS_FILE N OUT\n", argv[0]); return 1; }
    std::vector<llama_token> ids;
    {
        FILE *f = fopen(argv[2], "r");
        if (!f) { perror(argv[2]); return 1; }
        int v;
        while (fscanf(f, "%d", &v) == 1) { ids.push_back(v); fgetc(f); }
        fclose(f);
    }
    const int T = (int)ids.size(), N = atoi(argv[3]) < T ? atoi(argv[3]) : T;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (T + 255) / 256 * 256;
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = 1024;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    llama_batch b = llama_batch_init(T, 0, 1);
    for (int i = 0; i < T; i++) {
        b.token[i] = ids[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = i >= T - N;
    }
    b.n_tokens = T;
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE *f = fopen(argv[4], "wb");
    for (int i = T - N; i < T; i++) fwrite(llama_get_logits_ith(ctx, i), 4, nv, f);
    fclose(f);
    fprintf(stderr, "wrote %d x %d logits\n", N, nv);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
