# jade: build the engine binary ./jade (and the ./qwen4 compatibility symlink). Objects go to build/.
#   make            build
#   make clean      remove build/ and the binaries
#   make test       server unit tests (no GPU)
CUDA ?= /usr/local/cuda-13.4
NVCC = $(CUDA)/bin/nvcc
CC = gcc
CFLAGS = -O2 -Wall -std=gnu11 -fopenmp -I$(CUDA)/include
NVFLAGS = -O3 -arch=sm_120 -std=c++17 --use_fast_math -lineinfo
PYTHON ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

B = build
comma = ,
HOST = main model forward image prefill drafter policy serve prof tools glimmer glimmer_draft glimmer_serve
LIBS = gguf requant safet
CUDA_SRC = kernels prefill_kernels drafter_kernels glimmer_kernels glimmer_gemv glimmer_nv4 glimmer_pfattn
# the Glimmer kernels use sm_120a-only instructions (block-scaled FP4 mma, e2m1 / e4m3 conversions)
GL_CUDA = glimmer_kernels glimmer_gemv glimmer_nv4 glimmer_pfattn
OBJ = $(HOST:%=$(B)/%.o) $(LIBS:%=$(B)/%.o) $(CUDA_SRC:%=$(B)/%.o)

all: jade qwen4

jade: $(OBJ)
	$(NVCC) -o $@ $^ -lcudart -ldl -Xcompiler -fopenmp -Xlinker -rpath,$(CUDA)/lib64

qwen4: jade
	ln -sf jade qwen4

$(B):
	mkdir -p $(B)

$(HOST:%=$(B)/%.o): $(B)/%.o: src/%.c src/jade.h src/kernels.h src/gguf.h src/safet.h src/glimmer.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/gguf.o: src/gguf.c src/gguf.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/safet.o: src/safet.c src/safet.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/requant.o: src/requant.c src/requant.h src/gguf.h | $(B)
	$(CC) $(CFLAGS) -O3 -c $< -o $@
$(filter-out $(GL_CUDA:%=$(B)/%.o),$(CUDA_SRC:%=$(B)/%.o)): $(B)/%.o: src/%.cu src/kernels.h src/glimmer.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(GL_CUDA:%=$(B)/%.o): $(B)/%.o: src/%.cu src/kernels.h src/glimmer.h src/glimmer_nv4.cuh | $(B)
	$(NVCC) $(subst -arch=sm_120,-gencode arch=compute_120a$(comma)code=sm_120a,$(NVFLAGS)) -c $< -o $@

test:
	cd server && ../$(PYTHON) -m unittest discover -s tests

clean:
	rm -rf $(B) jade qwen4

.PHONY: all clean test
