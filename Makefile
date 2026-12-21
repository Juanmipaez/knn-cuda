# knn-cuda Makefile
# Usage: make [ARCH=sm_75] [CCBIN=/path/to/gcc]
ARCH  ?= sm_120
CCBIN ?=

NVCC     := nvcc
NVCCFLAGS = -O3 -arch=$(ARCH) $(if $(CCBIN),-ccbin $(CCBIN))
BUILD    := build

# Host C. -ffp-contract=off: no FMA fusing, so the CPU reference rounds exactly
# like the GPU kernels built with -fmad=false. Never add -ffast-math here.
CC      ?= gcc
CFLAGS   = -O3 -std=c11 -Wall -Wextra -ffp-contract=off
LDLIBS   = -lm

.PHONY: all test clean
all: $(BUILD)/hello $(BUILD)/knn_cpu $(BUILD)/knn_cuda_v0

$(BUILD)/hello: src/hello.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

# -fmad=false: no FMA fusing on the GPU, so v0/v1 labels match the CPU reference exactly.
$(BUILD)/io.o: src/io.c src/common.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/knn_cuda_v0: src/knn_cuda_v0.cu src/cuda_util.cuh src/common.h $(BUILD)/io.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -fmad=false src/knn_cuda_v0.cu $(BUILD)/io.o -o $@

$(BUILD)/knn_cpu: src/knn_cpu.c src/io.c src/common.h | $(BUILD)
	$(CC) $(CFLAGS) src/knn_cpu.c src/io.c -o $@ $(LDLIBS)

$(BUILD):
	mkdir -p $(BUILD)

test: all
	@echo "no tests yet (see M4)"

clean:
	rm -rf $(BUILD)
