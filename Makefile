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

# Python for the tests: the project venv if it exists (needs numpy; check_sklearn also needs scikit-learn).
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: all cpu test test-sklearn clean
all: $(BUILD)/hello $(BUILD)/knn_cpu $(BUILD)/knn_omp $(BUILD)/knn_cuda_v0 $(BUILD)/knn_cuda_v1 $(BUILD)/knn_cuda_v2

# CPU-only targets (no CUDA needed): what CI builds and tests on a plain runner.
cpu: $(BUILD)/knn_cpu $(BUILD)/knn_omp

$(BUILD)/hello: src/hello.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

# -fmad=false: no FMA fusing on the GPU, so v0/v1 labels match the CPU reference exactly.
$(BUILD)/io.o: src/io.c src/common.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/knn_cuda_v0: src/knn_cuda_v0.cu src/cuda_util.cuh src/common.h $(BUILD)/io.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -fmad=false src/knn_cuda_v0.cu $(BUILD)/io.o -o $@

$(BUILD)/knn_cuda_v1: src/knn_cuda_v1.cu src/cuda_util.cuh src/common.h $(BUILD)/io.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -fmad=false src/knn_cuda_v1.cu $(BUILD)/io.o -o $@

# v2 keeps FMA on (faster; the GEMM changes the rounding anyway, mismatches are analysed, not forbidden).
$(BUILD)/knn_cuda_v2: src/knn_cuda_v2.cu src/cuda_util.cuh src/common.h $(BUILD)/io.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) src/knn_cuda_v2.cu $(BUILD)/io.o -lcublas -o $@

$(BUILD)/knn_cpu: src/knn_cpu.c src/io.c src/common.h | $(BUILD)
	$(CC) $(CFLAGS) src/knn_cpu.c src/io.c -o $@ $(LDLIBS)

# OpenMP baseline: -march=native as the roadmap asks; -ffp-contract=off (in CFLAGS) keeps
# the float rounding identical to knn_cpu, so labels still match bit for bit.
$(BUILD)/knn_omp: src/knn_omp.c src/io.c src/common.h | $(BUILD)
	$(CC) $(CFLAGS) -march=native -fopenmp src/knn_omp.c src/io.c -o $@ $(LDLIBS)

$(BUILD):
	mkdir -p $(BUILD)

# Tiny hand-checked cases: CPU reference, CUDA v0 and a NumPy oracle must all agree.
test: all
	$(PYTHON) tests/run_tests.py --build $(BUILD)

# Slower cross-check against scikit-learn on data/20k_20k_s77 (needs results/labels/cpu_*.bin).
test-sklearn: all
	$(PYTHON) tests/check_sklearn.py

clean:
	rm -rf $(BUILD)
