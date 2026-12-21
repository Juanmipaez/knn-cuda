# knn-cuda Makefile
# Usage: make [ARCH=sm_75] [CCBIN=/path/to/gcc]
ARCH  ?= sm_120
CCBIN ?=

NVCC     := nvcc
NVCCFLAGS = -O3 -arch=$(ARCH) $(if $(CCBIN),-ccbin $(CCBIN))
BUILD    := build

.PHONY: all test clean
all: $(BUILD)/hello

$(BUILD)/hello: src/hello.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

test: all
	@echo "no tests yet (see M4)"

clean:
	rm -rf $(BUILD)
