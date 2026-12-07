NVCC       ?= nvcc
SANITIZER  ?= compute-sanitizer
SM_ARCH    ?= sm_120
CUDA_FLAGS ?= -O3 -std=c++17 -arch=$(SM_ARCH) -lineinfo
LDFLAGS    ?= -lcuda -lcublas
BUILD_DIR  ?= build

BINS := $(BUILD_DIR)/zplane_bf16_gemv $(BUILD_DIR)/zplane_fp32_adamw $(BUILD_DIR)/test_bitexact

.PHONY: all test bench memcheck clean

all: $(BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/zplane_bf16_gemv: csrc/zplane_bf16_gemv.cu csrc/zplane_vmm.cuh | $(BUILD_DIR)
	$(NVCC) $(CUDA_FLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/zplane_fp32_adamw: csrc/zplane_fp32_adamw.cu csrc/zplane_vmm.cuh | $(BUILD_DIR)
	$(NVCC) $(CUDA_FLAGS) $< -o $@ -lcuda

$(BUILD_DIR)/test_bitexact: tests/test_bitexact.cu csrc/zplane_vmm.cuh csrc/zplane_bf16_gemv.cu csrc/zplane_fp32_adamw.cu | $(BUILD_DIR)
	$(NVCC) $(CUDA_FLAGS) $< -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/test_bitexact
	./$(BUILD_DIR)/test_bitexact

memcheck: $(BINS)
	$(SANITIZER) --tool memcheck --error-exitcode 1 ./$(BUILD_DIR)/test_bitexact
	$(SANITIZER) --tool memcheck --error-exitcode 1 ./$(BUILD_DIR)/zplane_bf16_gemv --verify-only
	$(SANITIZER) --tool memcheck --error-exitcode 1 ./$(BUILD_DIR)/zplane_fp32_adamw --verify-only

bench: $(BUILD_DIR)/zplane_bf16_gemv $(BUILD_DIR)/zplane_fp32_adamw
	./$(BUILD_DIR)/zplane_bf16_gemv
	./$(BUILD_DIR)/zplane_fp32_adamw

clean:
	rm -rf $(BUILD_DIR)
