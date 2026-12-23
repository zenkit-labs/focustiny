PYTHON ?= python3

CC_VER := $(shell $(CC) --version 2>/dev/null | head -n 1)
IS_CLANG := $(findstring clang,$(CC_VER))$(findstring Clang,$(CC_VER))
CFLAGS_COMMON = -std=c11 -O3 -DFOCUSTINY_STRICT_NO_FLOAT -Wall -Wextra -Ic_core
ifneq ($(IS_CLANG),)
  NO_VEC_FLAGS = -fno-vectorize -fno-slp-vectorize
else
  NO_VEC_FLAGS = -fno-tree-vectorize -fno-tree-slp-vectorize
endif
CFLAGS_SCALAR = $(CFLAGS_COMMON) $(NO_VEC_FLAGS)
CFLAGS_SIMD   = $(CFLAGS_COMMON)

BUILD_DIR = build

.PHONY: all clean audit-zero-fp bench test-vectors audit-er figures audit

all: $(BUILD_DIR)/pure_int_bench_scalar $(BUILD_DIR)/pure_int_bench_simd $(BUILD_DIR)/pure_int_vector_dump

clean:
	rm -rf $(BUILD_DIR)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/pure_int_core_scalar.o: c_core/pure_int_core.c c_core/pure_int_core.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_SCALAR) -c c_core/pure_int_core.c -o $@

$(BUILD_DIR)/pure_int_core_simd.o: c_core/pure_int_core.c c_core/pure_int_core.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_SIMD) -c c_core/pure_int_core.c -o $@

$(BUILD_DIR)/pure_int_bench_scalar: $(BUILD_DIR)/pure_int_core_scalar.o c_core/pure_int_bench.c
	$(CC) -std=c11 -O3 $(NO_VEC_FLAGS) -Ic_core $(BUILD_DIR)/pure_int_core_scalar.o c_core/pure_int_bench.c -lm -o $@

$(BUILD_DIR)/pure_int_bench_simd: $(BUILD_DIR)/pure_int_core_simd.o c_core/pure_int_bench.c
	$(CC) -std=c11 -O3 -Ic_core $(BUILD_DIR)/pure_int_core_simd.o c_core/pure_int_bench.c -lm -o $@

$(BUILD_DIR)/pure_int_vector_dump: $(BUILD_DIR)/pure_int_core_scalar.o c_core/pure_int_vector_dump.c
	$(CC) $(CFLAGS_SCALAR) $(BUILD_DIR)/pure_int_core_scalar.o c_core/pure_int_vector_dump.c -o $@

audit-zero-fp: $(BUILD_DIR)/pure_int_core_scalar.o $(BUILD_DIR)/pure_int_core_simd.o
	CC=$(CC) FOCUSTINY_LIVE_AUDIT_OUT=$(BUILD_DIR)/pure_int_live_audit.json $(PYTHON) scripts/verify_pure_int_runtime.py

test-vectors: $(BUILD_DIR)/pure_int_vector_dump
	$(PYTHON) scripts/verify_c_vs_python_vectors.py

audit-er:
	$(PYTHON) scripts/audit_wildlife_er_modes.py

figures:
	$(PYTHON) scripts/reproduce_figures.py

audit: audit-zero-fp test-vectors audit-er
	$(PYTHON) scripts/verify_repo_cleanliness.py
