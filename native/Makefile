# native/Makefile — Zero-Dependency AOT Build System (works with bare clang/nvcc without CMake)
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CC      ?= clang
CXX     ?= clang++
NVCC    ?= nvcc
BUILD   := build

INCLUDES := -Iinclude
CFLAGS_BASE := -std=c11 -O3 -fPIC -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror $(INCLUDES)
CXXFLAGS_BASE := -std=c++20 -O3 -fPIC -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror $(INCLUDES)
CUDA_NVCC_HAS_120 := $(shell $(NVCC) --list-gpu-arch 2>/dev/null | grep -q compute_120 && echo 120)
CUDA_HOST_CC120   := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -q '^12\.' && echo 120)
CUDA_SM120_FLAGS  := $(if $(and $(CUDA_HOST_CC120),$(CUDA_NVCC_HAS_120)),-gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120,)
CUDA_ARCH_FLAGS   ?= -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 $(CUDA_SM120_FLAGS)
# Phase 2b (9dc8068): splitting monolithic Stage-8A QKV bwd eliminated the CUDA 13.0 ptxas sm_120 -O3 R_odd->RZ bug
# (118/118 bare PASS + 0-hazard racecheck + 3.07x speedup on RTX PRO 6000 Blackwell). Override with PTXAS_SM120_FLAGS='-Xptxas -O0' only for debug.
PTXAS_SM120_FLAGS ?=
NVCCFLAGS := -std=c++20 -O3 --expt-relaxed-constexpr --fmad=false $(CUDA_ARCH_FLAGS) $(PTXAS_SM120_FLAGS) $(INCLUDES)

ifeq ($(UNAME_M),x86_64)
    CFLAGS_BASE += -mavx2 -mfma
endif

ifeq ($(UNAME_S),Darwin)
    SHARED_EXT := dylib
    SHARED_LDFLAGS := -dynamiclib -Wl,-install_name,@rpath/libscar_codec.dylib
    METAL_DYLIB_FLAGS := -dynamiclib -Wl,-install_name,@rpath/libscar_metal_infer.dylib
    RPATH_FLAG := -Wl,-rpath,@loader_path
    HOST_LIBS := -lm
else
    SHARED_EXT := so
    SHARED_LDFLAGS := -shared -Wl,-soname,libscar_codec.so
    RPATH_FLAG := -Wl,-rpath,'$$ORIGIN'
    HOST_LIBS := -lm -lpthread
endif

C99_SRCS := \
    src/c99/scar_codec_simd.c \
    src/c99/scar_operator_core.c \
    src/c99/scar_container.c \
    src/c99/scar_zarr3_codec.c \
    src/c99/scar_uscar_v2.c \
    src/c99/scar_engine_cpu.c \
    src/c99/scar_lean_cpu.c \
    src/c99/scar_scientific_2d.c \
    src/c99/scar_scientific_nd_zarr.c \
    src/c99/scar_scientific_scache_proj.c \
    src/c99/scar_qw4_containers.c \
    src/c99/scar_qw4_engine_cpu.c \
    src/c99/scar_qw4_agent.c \
    src/c99/scar_safetensors.c \
    src/physics/scar_deflate_sha256.c \
    src/physics/scar_physics_io.c \
    src/physics/scar_physics_dsp_synth.c \
    src/corpus/scar_corpus_ppmi.c

CUDA_SRCS := \
    src/cuda/scar_scientific_cuda.cu

QW4_CUDA_SRCS := \
    src/cuda/scar_qw4_cuda.cu

C99_HDRS   := $(wildcard include/*.h include/*.inc)
TEST_HDRS  := $(C99_HDRS) tests/scar_test_common.h tests/scar_qw4_test_fixture.h
METAL_HDRS := $(C99_HDRS) src/metal/scar_metal_loader.h
CUDA_HDRS  := $(C99_HDRS) src/cuda/scar_cuda_common.cuh

C99_TARGETS := \
    $(BUILD)/libscar_codec.$(SHARED_EXT) \
    $(BUILD)/scar-cli \
    $(BUILD)/scar_lean_cpu \
    $(BUILD)/scar_expand_isometric \
    $(BUILD)/scar-qw4-convert \
    $(BUILD)/test_c99_phase0 \
    $(BUILD)/test_scar_lean_native

ifeq ($(UNAME_S),Darwin)
    C99_TARGETS += $(BUILD)/scar-physics-bench_cpu $(BUILD)/scar-qw4-infer_cpu $(BUILD)/scar-qw4-serve_cpu $(BUILD)/test_scar_scientific_adversarial_cpu
    METAL_COMPILER := $(shell xcrun -sdk macosx metal --version >/dev/null 2>&1 && xcrun -sdk macosx -f metal 2>/dev/null)
    METAL_TARGETS := \
        $(if $(METAL_COMPILER),$(BUILD)/scar.metallib,) \
        $(BUILD)/libscar_metal_infer.dylib \
        $(BUILD)/scar_lean_metal \
        $(BUILD)/scar-physics-bench_metal \
        $(BUILD)/scar-qw4-infer_metal \
        $(BUILD)/scar-qw4-serve_metal \
        $(BUILD)/test_metal_phase1 \
        $(BUILD)/test_scar_scientific_adversarial_metal
else
    C99_TARGETS += $(BUILD)/scar-physics-bench $(BUILD)/scar-qw4-infer $(BUILD)/scar-qw4-serve $(BUILD)/test_scar_scientific_adversarial
    METAL_TARGETS :=
endif

CUDA_TARGETS := \
    $(BUILD)/libscar_scientific_cuda.so

QW4_CUDA_TARGETS := \
    $(BUILD)/libscar_qw4_cuda.so \
    $(BUILD)/scar-qw4-infer_cuda \
    $(BUILD)/scar-qw4-serve_cuda \
    $(BUILD)/test_qw4_cuda

# Atomic fresh-inode executable installation (prevents XNU arm64 SIGKILL / Linux ETXTBSY)
INSTALL_BIN_ATOMIC = if ! cmp -s $(1) $(2) 2>/dev/null; then cp -p $(1) $(2).tmp.$$$$ && mv -f $(2).tmp.$$$$ $(2); fi

.PHONY: all c99 metal cuda qw4-cuda test_c99 test_metal test_cuda test_qw4_cuda clean

ifeq ($(UNAME_S),Darwin)
all: metal
else
all: c99
endif

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libscar_codec.$(SHARED_EXT): $(C99_SRCS) $(C99_HDRS) | $(BUILD)
	$(CC) $(CFLAGS_BASE) $(SHARED_LDFLAGS) $(C99_SRCS) -o $@ $(HOST_LIBS)

$(BUILD)/scar-cli: src/cli/scar_cli.c $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) src/cli/scar_cli.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar_lean_cpu: src/cli/scar_lean_main.c $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) src/cli/scar_lean_main.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar_expand_isometric: tools/scar_expand_isometric.c $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_expand_isometric.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-convert: tools/scar_qw4_convert.c $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_qw4_convert.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_c99_phase0: tests/test_c99_phase0.c $(TEST_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tests/test_c99_phase0.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_scar_lean_native: tests/test_scar_lean_native.c $(TEST_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tests/test_scar_lean_native.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

ifeq ($(UNAME_S),Darwin)
$(BUILD)/scar-physics-bench_cpu: tools/scar_physics_bench.c $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_physics_bench.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-infer_cpu: tools/scar_qw4_infer.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_qw4_infer.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-serve_cpu: tools/scar_qw4_serve.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_qw4_serve.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_scar_scientific_adversarial_cpu: tests/test_scar_scientific_adversarial.c $(TEST_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tests/test_scar_scientific_adversarial.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)
else
$(BUILD)/scar-physics-bench: tools/scar_physics_bench.c $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_physics_bench.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-infer: tools/scar_qw4_infer.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_qw4_infer.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-serve: tools/scar_qw4_serve.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tools/scar_qw4_serve.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_scar_scientific_adversarial: tests/test_scar_scientific_adversarial.c $(TEST_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) tests/test_scar_scientific_adversarial.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)
endif

c99: $(C99_TARGETS)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_cpu,$(BUILD)/scar_lean)
ifeq ($(UNAME_S),Darwin)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-physics-bench_cpu,$(BUILD)/scar-physics-bench)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-infer_cpu,$(BUILD)/scar-qw4-infer)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-serve_cpu,$(BUILD)/scar-qw4-serve)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/test_scar_scientific_adversarial_cpu,$(BUILD)/test_scar_scientific_adversarial)
endif

ifeq ($(UNAME_S),Darwin)
$(BUILD)/scar.metallib: src/metal/scar_infer_shaders.metal $(C99_HDRS) | $(BUILD)
	xcrun -sdk macosx metal -fno-fast-math $(INCLUDES) -c src/metal/scar_infer_shaders.metal -o $(BUILD)/scar.air
	xcrun -sdk macosx metallib $(BUILD)/scar.air -o $@

$(BUILD)/libscar_metal_infer.dylib: src/metal/scar_metal_infer.mm src/metal/scar_scientific_metal.mm src/metal/scar_qw4_metal.mm $(METAL_HDRS) $(BUILD)/libscar_codec.dylib $(if $(METAL_COMPILER),$(BUILD)/scar.metallib,) | $(BUILD)
	$(CXX) $(CXXFLAGS_BASE) -fobjc-arc $(METAL_DYLIB_FLAGS) src/metal/scar_metal_infer.mm src/metal/scar_scientific_metal.mm src/metal/scar_qw4_metal.mm $(BUILD)/libscar_codec.dylib -Wl,-rpath,@loader_path -framework Metal -framework Foundation -o $@

$(BUILD)/scar_lean_metal: src/cli/scar_lean_main.c $(C99_HDRS) $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_METAL=1 src/cli/scar_lean_main.c $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib $(RPATH_FLAG) -framework Metal -framework Foundation -o $@ $(HOST_LIBS)

$(BUILD)/test_metal_phase1: tests/test_metal_phase1.mm $(TEST_HDRS) $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib | $(BUILD)
	$(CXX) $(CXXFLAGS_BASE) -fobjc-arc tests/test_metal_phase1.mm $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib -Wl,-rpath,@loader_path -framework Metal -framework Foundation -o $@

$(BUILD)/scar-physics-bench_metal: tools/scar_physics_bench.c $(C99_HDRS) $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_METAL=1 tools/scar_physics_bench.c $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib $(RPATH_FLAG) -framework Metal -framework Foundation -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-infer_metal: tools/scar_qw4_infer.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_METAL=1 tools/scar_qw4_infer.c $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib $(RPATH_FLAG) -framework Metal -framework Foundation -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-serve_metal: tools/scar_qw4_serve.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_METAL=1 tools/scar_qw4_serve.c $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib $(RPATH_FLAG) -framework Metal -framework Foundation -o $@ $(HOST_LIBS)

$(BUILD)/test_scar_scientific_adversarial_metal: tests/test_scar_scientific_adversarial.c $(TEST_HDRS) $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_METAL=1 tests/test_scar_scientific_adversarial.c $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib $(RPATH_FLAG) -framework Metal -framework Foundation -o $@ $(HOST_LIBS)
endif

metal: $(C99_TARGETS) $(METAL_TARGETS)
ifeq ($(UNAME_S),Darwin)
ifeq ($(METAL_COMPILER),)
	@rm -f $(BUILD)/scar.air $(BUILD)/scar.metallib
endif
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_metal,$(BUILD)/scar_lean)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-physics-bench_metal,$(BUILD)/scar-physics-bench)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-infer_metal,$(BUILD)/scar-qw4-infer)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-serve_metal,$(BUILD)/scar-qw4-serve)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/test_scar_scientific_adversarial_metal,$(BUILD)/test_scar_scientific_adversarial)
endif

$(BUILD)/libscar_scientific_cuda.so: $(CUDA_SRCS) $(CUDA_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) --compiler-options '-fPIC -ffp-contract=off' -shared $(CUDA_SRCS) -L$(BUILD) -lscar_codec -Xlinker -soname -Xlinker libscar_scientific_cuda.so -Xlinker -rpath -Xlinker '$$ORIGIN' -o $@

$(BUILD)/libscar_qw4_cuda.so: $(QW4_CUDA_SRCS) $(CUDA_HDRS) $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) --compiler-options '-fPIC -ffp-contract=off' -shared $(QW4_CUDA_SRCS) -L$(BUILD) -lscar_codec -Xlinker -soname -Xlinker libscar_qw4_cuda.so -Xlinker -rpath -Xlinker '$$ORIGIN' -o $@

$(BUILD)/scar-qw4-infer_cuda: tools/scar_qw4_infer.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_qw4_cuda.so $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_CUDA=1 tools/scar_qw4_infer.c $(BUILD)/libscar_qw4_cuda.so $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-serve_cuda: tools/scar_qw4_serve.c tools/scar_qw4_tool_common.h $(C99_HDRS) $(BUILD)/libscar_qw4_cuda.so $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_CUDA=1 tools/scar_qw4_serve.c $(BUILD)/libscar_qw4_cuda.so $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_qw4_cuda: tests/test_qw4_cuda.c $(TEST_HDRS) $(BUILD)/libscar_qw4_cuda.so $(BUILD)/libscar_codec.$(SHARED_EXT) | $(BUILD)
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_CUDA=1 tests/test_qw4_cuda.c $(BUILD)/libscar_qw4_cuda.so $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

qw4-cuda: $(BUILD)/libscar_codec.$(SHARED_EXT) $(QW4_CUDA_TARGETS)

cuda: $(C99_TARGETS) $(CUDA_TARGETS) $(QW4_CUDA_TARGETS)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_cpu,$(BUILD)/scar_lean)

ifeq ($(UNAME_S),Darwin)
test_c99: all
else
test_c99: c99
endif
	$(BUILD)/test_c99_phase0
	$(BUILD)/test_scar_lean_native
ifeq ($(UNAME_S),Darwin)
	/usr/bin/lockf -k /tmp/scar_mps_gpu.lock $(BUILD)/test_scar_scientific_adversarial
else
	$(BUILD)/test_scar_scientific_adversarial
endif

test_metal: metal
	/usr/bin/lockf -k /tmp/scar_mps_gpu.lock $(BUILD)/test_metal_phase1
	/usr/bin/lockf -k /tmp/scar_mps_gpu.lock $(BUILD)/test_scar_scientific_adversarial

test_qw4_cuda: qw4-cuda
	SCAR_TEST_BIN_DIR=$(BUILD) $(BUILD)/test_qw4_cuda
	$(BUILD)/scar-qw4-infer_cuda --self-test
	$(BUILD)/scar-qw4-serve_cuda --self-test

test_cuda: cuda test_qw4_cuda
	@echo "[INFO] Verified libscar_scientific_cuda.so + libscar_qw4_cuda.so (Open-Core CUDA)."

clean:
	rm -rf $(BUILD)
