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
CUDA_SM120_FLAGS := $(shell $(NVCC) --list-gpu-arch 2>/dev/null | grep -q compute_120 && echo "-gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120")
CUDA_HOST_CC120  := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -q '^12\.' && echo 120)
CUDA_ARCH_FLAGS  ?= -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 $(CUDA_SM120_FLAGS)
PTXAS_SM120_FLAGS := $(if $(or $(findstring 120,$(CUDA_ARCH_FLAGS)),$(and $(findstring native,$(CUDA_ARCH_FLAGS)),$(CUDA_HOST_CC120)),$(and $(findstring all,$(CUDA_ARCH_FLAGS)),$(CUDA_SM120_FLAGS))),-Xptxas -O0,)
NVCCFLAGS := -std=c++20 -O3 --expt-relaxed-constexpr $(CUDA_ARCH_FLAGS) $(PTXAS_SM120_FLAGS) $(INCLUDES)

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
    METAL_DYLIB_FLAGS := -shared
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
    src/physics/scar_deflate_sha256.c \
    src/physics/scar_physics_io.c \
    src/physics/scar_physics_dsp_synth.c \
    src/corpus/scar_corpus_ppmi.c

CUDA_SRCS := \
    src/cuda/e8_substrate.cu \
    src/cuda/frontend_f2_scouts.cu \
    src/cuda/cayley_mos_grouped.cu \
    src/cuda/scache_uscar_rrr.cu \
    src/cuda/uvv_titan_engine.cu \
    src/cuda/scar_scientific_cuda.cu

.PHONY: all c99 metal cuda test_c99 test_metal test_cuda clean

all: c99
ifeq ($(UNAME_S),Darwin)
all: metal
endif

$(BUILD):
	mkdir -p $(BUILD)

c99: $(BUILD)
	$(CC) $(CFLAGS_BASE) $(SHARED_LDFLAGS) $(C99_SRCS) -o $(BUILD)/libscar_codec.$(SHARED_EXT) $(HOST_LIBS)
	$(CC) $(CFLAGS_BASE) src/cli/scar_cli.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $(BUILD)/scar-cli $(HOST_LIBS)
	$(CC) $(CFLAGS_BASE) src/cli/scar_lean_main.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $(BUILD)/scar_lean_cpu $(HOST_LIBS)
	@if [ ! -f $(BUILD)/scar_lean_cuda ] && [ ! -f $(BUILD)/scar_lean_metal ]; then cp $(BUILD)/scar_lean_cpu $(BUILD)/scar_lean; fi
	$(CC) $(CFLAGS_BASE) tools/scar_expand_isometric.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $(BUILD)/scar_expand_isometric $(HOST_LIBS)
	$(CC) $(CFLAGS_BASE) tools/scar_physics_bench.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $(BUILD)/scar-physics-bench $(HOST_LIBS)
	$(CC) $(CFLAGS_BASE) tests/test_c99_phase0.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $(BUILD)/test_c99_phase0 $(HOST_LIBS)
	$(CC) $(CFLAGS_BASE) tests/test_scar_lean_native.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $(BUILD)/test_scar_lean_native $(HOST_LIBS)
ifneq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS_BASE) tests/test_scar_scientific_adversarial.c $(BUILD)/libscar_codec.$(SHARED_EXT) $(RPATH_FLAG) -o $(BUILD)/test_scar_scientific_adversarial $(HOST_LIBS)
endif

metal: c99
ifeq ($(UNAME_S),Darwin)
	@if xcrun -sdk macosx -f metal >/dev/null 2>&1; then \
		xcrun -sdk macosx metal -fno-fast-math $(INCLUDES) -c src/metal/scar_infer_shaders.metal -o $(BUILD)/scar.air && \
		xcrun -sdk macosx metallib $(BUILD)/scar.air -o $(BUILD)/scar.metallib; \
	else \
		rm -f $(BUILD)/scar.air $(BUILD)/scar.metallib; \
	fi
	$(CXX) $(CXXFLAGS_BASE) -fobjc-arc $(METAL_DYLIB_FLAGS) src/metal/scar_metal_infer.mm src/metal/scar_scientific_metal.mm $(BUILD)/libscar_codec.dylib -Wl,-rpath,@loader_path -framework Metal -framework Foundation -o $(BUILD)/libscar_metal_infer.dylib
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_METAL=1 src/cli/scar_lean_main.c $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib $(RPATH_FLAG) -framework Metal -framework Foundation -o $(BUILD)/scar_lean_metal $(HOST_LIBS)
	cp $(BUILD)/scar_lean_metal $(BUILD)/scar_lean
	$(CXX) $(CXXFLAGS_BASE) -fobjc-arc tests/test_metal_phase1.mm $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib -Wl,-rpath,@loader_path -framework Metal -framework Foundation -o $(BUILD)/test_metal_phase1
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_METAL=1 tests/test_scar_scientific_adversarial.c $(BUILD)/libscar_metal_infer.dylib $(BUILD)/libscar_codec.dylib $(RPATH_FLAG) -framework Metal -framework Foundation -o $(BUILD)/test_scar_scientific_adversarial $(HOST_LIBS)
endif

cuda: c99
	$(NVCC) $(NVCCFLAGS) --compiler-options '-fPIC' -shared $(CUDA_SRCS) -L$(BUILD) -lscar_codec -Xlinker -soname -Xlinker libscar_titan_cuda.so -Xlinker -rpath -Xlinker '$$ORIGIN' -o $(BUILD)/libscar_titan_cuda.so
	$(NVCC) $(NVCCFLAGS) src/cuda/scar_train_main.cu -L$(BUILD) -lscar_titan_cuda -lscar_codec -Xlinker -rpath -Xlinker '$$ORIGIN' -o $(BUILD)/scar_train
	$(CC) $(CFLAGS_BASE) -DSCAR_HAS_CUDA=1 src/cli/scar_lean_main.c -L$(BUILD) -lscar_titan_cuda -lscar_codec $(RPATH_FLAG) -o $(BUILD)/scar_lean_cuda $(HOST_LIBS)
	cp $(BUILD)/scar_lean_cuda $(BUILD)/scar_lean
	$(NVCC) $(NVCCFLAGS) tests/test_titan_cuda.cu -L$(BUILD) -lscar_titan_cuda -lscar_codec -Xlinker -rpath -Xlinker '$$ORIGIN' -o $(BUILD)/test_titan_cuda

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

test_cuda: cuda
	$(BUILD)/test_titan_cuda

clean:
	rm -rf $(BUILD)
