# native/Makefile — Zero-Dependency Modular AOT Build System (Phase 2 Wave 2B Physical DAG)
# Strictly Acyclic Library & Compile-Time Header DAG:
#   libscar_core  (INC_CORE, 0 libscar_* deps)
#     ├─> libscar_codec  (INC_CODEC; deps: core)   ──> libscar_codec_metal + scar_codec.metallib
#     │     └─> libscar_qw4 (INC_POC; deps: core, codec) ──> libscar_qw4_metal + scar_qw4.metallib
#     │           └─> scar_qw4_agent.o (src/ai/poc/serve — OUT of all shared libs!)
#     └─> libscar_titan  (INC_TITAN; deps: core)   ──> libscar_titan_metal + scar_titan.metallib
#
# Directory-scoped pattern rules enforce compile-time -I isolation even on GNU Make 3.81 (macOS).
# Independent domain targets: make core | codec | titan | poc | c99 | metal | cuda | qw4-cuda | check_dag

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CC             ?= clang
CXX            ?= clang++
NVCC           ?= nvcc
BUILD          ?= build
SANITIZE       ?= 0
SCAR_ENABLE_V1 ?= 0

ifneq ($(SANITIZE),0)
ifneq ($(SANITIZE),1)
$(error SANITIZE must be 0 or 1 (got '$(SANITIZE)'))
endif
endif
ifneq ($(SCAR_ENABLE_V1),0)
ifneq ($(SCAR_ENABLE_V1),1)
$(error SCAR_ENABLE_V1 must be 0 or 1 (got '$(SCAR_ENABLE_V1)'))
endif
endif

# Strict Compile-Time Header DAG Include Sets (Zero Upward/Cross-Domain Include Leakage)
INC_CORE  := -Iinclude/core
INC_CODEC := $(INC_CORE) -Iinclude/codec
INC_TITAN := $(INC_CORE) -Iinclude/ai/titan
INC_POC   := $(INC_CODEC) -Iinclude/ai/poc
INC_CLI   := $(INC_CODEC) -Iinclude/ai/titan
INC_ALL   := $(INC_POC) -Iinclude/ai/titan

ifeq ($(SANITIZE),1)
    CFLAGS_BASE       := -std=c11 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=address,undefined,alignment -fno-sanitize-recover=all -ffp-contract=off -DSCAR_ENABLE_V1=$(SCAR_ENABLE_V1) -Wall -Wextra -Wno-unused-parameter -Werror
    CXXFLAGS_BASE     := -std=c++20 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=address,undefined,alignment -fno-sanitize-recover=all -ffp-contract=off -DSCAR_ENABLE_V1=$(SCAR_ENABLE_V1) -Wall -Wextra -Wno-unused-parameter -Werror
    SAN_LINK_FLAGS    := -fsanitize=address,undefined,alignment -fno-sanitize-recover=all
else
    CFLAGS_BASE       := -std=c11 -O3 -fPIC -ffp-contract=off -DSCAR_ENABLE_V1=$(SCAR_ENABLE_V1) -Wall -Wextra -Wno-unused-parameter -Werror
    CXXFLAGS_BASE     := -std=c++20 -O3 -fPIC -ffp-contract=off -DSCAR_ENABLE_V1=$(SCAR_ENABLE_V1) -Wall -Wextra -Wno-unused-parameter -Werror
    SAN_LINK_FLAGS    :=
    ifeq ($(UNAME_M),x86_64)
        CFLAGS_BASE += -mavx2 -mfma
    endif
endif

CUDA_NVCC_HAS_120 := $(shell $(NVCC) --list-gpu-arch 2>/dev/null | grep -q compute_120 && echo 120)
CUDA_HOST_CC120   := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -q '^12\.' && echo 120)
ifneq ($(and $(CUDA_HOST_CC120),$(CUDA_NVCC_HAS_120)),)
    CUDA_SM120_FLAGS := -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120
else
    CUDA_SM120_FLAGS :=
endif
CUDA_ARCH_FLAGS   ?= -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 $(CUDA_SM120_FLAGS)
# Phase 2b (9dc8068): splitting monolithic Stage-8A QKV bwd eliminated the CUDA 13.0 ptxas sm_120 -O3 R_odd->RZ bug
# (118/118 bare PASS + 0-hazard racecheck + 3.07x speedup on RTX PRO 6000 Blackwell). Override with PTXAS_SM120_FLAGS='-Xptxas -O0' only for debug.
PTXAS_SM120_FLAGS ?=
NVCCFLAGS := -std=c++20 -O3 --expt-relaxed-constexpr --fmad=false -DSCAR_ENABLE_V1=$(SCAR_ENABLE_V1) $(CUDA_ARCH_FLAGS) $(PTXAS_SM120_FLAGS) -Isrc/core/cuda

ifeq ($(UNAME_S),Darwin)
    SHARED_EXT       := dylib
    SHARED_LDFLAGS    = -dynamiclib -Wl,-install_name,@rpath/$(@F) $(SAN_LINK_FLAGS)
    RPATH_FLAG       := -Wl,-rpath,@loader_path
    HOST_LIBS        := -lm
    METAL_FRAMEWORKS := -framework Metal -framework Foundation
else
    SHARED_EXT       := so
    SHARED_LDFLAGS    = -shared -Wl,-soname,$(@F) $(SAN_LINK_FLAGS)
    RPATH_FLAG       := -Wl,-rpath,'$$ORIGIN'
    HOST_LIBS        := -lm -lpthread
    METAL_FRAMEWORKS :=
endif

# =============================================================================
# 1. Domain-Partitioned Translation Units (Physical Acyclic DAG)
# =============================================================================
CORE_SRCS := \
    src/core/cpu/scar_codec_simd.c \
    src/core/cpu/scar_operator_core.c \
    src/core/cpu/scar_container.c \
    src/core/cpu/scar_uscar_v2.c

CODEC_SRCS := \
    src/codec/cpu/scar_v6_codec.c \
    src/codec/cpu/scar_zarr3_codec.c \
    src/codec/cpu/scar_scientific_2d.c \
    src/codec/cpu/scar_scientific_nd_zarr.c \
    src/codec/cpu/scar_scientific_scache_proj.c \
    src/codec/physics/scar_deflate_sha256.c \
    src/codec/physics/scar_physics_io.c \
    src/codec/physics/scar_physics_dsp_synth.c

TITAN_SRCS := \
    src/ai/titan/cpu/scar_titan_ops.c \
    src/ai/titan/cpu/scar_sfield_v9.c \
    src/ai/titan/cpu/scar_engine_cpu.c \
    src/ai/titan/cpu/scar_lean_cpu.c \
    src/ai/titan/corpus/scar_corpus_ppmi.c

QW4_SRCS := \
    src/ai/poc/cpu/scar_safetensors.c \
    src/ai/poc/cpu/scar_qw4_containers.c \
    src/ai/poc/cpu/scar_qw4_engine_cpu.c

QW4_AGENT_SRC := src/ai/poc/serve/scar_qw4_agent.c

CUDA_SCI_SRCS := src/codec/cuda/scar_scientific_cuda.cu
CUDA_QW4_SRCS := src/ai/poc/cuda/scar_qw4_cuda.cu

# Domain-scoped shader & CUDA header deps (editing include/ai/poc/*.inc NEVER rebuilds codec/titan metallibs or libscar_scientific_cuda!)
CORE_MSL_HDRS := include/core/scar_gpu_abi_structs.inc include/core/scar_math_2e_core.inc src/core/metal/scar_metal_common.metal.inc
QW4_MSL_HDRS  := include/ai/poc/scar_qw4_gpu_abi.inc include/ai/poc/scar_qw4_math.inc
CUDA_CORE_HDRS := $(wildcard include/core/*.h include/core/*.inc) src/core/cuda/scar_cuda_common.cuh
CUDA_SCI_HDRS  := $(CUDA_CORE_HDRS) $(wildcard include/codec/*.h)
CUDA_QW4_HDRS  := $(CUDA_SCI_HDRS) $(wildcard include/ai/poc/*.h include/ai/poc/*.inc)

OBJ_DIR       := $(BUILD)/obj_v$(SCAR_ENABLE_V1)_s$(SANITIZE)
V1_STAMP      := $(BUILD)/.scar_v1_mode
_BUILD_MODE   := $(SCAR_ENABLE_V1):$(SANITIZE)
_V1_PREV      := $(shell cat "$(V1_STAMP)" 2>/dev/null)
.PHONY: _scar_v1_force _scar_clean_force
_scar_v1_force:
_scar_clean_force:
_CLEAN_DEP    :=
ifneq (,$(filter clean,$(MAKECMDGOALS)))
ifneq (,$(filter-out clean,$(MAKECMDGOALS)))
.NOTPARALLEL:
_CLEAN_DEP    := _scar_clean_force
endif
endif
ifneq ($(_V1_PREV),$(_BUILD_MODE))
$(V1_STAMP): _scar_v1_force $(_CLEAN_DEP) | $(BUILD)
else
$(V1_STAMP): $(_CLEAN_DEP) | $(BUILD)
endif
	@mkdir -p "$(BUILD)"
	@if [ ! -f "$@" ] || [ "$$(cat "$@" 2>/dev/null)" != "$(_BUILD_MODE)" ]; then \
		rm -f "$(BUILD)"/*.dylib "$(BUILD)"/*.so \
		      "$(BUILD)"/scar-cli "$(BUILD)"/scar_lean* "$(BUILD)"/scar_expand_isometric \
		      "$(BUILD)"/scar-physics-bench* "$(BUILD)"/scar-qw4-* "$(BUILD)"/test_*; \
		printf '%s\n' "$(_BUILD_MODE)" > "$@.tmp.$$$$" && mv -f "$@.tmp.$$$$" "$@"; \
	fi
CORE_OBJS     := $(patsubst %.c,$(OBJ_DIR)/cpu/%.o,$(CORE_SRCS))
CODEC_OBJS    := $(patsubst %.c,$(OBJ_DIR)/cpu/%.o,$(CODEC_SRCS))
TITAN_OBJS    := $(patsubst %.c,$(OBJ_DIR)/cpu/%.o,$(TITAN_SRCS))
QW4_OBJS      := $(patsubst %.c,$(OBJ_DIR)/cpu/%.o,$(QW4_SRCS))
QW4_AGENT_OBJ       := $(OBJ_DIR)/cpu/$(patsubst %.c,%.o,$(QW4_AGENT_SRC))
QW4_AGENT_GATES_OBJ := $(OBJ_DIR)/cpu/tools/poc/scar_qw4_agent_gates.o
ifeq ($(SCAR_ENABLE_V1),1)
    QW4_METAL_LRU_OBJ := $(OBJ_DIR)/metal/src/ai/poc/v1/scar_qw4_metal_lru_v1.o
else
    QW4_METAL_LRU_OBJ := $(OBJ_DIR)/metal/src/ai/poc/metal/scar_qw4_metal_lru_stub.o
endif

LIB_CORE      := $(BUILD)/libscar_core.$(SHARED_EXT)
LIB_CODEC     := $(BUILD)/libscar_codec.$(SHARED_EXT)
LIB_TITAN     := $(BUILD)/libscar_titan.$(SHARED_EXT)
LIB_QW4       := $(BUILD)/libscar_qw4.$(SHARED_EXT)

# Reverse-DAG direct link closures (most-dependent first -> libscar_core last, Linux --as-needed safe)
LINK_CORE     := $(LIB_CORE)
LINK_CODEC    := $(LIB_CODEC) $(LIB_CORE)
LINK_TITAN    := $(LIB_TITAN) $(LIB_CORE)
LINK_CLI      := $(LIB_TITAN) $(LIB_CODEC) $(LIB_CORE)
LINK_QW4      := $(LIB_QW4) $(LIB_CODEC) $(LIB_CORE)
LINK_QW4_APP  := $(QW4_AGENT_OBJ) $(LIB_QW4) $(LIB_CODEC) $(LIB_CORE)
LINK_ALL_CPU  := $(QW4_AGENT_OBJ) $(LIB_QW4) $(LIB_TITAN) $(LIB_CODEC) $(LIB_CORE)

ifeq ($(UNAME_S),Darwin)
    CPU_BIN_SFX := _cpu
    METAL_COMPILER := $(shell xcrun -sdk macosx metal --version >/dev/null 2>&1 && xcrun -sdk macosx -f metal 2>/dev/null)
    LIB_CODEC_METAL := $(BUILD)/libscar_codec_metal.dylib
    LIB_TITAN_METAL := $(BUILD)/libscar_titan_metal.dylib
    LIB_QW4_METAL   := $(BUILD)/libscar_qw4_metal.dylib
    CODEC_METALLIB  := $(if $(METAL_COMPILER),$(BUILD)/scar_codec.metallib,)
    TITAN_METALLIB  := $(if $(METAL_COMPILER),$(BUILD)/scar_titan.metallib,)
    QW4_METALLIB    := $(if $(METAL_COMPILER),$(BUILD)/scar_qw4.metallib,)
else
    CPU_BIN_SFX :=
    METAL_COMPILER :=
endif

CODEC_CPU_TARGETS := $(LIB_CORE) $(LIB_CODEC) $(BUILD)/scar-physics-bench$(CPU_BIN_SFX) $(BUILD)/test_scar_scientific_adversarial$(CPU_BIN_SFX)
TITAN_CPU_TARGETS := $(LIB_CORE) $(LIB_TITAN) $(BUILD)/scar_lean_cpu $(BUILD)/scar_expand_isometric $(BUILD)/test_scar_lean_native
POC_CPU_TARGETS   := $(LIB_CORE) $(LIB_CODEC) $(LIB_QW4) $(BUILD)/scar-qw4-convert $(BUILD)/scar-qw4-infer$(CPU_BIN_SFX) $(BUILD)/scar-qw4-serve$(CPU_BIN_SFX)
C99_TARGETS       := $(CODEC_CPU_TARGETS) $(TITAN_CPU_TARGETS) $(POC_CPU_TARGETS) $(BUILD)/scar-cli $(BUILD)/test_c99_phase0

ifeq ($(UNAME_S),Darwin)
    CODEC_TARGETS := $(CODEC_CPU_TARGETS) $(CODEC_METALLIB) $(LIB_CODEC_METAL) $(BUILD)/scar-physics-bench_metal $(BUILD)/test_scar_scientific_adversarial_metal
    TITAN_TARGETS := $(TITAN_CPU_TARGETS) $(TITAN_METALLIB) $(LIB_TITAN_METAL) $(BUILD)/scar_lean_metal
    POC_TARGETS   := $(POC_CPU_TARGETS) $(QW4_METALLIB) $(LIB_QW4_METAL) $(BUILD)/scar-qw4-infer_metal $(BUILD)/scar-qw4-serve_metal
    METAL_TARGETS := \
        $(CODEC_METALLIB) $(TITAN_METALLIB) $(QW4_METALLIB) \
        $(LIB_CODEC_METAL) $(LIB_TITAN_METAL) $(LIB_QW4_METAL) \
        $(BUILD)/scar_lean_metal \
        $(BUILD)/scar-physics-bench_metal \
        $(BUILD)/scar-qw4-infer_metal \
        $(BUILD)/scar-qw4-serve_metal \
        $(BUILD)/test_metal_phase1 \
        $(BUILD)/test_scar_scientific_adversarial_metal
else
    CODEC_TARGETS := $(CODEC_CPU_TARGETS)
    TITAN_TARGETS := $(TITAN_CPU_TARGETS)
    POC_TARGETS   := $(POC_CPU_TARGETS)
    METAL_TARGETS :=
endif

CUDA_SCI_TARGETS := $(BUILD)/libscar_scientific_cuda.so
QW4_CUDA_TARGETS := \
    $(BUILD)/libscar_qw4_cuda.so \
    $(BUILD)/scar-qw4-infer_cuda \
    $(BUILD)/scar-qw4-serve_cuda \
    $(BUILD)/test_qw4_cuda

# Atomic fresh-inode executable installation (prevents XNU arm64 SIGKILL / Linux ETXTBSY)
INSTALL_BIN_ATOMIC = if ! cmp -s $(1) $(2) 2>/dev/null; then cp -p $(1) $(2).tmp.$$$$ && mv -f $(2).tmp.$$$$ $(2); fi

.PHONY: all core codec titan poc c99 metal cuda qw4-cuda check_dag \
        test_core test_codec test_titan test_poc test_c99 test_metal test_cuda test_qw4_cuda clean

ifeq ($(UNAME_S),Darwin)
all: metal
else
all: c99
endif

$(BUILD):
	mkdir -p $(BUILD)

# =============================================================================
# 2. Directory-Scoped Compile-Time DAG Object Rules (-MMD -MP, GNU Make 3.81 Safe)
# =============================================================================
define SCAR_CC_OBJ
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_BASE) $(1) -MMD -MP -MF $(@:.o=.d) -c $< -o $@
endef

define SCAR_CXX_OBJ
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_BASE) -fobjc-arc -fvisibility-inlines-hidden $(1) -MMD -MP -MF $(@:.o=.d) -c $< -o $@
endef

# CPU library objects (strict compile-time DAG -I per domain directory)
$(OBJ_DIR)/cpu/src/core/%.o:     src/core/%.c     $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_CORE))
$(OBJ_DIR)/cpu/src/codec/%.o:    src/codec/%.c    $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_CODEC))
$(OBJ_DIR)/cpu/src/ai/titan/%.o: src/ai/titan/%.c $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_TITAN))
$(OBJ_DIR)/cpu/src/ai/poc/%.o:   src/ai/poc/%.c   $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_POC))

# CPU tool & test objects
$(OBJ_DIR)/cpu/tools/scar_cli.o:   tools/scar_cli.c   $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_CLI))
$(OBJ_DIR)/cpu/tools/codec/%.o:    tools/codec/%.c    $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_CODEC))
$(OBJ_DIR)/cpu/tools/titan/%.o:    tools/titan/%.c    $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_TITAN))
$(OBJ_DIR)/cpu/tools/poc/%.o:      tools/poc/%.c      $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_POC) -Itools/poc)
$(OBJ_DIR)/cpu/tests/codec/%.o:    tests/codec/%.c    $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_CODEC) -Itests/core)
$(OBJ_DIR)/cpu/tests/titan/%.o:    tests/titan/%.c    $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_TITAN) -Itests/core)
$(OBJ_DIR)/cpu/tests/test_c99_phase0.o: tests/test_c99_phase0.c $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,$(INC_ALL) -Itests/core -Itests/poc)

# CUDA host objects
$(OBJ_DIR)/cuda/tools/poc/%.o: tools/poc/%.c $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,-DSCAR_HAS_CUDA=1 $(INC_POC) -Itools/poc)
$(OBJ_DIR)/cuda/tests/poc/%.o: tests/poc/%.c $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,-DSCAR_HAS_CUDA=1 $(INC_POC) -Itests/core -Itests/poc)

# =============================================================================
# 3. Four Acyclic Core/Domain Shared Libraries (Zero HTTP/SSE/ChatML inside!)
# =============================================================================
$(LIB_CORE): $(CORE_OBJS) $(V1_STAMP) | $(BUILD)
	$(CC) $(SHARED_LDFLAGS) $(CORE_OBJS) -o $@ $(HOST_LIBS)

$(LIB_CODEC): $(CODEC_OBJS) $(LINK_CORE) | $(BUILD)
	$(CC) $(SHARED_LDFLAGS) $(CODEC_OBJS) $(LINK_CORE) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(LIB_TITAN): $(TITAN_OBJS) $(LINK_CORE) | $(BUILD)
	$(CC) $(SHARED_LDFLAGS) $(TITAN_OBJS) $(LINK_CORE) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(LIB_QW4): $(QW4_OBJS) $(LINK_CODEC) | $(BUILD)
	$(CC) $(SHARED_LDFLAGS) $(QW4_OBJS) $(LINK_CODEC) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

# =============================================================================
# 4. CPU Tools & Tests (Strict Minimal Reverse-DAG Link Lists)
# =============================================================================
$(BUILD)/scar-cli: $(OBJ_DIR)/cpu/tools/scar_cli.o $(LINK_CLI) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_CLI) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar_lean_cpu: $(OBJ_DIR)/cpu/tools/titan/scar_lean_main.o $(LINK_TITAN) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_TITAN) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar_expand_isometric: $(OBJ_DIR)/cpu/tools/titan/scar_expand_isometric.o $(LINK_TITAN) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_TITAN) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-convert: $(OBJ_DIR)/cpu/tools/poc/scar_qw4_convert.o $(LINK_QW4) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_QW4) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_c99_phase0: $(OBJ_DIR)/cpu/tests/test_c99_phase0.o $(LINK_ALL_CPU) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_ALL_CPU) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_scar_lean_native: $(OBJ_DIR)/cpu/tests/titan/test_scar_lean_native.o $(LINK_TITAN) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_TITAN) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-physics-bench$(CPU_BIN_SFX): $(OBJ_DIR)/cpu/tools/codec/scar_physics_bench.o $(LINK_CODEC) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_CODEC) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-infer$(CPU_BIN_SFX): $(OBJ_DIR)/cpu/tools/poc/scar_qw4_infer.o $(QW4_AGENT_GATES_OBJ) $(LINK_QW4_APP) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(QW4_AGENT_GATES_OBJ) $(LINK_QW4_APP) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-serve$(CPU_BIN_SFX): $(OBJ_DIR)/cpu/tools/poc/scar_qw4_serve.o $(LINK_QW4_APP) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_QW4_APP) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_scar_scientific_adversarial$(CPU_BIN_SFX): $(OBJ_DIR)/cpu/tests/codec/test_scar_scientific_adversarial.o $(LINK_CODEC) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LINK_CODEC) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

# =============================================================================
# 5. Three Independent Apple Metal Metallibs & Shared Libraries (Darwin)
# =============================================================================
ifeq ($(UNAME_S),Darwin)
$(OBJ_DIR)/metal/src/codec/metal/%.o:    src/codec/metal/%.mm    $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CXX_OBJ,$(INC_CODEC) -I"$(CURDIR)/src/core/metal")
$(OBJ_DIR)/metal/src/ai/titan/metal/%.o: src/ai/titan/metal/%.mm $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CXX_OBJ,$(INC_TITAN) -I"$(CURDIR)/src/core/metal")
$(OBJ_DIR)/metal/src/ai/poc/metal/%.o:   src/ai/poc/metal/%.mm   $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CXX_OBJ,$(INC_POC) -I"$(CURDIR)/src/core/metal" -I"$(CURDIR)/src/ai/poc/metal")
$(OBJ_DIR)/metal/src/ai/poc/v1/%.o:      src/ai/poc/v1/%.mm      $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CXX_OBJ,$(INC_POC) -I"$(CURDIR)/src/core/metal" -I"$(CURDIR)/src/ai/poc/metal")
$(OBJ_DIR)/metal/tools/codec/%.o:        tools/codec/%.c         $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,-DSCAR_HAS_METAL=1 $(INC_CODEC))
$(OBJ_DIR)/metal/tools/titan/%.o:        tools/titan/%.c         $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,-DSCAR_HAS_METAL=1 $(INC_TITAN))
$(OBJ_DIR)/metal/tools/poc/%.o:          tools/poc/%.c           $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,-DSCAR_HAS_METAL=1 $(INC_POC) -Itools/poc)
$(OBJ_DIR)/metal/tests/codec/%.o:        tests/codec/%.c         $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CC_OBJ,-DSCAR_HAS_METAL=1 $(INC_CODEC) -Itests/core)
$(OBJ_DIR)/metal/tests/test_metal_phase1.o: tests/test_metal_phase1.mm $(_CLEAN_DEP) | $(BUILD); $(call SCAR_CXX_OBJ,$(INC_ALL) -I"$(CURDIR)/src/core/metal" -Itests/core -Itests/poc)

# Distinct .air per domain (race-free under make -j); strict IEEE-754 -fno-fast-math & domain-scoped -I
# All 3 .metal shader domains are 100% SCAR_ENABLE_V1-invariant (Gate 3 forbids #if SCAR_ENABLE_V1 in shaders).
define SCAR_METALLIB_RULE
$(BUILD)/scar_$(1).metallib: $(2) $(CORE_MSL_HDRS) $(4) $(_CLEAN_DEP) | $(BUILD)
	@mkdir -p "$(BUILD)"
	xcrun -sdk macosx metal -fno-fast-math $(3) -Isrc/core/metal -c $$< -o $(BUILD)/scar_$(1).air
	xcrun -sdk macosx metallib $(BUILD)/scar_$(1).air -o $$@
endef

$(eval $(call SCAR_METALLIB_RULE,codec,src/codec/metal/scar_codec_shaders.metal,$(INC_CORE),))
$(eval $(call SCAR_METALLIB_RULE,titan,src/ai/titan/metal/scar_titan_shaders.metal,$(INC_CORE),))
$(eval $(call SCAR_METALLIB_RULE,qw4,src/ai/poc/metal/scar_qw4_shaders.metal,$(INC_CORE) -Iinclude/ai/poc,$(QW4_MSL_HDRS)))

$(LIB_CODEC_METAL): $(OBJ_DIR)/metal/src/codec/metal/scar_scientific_metal.o $(LINK_CODEC) $(CODEC_METALLIB) | $(BUILD)
	$(CXX) $(SHARED_LDFLAGS) $< $(LINK_CODEC) $(RPATH_FLAG) $(METAL_FRAMEWORKS) -o $@

$(LIB_TITAN_METAL): $(OBJ_DIR)/metal/src/ai/titan/metal/scar_metal_infer.o $(LINK_TITAN) $(TITAN_METALLIB) | $(BUILD)
	$(CXX) $(SHARED_LDFLAGS) $< $(LINK_TITAN) $(RPATH_FLAG) $(METAL_FRAMEWORKS) -o $@

$(LIB_QW4_METAL): $(OBJ_DIR)/metal/src/ai/poc/metal/scar_qw4_metal.o $(QW4_METAL_LRU_OBJ) $(LINK_QW4) $(QW4_METALLIB) | $(BUILD)
	$(CXX) $(SHARED_LDFLAGS) $(OBJ_DIR)/metal/src/ai/poc/metal/scar_qw4_metal.o $(QW4_METAL_LRU_OBJ) $(LINK_QW4) $(RPATH_FLAG) $(METAL_FRAMEWORKS) -o $@

$(BUILD)/scar_lean_metal: $(OBJ_DIR)/metal/tools/titan/scar_lean_main.o $(LIB_TITAN_METAL) $(LINK_TITAN) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LIB_TITAN_METAL) $(LINK_TITAN) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-physics-bench_metal: $(OBJ_DIR)/metal/tools/codec/scar_physics_bench.o $(LIB_CODEC_METAL) $(LINK_CODEC) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LIB_CODEC_METAL) $(LINK_CODEC) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_scar_scientific_adversarial_metal: $(OBJ_DIR)/metal/tests/codec/test_scar_scientific_adversarial.o $(LIB_CODEC_METAL) $(LINK_CODEC) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LIB_CODEC_METAL) $(LINK_CODEC) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-infer_metal: $(OBJ_DIR)/metal/tools/poc/scar_qw4_infer.o $(QW4_AGENT_GATES_OBJ) $(LIB_QW4_METAL) $(LINK_QW4_APP) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(QW4_AGENT_GATES_OBJ) $(LIB_QW4_METAL) $(LINK_QW4_APP) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-serve_metal: $(OBJ_DIR)/metal/tools/poc/scar_qw4_serve.o $(LIB_QW4_METAL) $(LINK_QW4_APP) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(LIB_QW4_METAL) $(LINK_QW4_APP) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_metal_phase1: $(OBJ_DIR)/metal/tests/test_metal_phase1.o $(LIB_QW4_METAL) $(LIB_TITAN_METAL) $(LIB_CODEC_METAL) $(LINK_ALL_CPU) | $(BUILD)
	$(CXX) $(SAN_LINK_FLAGS) $< $(LIB_QW4_METAL) $(LIB_TITAN_METAL) $(LIB_CODEC_METAL) $(LINK_ALL_CPU) $(RPATH_FLAG) $(METAL_FRAMEWORKS) -o $@
endif

# =============================================================================
# 6. Independent Domain Build Targets (core | codec | titan | poc | c99 | metal)
# =============================================================================
core: $(LIB_CORE)

codec: $(CODEC_TARGETS)
ifeq ($(UNAME_S),Darwin)
ifeq ($(METAL_COMPILER),)
	@rm -f $(BUILD)/scar_codec.air $(BUILD)/scar_codec.metallib
endif
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-physics-bench_metal,$(BUILD)/scar-physics-bench)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/test_scar_scientific_adversarial_metal,$(BUILD)/test_scar_scientific_adversarial)
endif

titan: $(TITAN_TARGETS)
ifeq ($(UNAME_S),Darwin)
ifeq ($(METAL_COMPILER),)
	@rm -f $(BUILD)/scar_titan.air $(BUILD)/scar_titan.metallib
endif
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_metal,$(BUILD)/scar_lean)
else
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_cpu,$(BUILD)/scar_lean)
endif

poc: $(POC_TARGETS)
ifeq ($(UNAME_S),Darwin)
ifeq ($(METAL_COMPILER),)
	@rm -f $(BUILD)/scar_qw4.air $(BUILD)/scar_qw4.metallib
endif
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-infer_metal,$(BUILD)/scar-qw4-infer)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-serve_metal,$(BUILD)/scar-qw4-serve)
endif

c99: $(C99_TARGETS)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_cpu,$(BUILD)/scar_lean)
ifeq ($(UNAME_S),Darwin)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-physics-bench_cpu,$(BUILD)/scar-physics-bench)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-infer_cpu,$(BUILD)/scar-qw4-infer)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-serve_cpu,$(BUILD)/scar-qw4-serve)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/test_scar_scientific_adversarial_cpu,$(BUILD)/test_scar_scientific_adversarial)
endif

metal: $(C99_TARGETS) $(METAL_TARGETS)
ifeq ($(UNAME_S),Darwin)
	@rm -f $(BUILD)/scar.air $(BUILD)/scar.metallib $(BUILD)/libscar_metal_infer.dylib
ifeq ($(METAL_COMPILER),)
	@rm -f $(BUILD)/scar_codec.air $(BUILD)/scar_codec.metallib $(BUILD)/scar_titan.air $(BUILD)/scar_titan.metallib $(BUILD)/scar_qw4.air $(BUILD)/scar_qw4.metallib
endif
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_metal,$(BUILD)/scar_lean)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-physics-bench_metal,$(BUILD)/scar-physics-bench)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-infer_metal,$(BUILD)/scar-qw4-infer)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar-qw4-serve_metal,$(BUILD)/scar-qw4-serve)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/test_scar_scientific_adversarial_metal,$(BUILD)/test_scar_scientific_adversarial)
endif

# =============================================================================
# 7. Open-Core CUDA Targets (Domain-Isolated Headers & Linking)
# =============================================================================
$(BUILD)/libscar_scientific_cuda.so: $(CUDA_SCI_SRCS) $(CUDA_SCI_HDRS) $(LINK_CODEC) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INC_CODEC) --compiler-options '-fPIC -ffp-contract=off' -shared $(CUDA_SCI_SRCS) -L$(BUILD) -lscar_codec -lscar_core -Xlinker -soname -Xlinker libscar_scientific_cuda.so -Xlinker -rpath -Xlinker '$$ORIGIN' -o $@

$(BUILD)/libscar_qw4_cuda.so: $(CUDA_QW4_SRCS) $(CUDA_QW4_HDRS) $(LINK_QW4) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INC_POC) --compiler-options '-fPIC -ffp-contract=off' -shared $(CUDA_QW4_SRCS) -L$(BUILD) -lscar_qw4 -lscar_codec -lscar_core -Xlinker -soname -Xlinker libscar_qw4_cuda.so -Xlinker -rpath -Xlinker '$$ORIGIN' -o $@

$(BUILD)/scar-qw4-infer_cuda: $(OBJ_DIR)/cuda/tools/poc/scar_qw4_infer.o $(QW4_AGENT_GATES_OBJ) $(BUILD)/libscar_qw4_cuda.so $(LINK_QW4_APP) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(QW4_AGENT_GATES_OBJ) $(BUILD)/libscar_qw4_cuda.so $(LINK_QW4_APP) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/scar-qw4-serve_cuda: $(OBJ_DIR)/cuda/tools/poc/scar_qw4_serve.o $(BUILD)/libscar_qw4_cuda.so $(LINK_QW4_APP) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(BUILD)/libscar_qw4_cuda.so $(LINK_QW4_APP) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

$(BUILD)/test_qw4_cuda: $(OBJ_DIR)/cuda/tests/poc/test_qw4_cuda.o $(BUILD)/libscar_qw4_cuda.so $(LINK_QW4_APP) | $(BUILD)
	$(CC) $(SAN_LINK_FLAGS) $< $(BUILD)/libscar_qw4_cuda.so $(LINK_QW4_APP) $(RPATH_FLAG) -o $@ $(HOST_LIBS)

# GNU Make 3.81 1-second st_mtime guard: force relink of all linked targets on `make clean <target>`
# or `SCAR_ENABLE_V1`/`SANITIZE` mode toggle even when the recipe completes within the same integer wall-clock second.
ifneq ($(strip $(_CLEAN_DEP)),)
$(C99_TARGETS) $(METAL_TARGETS) $(CUDA_SCI_TARGETS) $(QW4_CUDA_TARGETS): $(_CLEAN_DEP)
endif
ifneq ($(_V1_PREV),$(_BUILD_MODE))
$(C99_TARGETS) $(filter-out %.metallib,$(METAL_TARGETS)) $(CUDA_SCI_TARGETS) $(QW4_CUDA_TARGETS): _scar_v1_force
endif

qw4-cuda: $(LINK_QW4) $(QW4_CUDA_TARGETS)

cuda: $(C99_TARGETS) $(CUDA_SCI_TARGETS) $(QW4_CUDA_TARGETS)
	@$(call INSTALL_BIN_ATOMIC,$(BUILD)/scar_lean_cpu,$(BUILD)/scar_lean)

# =============================================================================
# 8. Acyclic DAG Enforcement & Domain Test Suites
# =============================================================================
check_dag: all $(QW4_AGENT_OBJ)
	@set -eu; export LC_ALL=C; \
	list_scar_deps() { \
		if [ ! -f "$$1" ] || [ -L "$$1" ]; then \
			echo "[FAIL] Missing or symlink binary in check_dag: $$1" >&2; \
			exit 1; \
		fi; \
		if [ "$(UNAME_S)" = "Darwin" ]; then \
			base="$$(basename "$$1")"; \
			skip_lines="+2"; \
			case "$$1" in *.dylib) \
				skip_lines="+3"; \
				id_out="$$(otool -D "$$1")"; \
				id_line="$$(printf '%s\n' "$$id_out" | sed -n '2p')"; \
				if [ "$$id_line" != "@rpath/$$base" ]; then \
					echo "[FAIL] Unexpected LC_ID_DYLIB in $$1: '$$id_line' (expected '@rpath/$$base')" >&2; \
					exit 1; \
				fi; \
			;; esac; \
			tool_out="$$(otool -L "$$1")"; \
			raw="$$(printf '%s\n' "$$tool_out" | tail -n "$$skip_lines" | sed -n 's/^[[:space:]]*\(.*\) (compatibility version .*$$/\1/p' | grep 'libscar_' || true)"; \
			bad="$$(printf '%s\n' "$$raw" | awk 'NF && ($$0 !~ /^@rpath\/libscar_/ || index(substr($$0, 8), "/") > 0 || $$0 ~ /[[:space:]]/)')"; \
			if [ -n "$$bad" ]; then \
				echo "[FAIL] Non-@rpath or malformed libscar_* dependency in $$1: $$bad" >&2; \
				exit 1; \
			fi; \
			printf '%s\n' "$$raw" | sed -n 's|^@rpath/\(libscar_[^[:space:]]*\)$$|\1|p' | sort -u; \
		else \
			base="$$(basename "$$1")"; \
			tool_out="$$(readelf -d "$$1")"; \
			case "$$1" in *.so) \
				soname="$$(printf '%s\n' "$$tool_out" | sed -n 's/.*Library soname: \[\([^]]*\)\].*/\1/p' | head -n 1)"; \
				if [ "$$soname" != "$$base" ]; then \
					echo "[FAIL] Unexpected DT_SONAME in $$1: '$$soname' (expected '$$base')" >&2; \
					exit 1; \
				fi; \
			;; esac; \
			raw="$$(printf '%s\n' "$$tool_out" | sed -n 's/.*Shared library: \[\([^]]*libscar_[^]]*\)\].*/\1/p')"; \
			bad="$$(printf '%s\n' "$$raw" | awk 'NF && ($$0 !~ /^libscar_/ || index($$0, "/") > 0 || $$0 ~ /[[:space:]]/)')"; \
			if [ -n "$$bad" ]; then \
				echo "[FAIL] Non-canonical DT_NEEDED libscar_* dependency in $$1: $$bad" >&2; \
				exit 1; \
			fi; \
			printf '%s\n' "$$raw" | awk 'NF' | sort -u; \
		fi; \
	}; \
	extract_scar_exports() { \
		bin="$$1"; \
		if [ ! -f "$$bin" ] || [ -L "$$bin" ]; then \
			echo "[FAIL] Missing or symlink binary in extract_scar_exports: $$bin" >&2; \
			exit 1; \
		fi; \
		if [ "$(UNAME_S)" = "Darwin" ]; then \
			nm_out="$$(nm -gU -P "$$bin")"; \
			printf '%s\n' "$$nm_out" | awk 'NF >= 2 && $$2 ~ /^[A-Za-z]$$/ && $$2 != "U" && $$2 != "u" && $$2 != "w" && $$2 != "v" { s=$$1; sub(/^_/, "", s); if (s ~ /^(scar_|uscar_)/) print s }' | sort -u; \
		else \
			case "$$bin" in *.o) \
				nm_out="$$(nm -g --defined-only -P "$$bin")"; \
			;; *) \
				nm_out="$$(nm -g -D --defined-only -P "$$bin")"; \
			;; esac; \
			printf '%s\n' "$$nm_out" | awk 'NF >= 2 && $$2 ~ /^[A-Za-z]$$/ && $$2 != "U" && $$2 != "u" && $$2 != "w" && $$2 != "v" { s=$$1; sub(/@.*/, "", s); if (s ~ /^(scar_|uscar_)/) print s }' | sort -u; \
		fi; \
	}; \
	intersect_syms() { \
		BAN_SYMS="$$1" LIB_SYMS="$$2" awk 'BEGIN { \
			n1 = split(ENVIRON["BAN_SYMS"], a, "\n"); for (i=1; i<=n1; ++i) if (a[i] != "") ban[a[i]] = 1; \
			n2 = split(ENVIRON["LIB_SYMS"], b, "\n"); for (i=1; i<=n2; ++i) if (b[i] in ban) print b[i]; \
		}'; \
	}; \
	agent_syms="$$(extract_scar_exports "$(QW4_AGENT_OBJ)")"; \
	agent_cnt="$$(printf '%s\n' "$$agent_syms" | awk 'NF { c++ } END { print c + 0 }')"; \
	if [ "$$agent_cnt" -lt 30 ]; then \
		echo "[FAIL] Expected >= 30 scar_*/uscar_* symbols in $(QW4_AGENT_OBJ), got $$agent_cnt" >&2; \
		exit 1; \
	fi; \
	titan_core_syms="$$(extract_scar_exports "$(LIB_TITAN)")"; \
	titan_cnt="$$(printf '%s\n' "$$titan_core_syms" | awk 'NF { c++ } END { print c + 0 }')"; \
	if [ "$$titan_cnt" -lt 60 ]; then \
		echo "[FAIL] Expected >= 60 scar_*/uscar_* symbols in $(LIB_TITAN), got $$titan_cnt" >&2; \
		exit 1; \
	fi; \
	titan_syms="$$titan_core_syms"; \
	titan_m_syms=""; \
	if [ "$(UNAME_S)" = "Darwin" ]; then \
		titan_m_syms="$$(extract_scar_exports "$(LIB_TITAN_METAL)")"; \
		titan_m_cnt="$$(printf '%s\n' "$$titan_m_syms" | awk 'NF { c++ } END { print c + 0 }')"; \
		if [ "$$titan_m_cnt" -lt 10 ]; then \
			echo "[FAIL] Expected >= 10 scar_*/uscar_* symbols in $(LIB_TITAN_METAL), got $$titan_m_cnt" >&2; \
			exit 1; \
		fi; \
		titan_syms="$$(printf '%s\n%s\n' "$$titan_core_syms" "$$titan_m_syms" | awk 'NF' | sort -u)"; \
	fi; \
	check_exact_deps() { \
		bin="$$1"; expected="$$2"; \
		deps="$$(list_scar_deps "$$bin")"; \
		actual="$$(printf '%s\n' "$$deps" | tr '\n' ' ' | sed 's/ *$$//')"; \
		if [ "$$actual" != "$$expected" ]; then \
			echo "[FAIL] DAG violation in $$bin: actual='$$actual' expected='$$expected'" >&2; \
			exit 1; \
		fi; \
		echo "[OK] DAG verified: $$bin -> [$$actual]"; \
	}; \
	check_lib_exports() { \
		lib="$$1"; check_titan="$$2"; check_poc="$$3"; \
		if [ "$$#" -ge 4 ]; then lib_syms="$$4"; else lib_syms="$$(extract_scar_exports "$$lib")"; fi; \
		if [ -z "$$lib_syms" ]; then \
			echo "[FAIL] Empty scar_*/uscar_* export set extracted from $$lib" >&2; \
			exit 1; \
		fi; \
		leaked_a="$$(intersect_syms "$$agent_syms" "$$lib_syms")"; \
		if [ -n "$$leaked_a" ]; then \
			echo "[FAIL] Agent/serve symbol leaked into shared library $$lib: $$leaked_a" >&2; \
			exit 1; \
		fi; \
		if [ "$$check_titan" = "1" ]; then \
			leaked_t="$$(intersect_syms "$$titan_syms" "$$lib_syms")"; \
			if [ -n "$$leaked_t" ]; then \
				echo "[FAIL] Titan symbol leaked into non-Titan shared library $$lib: $$leaked_t" >&2; \
				exit 1; \
			fi; \
			leaked_re="$$(printf '%s\n' "$$lib_syms" | grep -E '^(scar_default_config$$|scar_lean_default_config$$|scar_sfield_v9_|scar_bus_state_|scar_mos_|scar_ghost_|scar_auto_grow_|scar_grow_trigger_str$$|scar_model_count_e8_blocks$$|scar_canonical_eval_|scar_goldenslice_project_f32$$|scar_proper_time_so2_rotate_block64_f32$$|scar_tricompass_build_f32$$|scar_recent_bytes_push_u8$$|scar_add_rolled64_f32$$|scar_frontend_|scar_lean_|scar_cpu_|scar_shard_|scar_promote_|scar_build_crystal_model_v9|scar_expand_model_v9_|scar_encode_world_prompt_|scar_ppmi15_|scar_titan_metal_)' || true)"; \
			if [ -n "$$leaked_re" ]; then \
				echo "[FAIL] Titan regression symbol leaked into non-Titan shared library $$lib: $$leaked_re" >&2; \
				exit 1; \
			fi; \
		fi; \
		if [ "$$check_poc" = "1" ]; then \
			leaked_p="$$(printf '%s\n' "$$lib_syms" | grep -E '^(scar_qw4_|scar_safetensors_|scar_engram_|scar_bpe_)' || true)"; \
			if [ -n "$$leaked_p" ]; then \
				echo "[FAIL] PoC symbol leaked into non-PoC shared library $$lib: $$leaked_p" >&2; \
				exit 1; \
			fi; \
		fi; \
	}; \
	check_exact_deps "$(LIB_CORE)"  ""; \
	check_exact_deps "$(LIB_CODEC)" "libscar_core.$(SHARED_EXT)"; \
	check_exact_deps "$(LIB_TITAN)" "libscar_core.$(SHARED_EXT)"; \
	check_exact_deps "$(LIB_QW4)"   "libscar_codec.$(SHARED_EXT) libscar_core.$(SHARED_EXT)"; \
	core_syms="$$(extract_scar_exports "$(LIB_CORE)")"; \
	check_lib_exports "$(LIB_CORE)"  1 1 "$$core_syms"; \
	check_lib_exports "$(LIB_CODEC)" 1 1; \
	check_lib_exports "$(LIB_TITAN)" 0 1 "$$titan_core_syms"; \
	check_lib_exports "$(LIB_QW4)"   1 0; \
	if ! printf '%s\n' "$$core_syms" | grep -qx 'scar_runtime_v1_enabled'; then \
		echo "[FAIL] Missing Wave 2C ABI symbol scar_runtime_v1_enabled in $(LIB_CORE)" >&2; \
		exit 1; \
	fi; \
	if printf '%s\n' "$$core_syms" | grep -qE '^(scar_fit_2d_(equilibrated_scar_f32(_with_arena)?|scratch_bytes)|scar_eval_2d_ternary_scar_row_f32)$$'; then \
		echo "[FAIL] Deleted legacy 1-axis factorizer symbol resurrected in $(LIB_CORE)" >&2; \
		exit 1; \
	fi; \
	check_exact_deps "$(BUILD)/scar-cli" "libscar_codec.$(SHARED_EXT) libscar_core.$(SHARED_EXT) libscar_titan.$(SHARED_EXT)"; \
	check_exact_deps "$(BUILD)/scar_lean_cpu" "libscar_core.$(SHARED_EXT) libscar_titan.$(SHARED_EXT)"; \
	check_exact_deps "$(BUILD)/scar_expand_isometric" "libscar_core.$(SHARED_EXT) libscar_titan.$(SHARED_EXT)"; \
	check_exact_deps "$(BUILD)/scar-qw4-convert" "libscar_codec.$(SHARED_EXT) libscar_core.$(SHARED_EXT) libscar_qw4.$(SHARED_EXT)"; \
	if [ "$(UNAME_S)" = "Darwin" ]; then \
		check_exact_deps "$(LIB_CODEC_METAL)" "libscar_codec.dylib libscar_core.dylib"; \
		check_exact_deps "$(LIB_TITAN_METAL)" "libscar_core.dylib libscar_titan.dylib"; \
		check_exact_deps "$(LIB_QW4_METAL)"   "libscar_codec.dylib libscar_core.dylib libscar_qw4.dylib"; \
		check_lib_exports "$(LIB_CODEC_METAL)" 1 1; \
		check_lib_exports "$(LIB_TITAN_METAL)" 0 1 "$$titan_m_syms"; \
		check_lib_exports "$(LIB_QW4_METAL)"   1 0; \
		leaked_mtl="$$(nm -gU -P "$(LIB_QW4_METAL)" | awk 'NF >= 2 && $$2 != "U" && $$2 != "u" { s=$$1; sub(/^_/, "", s); if (s !~ /^scar_qw4_metal_/) print $$1 }' || true)"; \
		if [ -n "$$leaked_mtl" ]; then \
			echo "[FAIL] Non-public symbol leaked globally from $(LIB_QW4_METAL) (expected strictly scar_qw4_metal_*): $$leaked_mtl" >&2; \
			exit 1; \
		fi; \
		check_exact_deps "$(BUILD)/scar_lean_metal" "libscar_core.dylib libscar_titan.dylib libscar_titan_metal.dylib"; \
		check_exact_deps "$(BUILD)/scar-physics-bench_metal" "libscar_codec.dylib libscar_codec_metal.dylib libscar_core.dylib"; \
		check_exact_deps "$(BUILD)/scar-qw4-infer_metal" "libscar_codec.dylib libscar_core.dylib libscar_qw4.dylib libscar_qw4_metal.dylib"; \
		check_exact_deps "$(BUILD)/scar-qw4-serve_metal" "libscar_codec.dylib libscar_core.dylib libscar_qw4.dylib libscar_qw4_metal.dylib"; \
	else \
		check_exact_deps "$(BUILD)/scar-physics-bench" "libscar_codec.so libscar_core.so"; \
		check_exact_deps "$(BUILD)/scar-qw4-infer" "libscar_codec.so libscar_core.so libscar_qw4.so"; \
		check_exact_deps "$(BUILD)/scar-qw4-serve" "libscar_codec.so libscar_core.so libscar_qw4.so"; \
	fi

test_core: core
	@echo "[OK] Built $(LIB_CORE) standalone (0 libscar_* dependencies)."

test_codec: codec
ifeq ($(UNAME_S),Darwin)
	/usr/bin/lockf -k /tmp/scar_mps_gpu.lock $(BUILD)/test_scar_scientific_adversarial
else
	$(BUILD)/test_scar_scientific_adversarial
endif

test_titan: titan
	SCAR_TEST_BIN_DIR=$(BUILD) $(BUILD)/test_scar_lean_native

test_poc: poc
	$(BUILD)/scar-qw4-convert --self-test
ifeq ($(UNAME_S),Darwin)
	/usr/bin/lockf -k /tmp/scar_mps_gpu.lock $(BUILD)/scar-qw4-infer --self-test
	/usr/bin/lockf -k /tmp/scar_mps_gpu.lock $(BUILD)/scar-qw4-serve --self-test
else
	$(BUILD)/scar-qw4-infer --self-test
	$(BUILD)/scar-qw4-serve --self-test
endif

ifeq ($(UNAME_S),Darwin)
test_c99: all
else
test_c99: c99
endif
	SCAR_TEST_BIN_DIR=$(BUILD) $(BUILD)/test_c99_phase0
	SCAR_TEST_BIN_DIR=$(BUILD) $(BUILD)/test_scar_lean_native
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

ifeq (,$(filter clean,$(MAKECMDGOALS)))
-include $(wildcard $(OBJ_DIR)/*/*/*.d $(OBJ_DIR)/*/*/*/*.d $(OBJ_DIR)/*/*/*/*/*.d $(OBJ_DIR)/*/*/*/*/*/*.d)
endif
