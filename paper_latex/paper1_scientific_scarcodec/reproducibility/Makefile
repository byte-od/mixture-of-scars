# Path-independent Artifact Evaluation & Reproducibility Makefile for Paper 1
REPO_ROOT := ../../..
NATIVE_DIR := $(REPO_ROOT)/native
NATIVE_INC := $(NATIVE_DIR)/include
NATIVE_BUILD := $(NATIVE_DIR)/build
NATIVE_HEADERS := $(wildcard $(NATIVE_INC)/core/*.h $(NATIVE_INC)/core/*.inc $(NATIVE_INC)/codec/*.h)
DATA_DIR := $(REPO_ROOT)/data/public_physical_benchmarks
OUT_DIR := out

CC ?= clang
UNAME_S := $(shell uname -s)
CFLAGS := -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror \
          -I$(NATIVE_INC)/core -I$(NATIVE_INC)/codec

ifeq ($(UNAME_S),Darwin)
  SHARED_EXT := dylib
  CFLAGS += -DSCAR_HAS_METAL
  LIBSCAR_CORE        := $(NATIVE_BUILD)/libscar_core.dylib
  LIBSCAR_CODEC       := $(NATIVE_BUILD)/libscar_codec.dylib
  LIBSCAR_CODEC_METAL := $(NATIVE_BUILD)/libscar_codec_metal.dylib
  NATIVE_LIB_DEPS     := $(LIBSCAR_CORE) $(LIBSCAR_CODEC) $(LIBSCAR_CODEC_METAL)
  LDFLAGS := -L$(NATIVE_BUILD) -lscar_codec_metal -lscar_codec -lscar_core \
             -Wl,-rpath,$(abspath $(NATIVE_BUILD)) -lm -lpthread -ldl
else
  SHARED_EXT := so
  LIBSCAR_CORE    := $(NATIVE_BUILD)/libscar_core.so
  LIBSCAR_CODEC   := $(NATIVE_BUILD)/libscar_codec.so
  NATIVE_LIB_DEPS := $(LIBSCAR_CORE) $(LIBSCAR_CODEC)
  LDFLAGS := -L$(NATIVE_BUILD) -lscar_codec -lscar_core \
             -Wl,-rpath,$(abspath $(NATIVE_BUILD)) -lm -lpthread -ldl
endif

PYTHON ?= python3

.PHONY: all verify-data download-data build run-native run-competitors figures reproduce clean

all: build

verify-data:
	$(PYTHON) download_archives.py --verify-only

download-data:
	$(PYTHON) download_archives.py

# Linearly serialized sub-make targets (safe under make -jN on a fresh clone)
$(LIBSCAR_CORE):
	$(MAKE) -C $(NATIVE_DIR) CC=$(CC) build/libscar_core.$(SHARED_EXT)

$(LIBSCAR_CODEC): $(LIBSCAR_CORE)
	$(MAKE) -C $(NATIVE_DIR) CC=$(CC) build/libscar_codec.$(SHARED_EXT)

ifeq ($(UNAME_S),Darwin)
$(LIBSCAR_CODEC_METAL): $(LIBSCAR_CODEC)
	$(MAKE) -C $(NATIVE_DIR) CC=$(CC) build/libscar_codec_metal.dylib
endif

build: bench_paper1_native

bench_paper1_native: bench_paper1_native.c $(NATIVE_HEADERS) $(NATIVE_LIB_DEPS)
	$(CC) $(CFLAGS) -o $@ bench_paper1_native.c $(LDFLAGS)

run-native: bench_paper1_native
	mkdir -p $(OUT_DIR)
	@ZFP_LIB=$$($(PYTHON) -c "import ctypes.util, glob, os, zfpy; d=os.path.dirname(zfpy.__file__); c=glob.glob(os.path.join(d,'**','*libzfp*'),recursive=True)+glob.glob(os.path.join(d,'..','zfpy.dylibs','*libzfp*'))+glob.glob(os.path.join(d,'..','zfpy.libs','*libzfp*')); print(c[0] if c else (ctypes.util.find_library('zfp') or ''))" 2>/dev/null || true); \
	echo "[INFO] LIBZFP_PATH=$$ZFP_LIB"; \
	LIBZFP_PATH="$$ZFP_LIB" ./bench_paper1_native $(DATA_DIR) $(OUT_DIR)

run-competitors: bench_paper1_native
	$(PYTHON) bench_paper1_competitors.py $(OUT_DIR)

figures:
	$(PYTHON) generate_paper1_figures.py $(OUT_DIR) ../figures

# Strictly serialized pipeline (safe under make -jN on a fresh clone)
reproduce:
	$(MAKE) verify-data
	$(MAKE) run-native
	$(MAKE) run-competitors
	$(MAKE) figures
	@echo "=== Paper 1 full reproduction complete (data + native + competitors + vector PDFs) ==="

clean:
	rm -rf bench_paper1_native $(OUT_DIR)
