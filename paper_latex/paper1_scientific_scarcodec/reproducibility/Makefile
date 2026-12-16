# Path-independent Artifact Evaluation & Reproducibility Makefile for Paper 1
REPO_ROOT := ../../..
NATIVE_DIR := $(REPO_ROOT)/native
DATA_DIR := $(REPO_ROOT)/data/public_physical_benchmarks
OUT_DIR := out

CC ?= clang
UNAME_S := $(shell uname -s)
CFLAGS := -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror \
          -I$(NATIVE_DIR)/include -I$(NATIVE_DIR)/src/physics

PHYSICS_SRCS := $(NATIVE_DIR)/src/physics/scar_deflate_sha256.c \
                $(NATIVE_DIR)/src/physics/scar_physics_io.c \
                $(NATIVE_DIR)/src/physics/scar_physics_dsp_synth.c

ifeq ($(UNAME_S),Darwin)
  CFLAGS += -DSCAR_HAS_METAL
  LDFLAGS := -L$(NATIVE_DIR)/build -lscar_codec -lscar_metal_infer \
             -Wl,-rpath,$(abspath $(NATIVE_DIR)/build) -lm -lpthread -ldl
else
  LDFLAGS := -L$(NATIVE_DIR)/build -lscar_codec \
             -Wl,-rpath,$(abspath $(NATIVE_DIR)/build) -lm -lpthread -ldl
endif

PYTHON ?= python3

.PHONY: all verify-data download-data build run-native run-competitors figures reproduce clean

all: build

verify-data:
	$(PYTHON) download_archives.py --verify-only

download-data:
	$(PYTHON) download_archives.py

build: bench_paper1_native

bench_paper1_native: bench_paper1_native.c $(PHYSICS_SRCS)
	$(CC) $(CFLAGS) -o $@ bench_paper1_native.c $(PHYSICS_SRCS) $(LDFLAGS)

run-native: bench_paper1_native
	mkdir -p $(OUT_DIR)
	@ZFP_LIB=$$($(PYTHON) -c "import ctypes.util, glob, os, zfpy; d=os.path.dirname(zfpy.__file__); c=glob.glob(os.path.join(d,'**','*libzfp*'),recursive=True)+glob.glob(os.path.join(d,'..','zfpy.dylibs','*libzfp*'))+glob.glob(os.path.join(d,'..','zfpy.libs','*libzfp*')); print(c[0] if c else (ctypes.util.find_library('zfp') or ''))" 2>/dev/null || true); \
	echo "[INFO] LIBZFP_PATH=$$ZFP_LIB"; \
	LIBZFP_PATH="$$ZFP_LIB" ./bench_paper1_native $(DATA_DIR) $(OUT_DIR)

run-competitors: bench_paper1_native
	$(PYTHON) bench_paper1_competitors.py $(OUT_DIR)

figures:
	$(PYTHON) generate_paper1_figures.py $(OUT_DIR) ../figures

reproduce: verify-data run-native run-competitors figures
	@echo "=== Paper 1 full reproduction complete (data + native + competitors + vector PDFs) ==="

clean:
	rm -rf bench_paper1_native $(OUT_DIR)
