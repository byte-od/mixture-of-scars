# Paper 0.1 Single-Command Reproducibility Makefile
# Usage:
#   make reproduce    (sequential, race-free: data -> native -> competitors -> figures)
#   make data         (download & SHA-256 verify all 22 public files)
#   make native       (build & run C11 native benchmarks only)
#   make competitors  (run Python competitors & unified AUROC/AP/Recall evaluator only)
#   make figures      (generate 4 vector PDF figures + PNG previews from existing TSVs)
#   make clean

REPO_ROOT := $(abspath ../../..)
NATIVE_INC := $(REPO_ROOT)/native/include
NATIVE_BUILD := $(REPO_ROOT)/native/build

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
	SHARED_EXT := dylib
else
	SHARED_EXT := so
endif
LIBSCAR := $(NATIVE_BUILD)/libscar_codec.$(SHARED_EXT)
RPATH_FLAG := -Wl,-rpath,$(NATIVE_BUILD)

CC ?= cc
CFLAGS := -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -I$(NATIVE_INC)
LDFLAGS := $(RPATH_FLAG) -L$(NATIVE_BUILD) -lscar_codec -lm

UV ?= uv

.PHONY: all reproduce data native competitors figures clean

all: reproduce

data:
	python3 download_streaming_datasets.py

$(LIBSCAR):
	$(MAKE) -C $(REPO_ROOT)/native CC=$(CC) build/libscar_codec.$(SHARED_EXT)

# libscar_codec already exports scar_physics_io & scar_deflate_sha256; do not duplicate-compile PHYSICS_SRCS.
bench_paper01_native: bench_paper01_native.c $(LIBSCAR)
	$(CC) $(CFLAGS) bench_paper01_native.c $(LDFLAGS) -o $@

native: bench_paper01_native
	mkdir -p out
	./bench_paper01_native $(REPO_ROOT) out

competitors:
	$(UV) run --with numpy --with scipy --with scikit-learn python3 bench_paper01_competitors.py

figures:
	$(UV) run --with numpy --with matplotlib python3 generate_paper01_figures.py

# Strictly serialized pipeline (safe under make -jN on a fresh clone)
reproduce:
	$(MAKE) data
	$(MAKE) native
	$(MAKE) competitors
	$(MAKE) figures

clean:
	rm -f bench_paper01_native
	rm -rf out
