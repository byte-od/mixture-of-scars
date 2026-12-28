# Single-command reproducibility suite for Paper 0:
#   "Unified Numerical Operators for Finite-Precision Geometry"
# Safe under `make -j`. Zero Python/third-party deps in native/ or C11 harness;
# Python 3 + matplotlib is used solely to render vector PDF figures from TSVs.

CC ?= cc
UV ?= uv
PYTHON ?= python3
REPO_ROOT := $(abspath ../../..)
NATIVE_INC := $(REPO_ROOT)/native/include
NATIVE_BUILD := $(REPO_ROOT)/native/build
NATIVE_HEADERS := $(wildcard $(NATIVE_INC)/core/*.h $(NATIVE_INC)/core/*.inc $(NATIVE_INC)/codec/*.h)

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SHARED_EXT := dylib
  RPATH_FLAG := -Wl,-rpath,$(NATIVE_BUILD)
else
  SHARED_EXT := so
  RPATH_FLAG := -Wl,-rpath,$(NATIVE_BUILD)
endif

LIBSCAR_CORE := $(NATIVE_BUILD)/libscar_core.$(SHARED_EXT)
LIBSCAR := $(NATIVE_BUILD)/libscar_codec.$(SHARED_EXT)
CFLAGS := -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -I$(NATIVE_INC)/core -I$(NATIVE_INC)/codec
LDFLAGS := -L$(NATIVE_BUILD) $(RPATH_FLAG) -lscar_codec -lscar_core -lm

.PHONY: all reproduce native figures clean

all: reproduce

# Strictly serialized pipeline (safe under `make -j`; always executes fresh C11 suite)
reproduce:
	rm -f out/exp1_2e_bit_exact.tsv
	$(MAKE) native
	$(MAKE) figures

# Linearly serialized sub-make targets (safe under make -jN on a fresh clone)
$(LIBSCAR_CORE):
	$(MAKE) -C $(REPO_ROOT)/native CC=$(CC) build/libscar_core.$(SHARED_EXT)

$(LIBSCAR): $(LIBSCAR_CORE)
	$(MAKE) -C $(REPO_ROOT)/native CC=$(CC) build/libscar_codec.$(SHARED_EXT)

bench_paper0_math: bench_paper0_math.c $(NATIVE_HEADERS) $(LIBSCAR) $(LIBSCAR_CORE)
	$(CC) $(CFLAGS) -o $@ bench_paper0_math.c $(LDFLAGS)

out/exp1_2e_bit_exact.tsv: bench_paper0_math
	mkdir -p out
	./bench_paper0_math out

native: out/exp1_2e_bit_exact.tsv

figures: out/exp1_2e_bit_exact.tsv
	@if command -v $(UV) >/dev/null 2>&1; then \
		$(UV) run --with numpy --with matplotlib python3 generate_paper0_figures.py --out-dir out --fig-dir ../figures; \
	else \
		$(PYTHON) generate_paper0_figures.py --out-dir out --fig-dir ../figures; \
	fi

clean:
	rm -rf bench_paper0_math out
