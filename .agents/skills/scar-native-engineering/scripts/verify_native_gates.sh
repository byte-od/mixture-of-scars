#!/usr/bin/env zsh
# .agents/skills/scar-native-engineering/scripts/verify_native_gates.sh
# Gate automatizado soberano para native/ (Headers C11/C++20, CUDA sm_80, Auditoria Estática, ASan/UBSan e Metal -O3)

set -euo pipefail
setopt null_glob

SCRIPT_DIR="${0:A:h}"
REPO_ROOT="${SCRIPT_DIR:h:h:h:h}"
[[ -d "${REPO_ROOT}/native" ]] || REPO_ROOT="$(pwd)"
NATIVE_DIR="${REPO_ROOT}/native"
CUDA_STUB="${SCRIPT_DIR:h}/resources/cuda_stub"
MODE="${1:---full}"

cd "${NATIVE_DIR}"

echo "=== [Gate 1/5] Headers C11 & C++20 (-Wall -Wextra -Wconversion -Wshadow -Werror) ==="
for h in include/*.h; do
  clang -std=c11 -x c-header -Iinclude -Wall -Wextra -Wconversion -Wshadow -Werror -fsyntax-only "$h"
  clang++ -std=c++20 -x c++-header -Iinclude -Wall -Wextra -Wconversion -Wshadow -Werror -fsyntax-only "$h"
done
if [[ "$(uname -s)" == "Darwin" ]]; then
  clang++ -std=c++20 -x objective-c++-header -fobjc-arc -Iinclude -Isrc/metal \
    -Wall -Wextra -Wconversion -Wshadow -Werror -ffp-contract=off -fsyntax-only src/metal/scar_metal_loader.h
fi

echo "=== [Gate 2/5] CUDA sm_80 Syntax & Type Verification (All 8 .cu TUs) ==="
CU_FILES=(
  src/cuda/e8_substrate.cu
  src/cuda/frontend_f2_scouts.cu
  src/cuda/cayley_mos_grouped.cu
  src/cuda/scache_uscar_rrr.cu
  src/cuda/uvv_titan_engine.cu
  src/cuda/scar_scientific_cuda.cu
  src/cuda/scar_train_main.cu
  tests/test_titan_cuda.cu
)
if command -v nvcc >/dev/null 2>&1; then
  make -j4 c99
  make -j8 cuda
else
  for cu in "${CU_FILES[@]}"; do
    clang++ -std=c++20 -x cuda --cuda-gpu-arch=sm_80 --cuda-device-only -nocudainc -nocudalib -D__CUDACC__ \
      -I"${CUDA_STUB}" -Iinclude -Isrc/cuda -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only "$cu"
    clang++ -std=c++20 -x cuda --cuda-gpu-arch=sm_80 --cuda-host-only -nocudainc -nocudalib -D__CUDACC__ \
      -I"${CUDA_STUB}" -Iinclude -Isrc/cuda -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only "$cu"
  done
fi

echo "=== [Gate 3/5] Static Sovereignty Audit (Zero-Autograd / Zero-Gaussian / Zero-Legacy) ==="
if grep -rnE '(\.backward\(|torch::|torch\.|autograd::|curand_normal|normal_distribution|\brandn\(|\berfc?f?\(|\bexpf?\(-)' include/ src/ tools/ tests/; then
  echo "[FAIL] Forbidden autograd, Gaussian, or PyTorch token detected in native/!" >&2
  exit 1
fi
if grep -rnE '\b(ScarGhostArenaHeaderMirror|ScarGhostArenaHeader2|TestGhostArenaHdr|LocalGjHdr)\b' tests/; then
  echo "[FAIL] Duplicate GhostArena mirror header struct detected in tests/ — use canonical ScarGhostArenaHeader!" >&2
  exit 1
fi
if grep -rnE '(\bO_TRUNC\b|\bfopen\s*\([^,]+,\s*"[wa])' include/ src/ tools/; then
  echo "[FAIL] Non-atomic O_TRUNC or write-mode fopen() detected in native/{include,src,tools}/ — use scar_write_buffer_atomic / scar_open_unique_tmp_fd!" >&2
  exit 1
fi

if [[ "${MODE}" == "--quick" ]]; then
  make clean all test_c99
  find /tmp -maxdepth 1 -name 'scar_*' ! -name 'scar_mps_gpu.lock' -exec rm -rf {} + 2>/dev/null || true
  echo "=== QUICK NATIVE GATES PASSED 100% ==="
  exit 0
fi

echo "=== [Gate 4/5] ASan + UBSan + Alignment + -Werror Build & Suite Execution ==="
trap 'rm -rf "${NATIVE_DIR}/build_san"' EXIT
rm -rf build_san
mkdir -p build_san
SAN_FLAGS=(-O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=address,undefined,alignment -fno-sanitize-recover=all -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror -Iinclude)

if [[ "$(uname -s)" == "Darwin" ]]; then
  SAN_SHARED_EXT="dylib"
  SAN_CODEC_LINK=(-dynamiclib -Wl,-install_name,@rpath/libscar_codec.dylib)
  SAN_RPATH=(-Wl,-rpath,@loader_path)
  SAN_HOST_LIBS=(-lm)
else
  SAN_SHARED_EXT="so"
  SAN_CODEC_LINK=(-shared -Wl,-soname,libscar_codec.so)
  SAN_RPATH=(-Wl,-rpath,'$ORIGIN')
  SAN_HOST_LIBS=(-lm -lpthread)
fi

clang -std=c11 "${SAN_FLAGS[@]}" "${SAN_CODEC_LINK[@]}" \
  src/c99/scar_codec_simd.c src/c99/scar_operator_core.c src/c99/scar_container.c src/c99/scar_zarr3_codec.c \
  src/c99/scar_uscar_v2.c src/c99/scar_engine_cpu.c src/c99/scar_lean_cpu.c \
  src/c99/scar_scientific_2d.c src/c99/scar_scientific_nd_zarr.c src/c99/scar_scientific_scache_proj.c \
  src/physics/scar_deflate_sha256.c src/physics/scar_physics_io.c src/physics/scar_physics_dsp_synth.c \
  src/corpus/scar_corpus_ppmi.c -o "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_HOST_LIBS[@]}"

if [[ "$(uname -s)" == "Darwin" ]] && xcrun -sdk macosx -f metal >/dev/null 2>&1; then
  xcrun -sdk macosx metal -fno-fast-math -Iinclude -c src/metal/scar_infer_shaders.metal -o build_san/scar.air
  xcrun -sdk macosx metallib build_san/scar.air -o build_san/scar.metallib
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
  clang++ -std=c++20 "${SAN_FLAGS[@]}" -fobjc-arc -dynamiclib -Wl,-install_name,@rpath/libscar_metal_infer.dylib \
    src/metal/scar_metal_infer.mm src/metal/scar_scientific_metal.mm build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/libscar_metal_infer.dylib
  clang -std=c11 "${SAN_FLAGS[@]}" -DSCAR_HAS_METAL=1 src/cli/scar_lean_main.c \
    build_san/libscar_metal_infer.dylib build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/scar_lean_metal -lm
  clang++ -std=c++20 "${SAN_FLAGS[@]}" -fobjc-arc tests/test_metal_phase1.mm \
    build_san/libscar_metal_infer.dylib build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/test_metal_phase1
  clang -std=c11 "${SAN_FLAGS[@]}" -DSCAR_HAS_METAL=1 tests/test_scar_scientific_adversarial.c \
    build_san/libscar_metal_infer.dylib build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/test_scar_scientific_adversarial -lm
  clang -std=c11 "${SAN_FLAGS[@]}" -DSCAR_HAS_METAL=1 tools/scar_physics_bench.c \
    build_san/libscar_metal_infer.dylib build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/scar-physics-bench -lm
else
  clang -std=c11 "${SAN_FLAGS[@]}" tests/test_scar_scientific_adversarial.c \
    "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_RPATH[@]}" -o build_san/test_scar_scientific_adversarial "${SAN_HOST_LIBS[@]}"
  clang -std=c11 "${SAN_FLAGS[@]}" tools/scar_physics_bench.c \
    "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_RPATH[@]}" -o build_san/scar-physics-bench "${SAN_HOST_LIBS[@]}"
fi

clang -std=c11 "${SAN_FLAGS[@]}" src/cli/scar_cli.c "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_RPATH[@]}" -o build_san/scar-cli "${SAN_HOST_LIBS[@]}"
clang -std=c11 "${SAN_FLAGS[@]}" src/cli/scar_lean_main.c "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_RPATH[@]}" -o build_san/scar_lean_cpu "${SAN_HOST_LIBS[@]}"
clang -std=c11 "${SAN_FLAGS[@]}" tools/scar_expand_isometric.c "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_RPATH[@]}" -o build_san/scar_expand_isometric "${SAN_HOST_LIBS[@]}"
clang -std=c11 "${SAN_FLAGS[@]}" tests/test_c99_phase0.c "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_RPATH[@]}" -o build_san/test_c99_phase0 "${SAN_HOST_LIBS[@]}"
clang -std=c11 "${SAN_FLAGS[@]}" tests/test_scar_lean_native.c "build_san/libscar_codec.${SAN_SHARED_EXT}" "${SAN_RPATH[@]}" -o build_san/test_scar_lean_native "${SAN_HOST_LIBS[@]}"

./build_san/test_c99_phase0
./build_san/test_scar_lean_native
if [[ "$(uname -s)" == "Darwin" ]]; then
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock ./build_san/test_metal_phase1
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock ./build_san/test_scar_scientific_adversarial
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock ./build_san/scar_lean_metal bench --d-model 64 --batch 1 --seq-len 32 --steps 2
else
  ./build_san/test_scar_scientific_adversarial
fi
./build_san/scar-physics-bench gather-bench --rows 64 --cols 128 --iters 200
if ./build_san/scar-physics-bench gather-bench --bad-flag 2>/dev/null; then echo "[FAIL] scar-physics-bench accepted unknown flag!" >&2; exit 1; fi
if ./build_san/scar-physics-bench gather-bench --rows 0 2>/dev/null; then echo "[FAIL] scar-physics-bench accepted --rows 0!" >&2; exit 1; fi
if [[ -f "../data/public_physical_benchmarks/spitzer_irac.fits" ]]; then
  ./build_san/scar-physics-bench verify-sha256 --data-dir ../data/public_physical_benchmarks
elif [[ "${SCAR_REQUIRE_PHYSICS_CORPUS:-0}" == "1" ]]; then
  echo "[FAIL] SCAR_REQUIRE_PHYSICS_CORPUS=1 but ../data/public_physical_benchmarks/spitzer_irac.fits is missing!" >&2
  exit 1
fi
rm -rf build_san

echo "=== [Gate 5/5] Production -O3 Build & Execution ==="
make clean all test_c99
if [[ "$(uname -s)" == "Darwin" ]]; then
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock ./build/test_metal_phase1
fi
./build/scar-physics-bench gather-bench --rows 64 --cols 128 --iters 200
if command -v nvcc >/dev/null 2>&1; then
  make -j8 cuda
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    ./build/test_titan_cuda
  else
    echo "[INFO] nvcc present without active NVIDIA GPU (nvidia-smi -L unavailable); CUDA binaries compiled, skipping ./build/test_titan_cuda execution."
  fi
fi
find /tmp -maxdepth 1 -name 'scar_*' ! -name 'scar_mps_gpu.lock' -exec rm -rf {} + 2>/dev/null || true
echo "=== ALL SOVEREIGN NATIVE GATES PASSED 100% ==="
