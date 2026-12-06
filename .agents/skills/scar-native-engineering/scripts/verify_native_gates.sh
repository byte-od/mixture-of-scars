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

echo "=== [Gate 2/5] CUDA sm_80 Syntax & Type Verification (All 7 .cu TUs) ==="
CU_FILES=(
  src/cuda/e8_substrate.cu
  src/cuda/frontend_f2_scouts.cu
  src/cuda/cayley_mos_grouped.cu
  src/cuda/scache_uscar_rrr.cu
  src/cuda/uvv_titan_engine.cu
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
if grep -rnE '(\.backward\(|torch::|torch\.|autograd::|curand_normal|normal_distribution|\brandn\()' include/ src/ tools/; then
  echo "[FAIL] Forbidden autograd, Gaussian, or PyTorch token detected in native/!" >&2
  exit 1
fi

if [[ "${MODE}" == "--quick" ]]; then
  make clean all test_c99
  find /tmp -maxdepth 1 -name 'scar_*' ! -name 'scar_mps_gpu.lock' -exec rm -rf {} + 2>/dev/null || true
  echo "=== QUICK NATIVE GATES PASSED 100% ==="
  exit 0
fi

echo "=== [Gate 4/5] ASan + UBSan + Alignment + -Werror Build & Suite Execution ==="
rm -rf build_san
mkdir -p build_san
SAN_FLAGS=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined,alignment -fno-sanitize-recover=all -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror -Iinclude)

clang -std=c11 "${SAN_FLAGS[@]}" -dynamiclib -Wl,-install_name,@rpath/libscar_codec.dylib \
  src/c99/scar_codec_simd.c src/c99/scar_container.c src/c99/scar_zarr3_codec.c \
  src/c99/scar_uscar_v2.c src/c99/scar_engine_cpu.c src/c99/scar_lean_cpu.c \
  src/corpus/scar_corpus_ppmi.c -o build_san/libscar_codec.dylib -lm

if [[ "$(uname -s)" == "Darwin" ]] && xcrun -sdk macosx -f metal >/dev/null 2>&1; then
  xcrun -sdk macosx metal -fno-fast-math -Iinclude -c src/metal/scar_infer_shaders.metal -o build_san/scar.air
  xcrun -sdk macosx metallib build_san/scar.air -o build_san/scar.metallib
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
  clang++ -std=c++20 "${SAN_FLAGS[@]}" -fobjc-arc -dynamiclib -Wl,-install_name,@rpath/libscar_metal_infer.dylib \
    src/metal/scar_metal_infer.mm build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/libscar_metal_infer.dylib
  clang -std=c11 "${SAN_FLAGS[@]}" -DSCAR_HAS_METAL=1 src/cli/scar_lean_main.c \
    build_san/libscar_metal_infer.dylib build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/scar_lean_metal -lm
  clang++ -std=c++20 "${SAN_FLAGS[@]}" -fobjc-arc tests/test_metal_phase1.mm \
    build_san/libscar_metal_infer.dylib build_san/libscar_codec.dylib -Wl,-rpath,@loader_path \
    -framework Metal -framework Foundation -o build_san/test_metal_phase1
fi

clang -std=c11 "${SAN_FLAGS[@]}" src/cli/scar_cli.c build_san/libscar_codec.dylib -Wl,-rpath,@loader_path -o build_san/scar-cli -lm
clang -std=c11 "${SAN_FLAGS[@]}" tools/scar_expand_isometric.c build_san/libscar_codec.dylib -Wl,-rpath,@loader_path -o build_san/scar_expand_isometric -lm
clang -std=c11 "${SAN_FLAGS[@]}" tests/test_c99_phase0.c build_san/libscar_codec.dylib -Wl,-rpath,@loader_path -o build_san/test_c99_phase0 -lm
clang -std=c11 "${SAN_FLAGS[@]}" tests/test_scar_lean_native.c build_san/libscar_codec.dylib -Wl,-rpath,@loader_path -o build_san/test_scar_lean_native -lm

./build_san/test_c99_phase0
./build_san/test_scar_lean_native
if [[ "$(uname -s)" == "Darwin" ]]; then
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock ./build_san/test_metal_phase1
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock ./build_san/scar_lean_metal bench --d-model 64 --batch 1 --seq-len 32 --steps 2
fi
rm -rf build_san

echo "=== [Gate 5/5] Production -O3 Build & Execution ==="
make clean all test_c99
if [[ "$(uname -s)" == "Darwin" ]]; then
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock ./build/test_metal_phase1
fi
if command -v nvcc >/dev/null 2>&1; then
  ./build/test_titan_cuda
fi
find /tmp -maxdepth 1 -name 'scar_*' ! -name 'scar_mps_gpu.lock' -exec rm -rf {} + 2>/dev/null || true
echo "=== ALL SOVEREIGN NATIVE GATES PASSED 100% ==="
