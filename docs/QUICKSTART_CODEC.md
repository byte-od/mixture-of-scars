# ScarCodec 60-Second Scientific Quickstart

> **Language / Idioma:** **English** · [Português (PT-BR)](./QUICKSTART_CODEC.pt.md)

Benchmark or compress **your own `.fits`, `.nc` (NetCDF-3 Classic), `.npy` (v1/v2/v3), or raw `float32` `.bin`** arrays in one command — **zero Python, zero external libraries, zero third-party dependencies** (`Apache-2.0`).

> **Published Reference & Reproducibility:**
> - **Paper 1 (Scientific Codec, 25 Public Archives 1992–2026):** DOI [`10.5281/zenodo.25297999`](https://doi.org/10.5281/zenodo.25297999)
> - **Paper 0.1 ($O(1)$ Constant-RAM Streaming `SCache`):** DOI [`10.5281/zenodo.25308166`](https://doi.org/10.5281/zenodo.25308166)
> - **Software Archive (`v7.2.0`):** DOI [`10.5281/zenodo.25393860`](https://doi.org/10.5281/zenodo.25393860)

---

## 1. Build in 10 Seconds (macOS or Linux)

```bash
# Option A: Bare clang/gcc + make (zero CMake required)
make -C native c99          # Linux (x86_64 AVX2/FMA or ARM64)
make -C native all          # macOS Apple Silicon (C11 SIMD + Apple Metal Zero-Copy)

# Option B: CMake + system/user install + pkg-config
cmake -S native -B build_scar -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build_scar -j
cmake --install build_scar
```

---

## 2. Benchmark Your Own Scientific File (`scar-cli bench-file`)

`scar-cli` auto-detects **FITS** (Primary HDU + MEF `IMAGE`/`SCI`, `BITPIX -32/-64/8/16/32`), **NetCDF-3 Classic** (`CDF\x01`/`CDF\x02`), and **`.npy`** (`v1.0/v2.0/v3.0`, `b1/i1/u1/i2/u2/i4/u4/i8/u8/f2/f4/f8`, LE/BE) by magic bytes, runs full encode + CRC32-verified decode, reports compression ratio, finite RMSE / Rel-RMSE / $L_\infty$ MaxAbs / SNR, raw `NaN` preservation and zero-bleed isolation, and benchmarks **$O(1)$ random block gather** (`SC2DSCAR v2`) or **voxel spectral strip read** (`SCARNDv1`).

### Astronomy & Space Telescopes (2D/3D FITS — Raw `NaN` Safe!)
```bash
# 2D FITS image (e.g., JWST MIRI, eROSITA DR1, Spitzer, Bolocam) — D4 VQ4 default:
./native/build/scar-cli bench-file your_image.fits

# Optional zero-dep 3-panel visual comparison PNG ([Original | Reconstructed | |Error|], asinh, NaNs in cyan, auto FITS/CF origin=lower; pass --preview-flip-y to invert):
./native/build/scar-cli bench-file your_image.fits --preview-png preview.png

# Higher compression ratio with Gosset E8 lattice (1.000 bpw):
./native/build/scar-cli bench-file your_image.fits --codec e8

# Strict L_inf absolute error bound (0 violations guaranteed) + save container:
./native/build/scar-cli bench-file your_image.fits --abs-tol 1e-3 --out your_image.scar

# Strict 0-ULP bitwise exact lossless (0-ULP float32; preserves -0.0, NaN, sNaN, +-Inf on .npy/.bin; FITS undefined pixels as NaN):
./native/build/scar-cli bench-file your_image.fits --lossless

# 3D spectral cube (e.g., JWST MRS IFU, radio spectral cube) — SCARNDv1 + O(k_spec) strip:
./native/build/scar-cli bench-file your_cube_3d.fits --spectral-rank 16
```

### Ocean, Climate & Earth Observation (NetCDF-3 Classic `.nc`)
```bash
# Auto-selects the largest numeric data variable (deprioritizing 1D coordinate axes):
./native/build/scar-cli bench-file noaa_oisst_v21_ltm_1991_2020.nc

# Or specify the exact variable name and spectral rank:
./native/build/scar-cli bench-file ocean_sst.nc --var sst --spectral-rank 6 --codec d4
```

### X-Ray / CT / Ultrasound / Industrial NDT (`.npy` or raw `float32` `.bin`)
```bash
# Direct .npy array (1D, 2D, 3D, or 4D; float16/32/64 or int8..64 / uint8..64):
./native/build/scar-cli bench-file scan_slice.npy --codec d4

# Raw float32 binary with explicit 2D shape:
./native/build/scar-cli bench-file detector_frame.bin --rows 1024 --cols 2048 --codec e8
```

> **Note on HDF5 / NetCDF-4 (`.h5`/`.nc4`), DICOM, and TIFF:** Native dynamic filter plugins (`HDF5 H5Z`, `LibPressio`) are planned for a follow-up wave based on community demand. `scar-cli` detects HDF5/NetCDF-4 and CDF-5 magic headers and fails closed (never misinterpreting them as raw binary); to benchmark an array from `.h5`/`.nc4`/DICOM/TIFF today, export it to `.npy` or raw `float32` `.bin` and pass it directly to `scar-cli bench-file`.

---

## 3. Compress, Inspect, $O(1)$ Gather & Decompress

```bash
# Compress a 2D FITS/NPY file directly into an O(1)-seekable SC2DSCAR v2 container:
./native/build/scar-cli compress your_image.fits out.scar --codec d4 --max-spikes 0

# Inspect CRC32, dimensions, codec mode, and spike count:
./native/build/scar-cli info out.scar

# O(1) random read of a single 64-float row strip (zero full-array decode!):
./native/build/scar-cli gather out.scar strip_64f.bin --row 128 --col-block 4

# Decompress back to raw float32 binary:
./native/build/scar-cli decompress out.scar reconstructed_f32.bin

# Zarr v3 (SZR6 v2) container (also handles 3D/4D arrays with shape[0] > 2048):
./native/build/scar-cli compress your_volume.npy out.szr6 --zarr --abs-tol 1e-4
```

---

## 4. Link from C / C++ via `pkg-config`

After installing with CMake (`cmake --install`), compile against `libscar_codec` directly:

```c
// example.c
#include "scar_scientific_codec.h"
#include "scar_physics_lab.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    ScarPhysicsTensorF32 t;
    if (scar_io_load_scientific_array_f32(argv[1], NULL, 0, &t, NULL, NULL, 0) != 0 || t.ndim != 2) {
        scar_physics_tensor_free(&t);
        fprintf(stderr, "Provide a 2D FITS, NetCDF-3, or .npy file.\n");
        return 1;
    }
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.max_point_spikes = 0; // lossy scientific mode (use cfg.exact_lossless = 1 for 0-ULP)

    size_t cap = scar_sci2d_max_encoded_bytes((uint32_t)t.shape[0], (uint32_t)t.shape[1], &cfg);
    uint8_t* blob = (uint8_t*)malloc(cap);
    size_t nbytes = scar_sci2d_encode_to_buf(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], &cfg, NULL, blob, cap);

    // Zero-copy O(1) random block gather (row 0, col_block 0 -> 64 floats)
    ScarBlockViewV6 view;
    float blk64[64];
    if (nbytes > 0 && scar_block_view_v6_bind(blob, nbytes, 1, &view) == 0 &&
        scar_v6_read_2d_block_o1(&view, 0, 0, blk64) == 0) {
        printf("Encoded %zu B -> %zu B (%.2fx) | blk64[0]=%g\n",
               t.numel * sizeof(float), nbytes, (double)(t.numel * sizeof(float)) / (double)nbytes, blk64[0]);
    }
    free(blob);
    scar_physics_tensor_free(&t);
    return 0;
}
```

```bash
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig:$HOME/.local/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
cc -std=c11 -O3 example.c $(pkg-config --cflags --libs scar_codec) -Wl,-rpath,"$(pkg-config --variable=libdir scar_codec)" -o example
./example your_image.fits
```

---

## 5. Offline Adversarial Suite, Constant-RAM $O(1)$ Streaming (`SCache`) & Public Benchmark Suite

- **Run the Offline Adversarial Suite (Zero Downloads — `22` Gates, `48,127` Deterministic Assertions):**
  ```bash
  (cd native && ./build/test_scar_scientific_adversarial)
  ```
- **Verify the 25-Archive Paper 1 Suite:**
  ```bash
  python3 paper_latex/paper1_scientific_scarcodec/reproducibility/download_archives.py
  make -C native -f Makefile.physics clean gates
  ```
- **Constant-RAM Streaming Telemetry (`ScarPhysicalSCacheO1`, $\Delta\text{bytes} = 0$):** See [`native/include/codec/scar_scientific_codec.h`](../native/include/codec/scar_scientific_codec.h) and [`paper_latex/paper0_1_o1_streaming_engine/reproducibility/`](../paper_latex/paper0_1_o1_streaming_engine/reproducibility/).
- **Honest Scope & Limitations:** For smooth, finite, unmasked arrays where random $O(1)$ block seek and built-in bitmask isolation are not required, entropy-coded full-chunk codecs (`SZ3`, `SPERR`) achieve higher global rate-distortion; `ScarCodec` targets workflows that need **self-contained $O(1)$ row-strip/voxel access, built-in `NaN`/coastal zero isolation in a single `mmap` file, zero external dependencies, or oblique narrowband interference suppression**.
