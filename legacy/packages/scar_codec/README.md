# `scar_codec` (`v6.5.0`) — Hardened Zero-PyTorch C99/SIMD Biorthogonal Lattice Codec, Zarr/FITS Cube Engine & Constant-Memory Dual Telemetry Library

[![License: MIT](https://img.shields.io/badge/License-MIT%20(Code)%20%7C%20CC--BY--4.0%20(Report)-blue.svg)](../LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero PyTorch Required](https://img.shields.io/badge/Dependencies-NumPy%20%2B%20Auto%20C99%2FSIMD%20(PyTorch%20Optional)-0d9488.svg)](numpy_engine.py)
[![C/SIMD Speed](https://img.shields.io/badge/O(1)%20Block%20Read-0.44%20%C2%B5s%20Batched%20%7C%201.9%20%C2%B5s%201--Call%20mmap-16a34a.svg)](c_kernels.c)
[![Zenodo Preprint v3.0](https://img.shields.io/badge/Zenodo%20Preprint%20v3.0-10%20Archives%20%7C%20Biorthogonal%20%7C%20SZ3%2FSPERR%20%7C%20E8-0284c7.svg)](../zenodo_deposit_scarcodec_v3_0/ScarCodec_v6_3_Biorthogonal_10Archives_Preprint_v3.0.pdf)
[![JOSS Paper](https://img.shields.io/badge/JOSS%20Submission%20Ready-paper%2Fpaper.md-7c3aed.svg)](../paper/paper.md)

`scar_codec` (`v6.5.0`) implements the five pure mathematical operators of **Mixture of Scars (`MoS`)** and **`SCache` $\mathcal{O}(1)$** as a standalone, **neural-network-free** scientific array, storage, and black-box telemetry library (`0` dependency on `transformers`, `0` trained weights, `0` Gaussian functions):

1. **Multiplierless Orthonormal `FWHT-64` + Channel Equilibration (`d_eq_f16`):** Spreads localized shock energy isotropically across 64-element blocks using addition/subtraction butterflies only.
2. **`2 KB` SRAM $D_4/D_4^*$-Seeded `LUT256` & `1.000 bpw` Conway–Sloane Gosset $E_8$ Quantizers with Hard-Pinned Vacuum (`0x00`):** Guarantees exact `0.0` reconstruction on `Gate G0` pure-zero 64-float blocks (`scales_f16 == 0.0`), paired with an **$\mathcal{O}(1)$ popcount-indexed sparse mixed-block exact-zero policy (`preserve_exact_zeros='auto' | True | False`, Option B)**.
3. **Biorthogonal Smooth–Shock–Lattice Decoupling (`biorthogonal=True`, $\Delta = +0\text{ B}$) & Sub-Microsecond $\mathcal{O}(1)$ Reads:** Alternating coupled projections across `INT4` low-rank factors, lattice blocks, and sparse shocks (`~0.44 µs/block` batched C99 gather; `~1.9 µs` single-call `ScarMmapFile.read_block_o1` including Python `ctypes` FFI, competitive with `~1.84 µs` `4×64` tile-chunked `ZFP` and `1,160×–4,930×` faster than `SZ3`/`SPERR`).
4. **Behrens–Scharf Oblique Interference Nulling (`BiorthogonalObliqueProjectorNumPy`, $P_{\text{biorth}} = \mathbf{I} - \mathbf{U}_J \widetilde{\mathbf{U}}_J^\top$):** Temporal-orthogonal out-of-signal jammer estimation (`C V_{\perp, 1:r_J}`) cancels `-60 dB` (`1,000×`) oblique jammers (`31.8°`) with **`100%` target amplitude retention (`cos = 1.0000`)** even when `100×` desired signal is active during calibration.
5. **Constant-Memory `SurpriseGatedAnomalySCacheNumPy` (`34,816 B` = `34.8 KB`, $\Delta = 0\text{ B}$, `0` Dead Bytes):** Fixed-footprint dual subspace + Widrow-Hoff black-box recorder with stationary variance-step tracking, Grassmannian anti-lockout slot replacement, and observability-regularized partial-cue recall (`~18 µs` C99 Cholesky query).

![ScarCodec v6.5 Biorthogonal Evaluation Across 10 Public Scientific Archives & 2026 SOTA](../zenodo_deposit_scarcodec_v3_0/scarcodec_v6_3_biorthogonal_10archives_v3_0_hero.png)

---

## 1. Exact Zero-Mask Policy (`preserve_exact_zeros='auto' | True | False` — Option B)

Scientific grids exhibit two fundamentally different kinds of `0.0` values: **physical boundary masks** (continental land masks at `0.0 °C`, seasonal polar sea-ice shelves at `0.0 °C`, dry rainfall regions, unexposed FITS borders) versus **isolated zero-crossings** in continuous oscillatory waves (seismograms, ECG/EEG, gravitational-wave strain). `ScarCodec v6.5.0` handles both cleanly via `preserve_exact_zeros` across `NumPyVQ4ScarCodec`, `ScarCodecE8`, `ScarCodecND`, `PhysicalVQ4ScarCodec`, and `ScarZarrCodec`:

| Mode | Activation Criterion | Binary Representation (`FLAG_HAS_ZERO_MASK = 64`) | Overhead & Reconstruction Guarantee |
| :--- | :--- | :--- | :--- |
| **`"auto"` (Default — Option B)** | Uncovered finite `0.0`s outside `Gate G0` / `zero_fiber` occupy **`>= 0.5%`** (`and >= 4` elements) **AND** form at least one **contiguous run of `>= 4` adjacent zeros** along any true tensor axis | `O(1)` popcount-indexed sparse mixed-block stream `[dir_u64 \| prefix_u64 \| masks_u64]` (`0` mask words for `Gate G0` pure `{0.0, NaN}` blocks or pure non-zero blocks; `8 B` per mixed boundary block) | **Exact `0.00000` (`0-ULP`)** across `100%` of 2D coastal land masks (`NOAA OISST`), 3D seasonal sea-ice shelves (`ScarCodecND`), and `ROSAT`/`Bolocam` sky masks; **`+0 B` overhead** on oscillatory waves (`LIGO`, `Tohoku`, `MIT-BIH`, `PhysioNet`, `Spitzer`, `FCRAO`). |
| **`True`** | At least `1` finite `0.0` falls inside a mixed/uncovered block | Same `O(1)` hardware `POPCNT` rank-indexed stream (`1` bit test + `1` `popcount64` in `c_kernels.c`) | Forces **exact `0.0f`** at every finite zero coordinate even for isolated single-sample zero crossings. |
| **`False`** | Disabled (`zero_mask_u64 = None`) | `+0 B` (`FLAG_HAS_ZERO_MASK` cleared) | Only `Gate G0` pure-zero 64-float blocks (2D) and `zero_fiber_u64` all-channel zero fibers (3D) lock to `0.0`; maximizes ultra-low-rate `1.000 bpw` `Gosset E8` compression (`17.10×` on `ROSAT` vs. `13.91×` with `'auto'`). |

Before `FWHT-64`, `ASVD`, or `Tucker` projection, masked zero regions inside mixed blocks are smoothly infilled using `float64`-safe local scanline medians (including nearest-valid-latitude propagation across Antarctica in 3D `ScarCodecND`, lowering 3D `NOAA OISST` ocean RMSE to **`0.2117 °C`** vs. `1.0213 °C` `ZFP`), eliminating coastline Gibbs cliffs before restoring exact `0.0f` (followed by `nan_mask_u64` when `preserve_nan=True`).

---

## 2. Audited Results on 10 Official Public Scientific Archives (`SHA-256` Verified, Zero Synthetic Data)

Evaluated with unmodified `scar_codec v6.5.0` ([`../results/scar_codec_full_biorthogonal_physics_v6_2_audit.json`](../results/scar_codec_full_biorthogonal_physics_v6_2_audit.json) and [`../results/scar_codec_v6_3_forensic_real_data_audit.json`](../results/scar_codec_v6_3_forensic_real_data_audit.json); `16` `SHA-256`-verified files across `10` archives):

| Public Archive (`SHA-256` Verified) | Physical Domain | `ScarCodec v6.5` Ratio | Audited Empirical Result & Candid SOTA Comparison |
| :--- | :--- | :---: | :--- |
| **`NOAA PSL OISST v2`** (`[12, 180, 360]` + Land Mask) | 3D global ocean SST + coastal/seasonal masks | **`21.47×` 3D Tucker** | **`0.2117 °C` ocean RMSE** (`4.82×` lower than matched 3D `ZFP` at `1.0213 °C`), **`0.00000 °C` bleed across `100%` of all continents** in both 2D (`VQ4`/`E8`) and 3D (`vs 0.035 °C SZ3`, `0.073 °C SPERR`), plus `0.00000 °C` seasonal sea-ice bleed. |
| **`CSO Bolocam Sgr A* 1.1 mm`** (`FITS`) | Submillimeter Galactic Center (`[638, 640]`, HDR `217×`) | **`11.22×` VQ4 / `19.08×` E8** (`preserve_nan=True`: `12.3×`) | **`0.0026 Jy` bright-core peak error** (`7.5×` lower than `SZ3` `0.0196 Jy`, `12.9×` lower than `SPERR` `0.0335 Jy`, `619×` lower than `ZFP`), with **exact `0.0` vacuum** across all unmapped pixels. |
| **`NASA Spitzer IRAC`** (`FITS`) | Space infrared mosaic (`[513, 1025]`, HDR `968.9×`) | **`11.77×` VQ4 / `21.33×` E8** | **`0.93–1.00 MJy/sr` protostar peak error** (`4.2×` lower than `21.3×` `SPERR` `4.19`, `1,314×` lower than `ZFP`, `2.7×` below `CFITSIO fpack`; `SZ3`/`SPERR` lead smooth diffuse sky RMSE). |
| **`ROSAT All-Sky Survey`** (`Soft X-Ray FITS`) | Soft X-ray sky (`[240, 480]`, `26,100` zero pixels) | **`13.91×` E8 (`auto`) / `17.10×` E8 (`False`)** | Default `'auto'` preserves all `26,100` zero-count pixels at **`0.0000` counts** (`RMSE 19.27`, smaller than `fpack`'s `36.1 KB` floor); pure `1.0 bpw` `E8` (`False`) reaches `17.10×` with `7.80` counts peak error (`< SZ3 17.06`, `< SPERR 24.68`). |
| **`FCRAO 14-m L1448 13CO`** (`3D FITS`) | 3D radio spectral cube (`[53, 105, 105]`) | **`25.85×`** (`54.12×` fast) | **`0.1315 K` 3D RMSE** (`+0.55 dB` over Orth) and **`0.1726 K` top-32 peak error** (`2.64×` lower than matched 3D `ZFP` `0.4555 K`) with true $\mathcal{O}(1)$ `decode_voxel_strip_o1`. |
| **`IRIS / USGS IU.ANMO`** (`Mw 9.1 Tohoku`) | 3-axis broadband seismogram (`3.125M` counts) | **`11.37×` VQ4 / `20.90×` E8** | Lossless `2¹³` scale + `biorthogonal=True` yields **`+8.47 dB` SNR gain** (`RMSE 27,506 → 10,383` counts vs. `83,478` `ZFP`) and **`-38.7%` byte savings** under strict `L_∞ = 5,000`. |
| **`PhysioNet MIT-BIH 119`** (`30-min Holter ECG`) | Dual-lead clinical ECG (`1.30M` samples, `444` PVCs) | **`13.19×` VQ4 / `2.10×` IEC ±50 µV** | **`-25.27%` byte savings** under IEC 60601-2-47 (`±50 µV`, `0` violations); `34.8 KB` Dual `SCache` recalls Lead-`V1` across all **`321` real PVCs at `cos = 0.9862` (`18.0 µs` query vs. `31.6 µs` `FD` `0.9872`, retaining `48` PVC timestamps vs. `0` in `FD`)**. |
| **`LIGO GW150914`** (`Hanford H1 + Livingston L1`) | Gravitational-wave strain (`4,096 Hz`, `~10⁻¹⁹`) | **`11.91×` VQ4 / `21.98×` E8** | Lossless `2⁻⁷⁶` scale avoids `100%` `FP16` underflow; blind pre-merger $P_\perp$ recovers merger chirp at **`cos = 0.7907`** (`0.7169` oblique $P_{\text{biorth}}$ vs. `-0.0289` unshielded `ZFP`). |
| **`PhysioNet EEGMMIDB`** (`S001R01 → S001R04`) | `64`-ch cortical EEG (`160 Hz` Ag/AgCl) | **`10.47×`** (`34,816 B` `SCache`) | Cross-run $P_\perp$ yields **`+14.63 dB` SNR**; on **`27` real high-surprise cortical anomalies**, `34,816 B` Dual `SCache` recalls `32` odd channels at **`cos = 0.9880`** (beating `Frequent Directions` `0.9781` and Orth `0.9678`). |
| **`NASA Space Shuttle`** (`UCI Statlog ID 148`) | `8` physical radiator sensors (`A2..A9`, `14,500` frames) | Fixed **`5,504 B` / `34,816 B`** ($\Delta = 0\text{ B}$) | Across all **`809` real Class-5 faults**, Dual `SCache` lifts masked recall from **`0.4350` (Orth) to `0.6716`** (beating `Frequent Directions` **`0.6431`**) and captures **`6/6 = 100.0%`** rare bypass-valve fault timestamps (`200× > 0.50%` reservoir). |

---

## 3. Honest Epistemic Scope & Boundary Conditions

- **Single-Call vs. Batched `mmap` Latency & Chunked Baselines:** Single-call `ScarMmapFile.read_block_o1` runs in **`~1.80–1.99 µs`** via the 4-argument `ScarCViewStruct` C99 FFI path, while `decode_blocks_gather_o1` amortizes Python FFI across batches to **`~0.44 µs/block`**. Against fair `4×64` tile-chunked `ZFP` (`~1.84 µs`), single-call `ScarMmapFile` matches `ZFP` speed while adding global `INT4` low-rank scar healing and sparse shock protection, and runs **`4×` faster than `Blosc2` micro-chunks (`7.88 µs`)** and **`1,160×–4,930×` faster than `SZ3`/`SPERR`**.
- **Smooth Uniform-$L_\infty$ vs. Shock/HDR Regimes:** Variable-length predictors/wavelets (`SZ3`, `SPERR`) compress smooth uniform-$L_\infty$ signals tighter (`10×–18×` vs. `2.1×–2.6×` on strict `±50 µV` ECG) and achieve lower diffuse-sky RMSE, trading away sub-`2 µs` $\mathcal{O}(1)$ random block seeks. Similarly, in ultra-low-rate `23.8×` `1.000 bpw` `Gosset E8` on `MIT-BIH` (`256` spikes across `1.3M` samples), least-squares block scaling $\alpha_b^* = \cos\theta_b \|r_b\|_2 / \|q_b\|_2$ lowers global $L_2$ RMSE (`0.2037 → 0.1940 mV`) while trading off unspiked single-sample $L_\infty$ QRS peak amplitude (`1.05 → 2.13 mV`).
- **Rayleigh Quadrature & Oblique Noise Conditioning:** On `IRIS Tohoku` Rayleigh surface waves, vertical `BHZ` and horizontal `BH1/BH2` are $90^\circ$ out of phase (Hilbert quadrature), bounding zero-lag linear cosine (`+0.064` Orth / `+0.061` Biorth vs. `-0.137` `FD`) and yielding lower relative $L_2$ error in damped Orthogonal readout (`1.19` vs. `2.34`). Under oblique projection $P_{\text{biorth}}$, white background noise scales by $1/\sin^2\theta$ (`LIGO` near-orthogonal seismic regime: $P_\perp$ `0.7907` vs. $P_{\text{biorth}}$ `0.7169`; `31.8°` `-60 dB` jammer regime: $P_{\text{biorth}}$ `1.0000` vs. $P_\perp$ `0.279` amplitude).

---

## 4. Quick Start (`PyTorch` & Zero-PyTorch `NumPy` + C99/SIMD APIs)

```python
import torch
from scar_codec import (
    OrthogonalSubspaceProjector,
    PhysicalVQ4ScarCodec,
    SurpriseGatedAnomalySCache,
)

# 1. Compress a 2D scientific field (Option B exact-zero policy + sharp HDR cores) with O(1) block access:
codec = PhysicalVQ4ScarCodec(rank=16, max_point_spikes=64, preserve_exact_zeros="auto")
pkg = codec.encode(field_2d_fp32)
block_64 = codec.decode_block_o1(pkg, row_idx=128, block_idx=2)
recon_full = codec.decode_full(pkg)

# 2. Blind Interference Nulling (calibrated solely from noisy baseline samples):
proj = OrthogonalSubspaceProjector.fit_from_interference_calibration(noisy_baseline, subspace_rank=4)
clean_signal = proj.project_clean(heldout_recording)

# 3. Constant-Space O(1) Black-Box Telemetry Recorder (34,816 B fixed forever, Delta = 0 B):
scache = SurpriseGatedAnomalySCache(channels=64, surprise_threshold=4.2)
for t, sensor_frame in enumerate(mission_stream):
    scache.ingest(sensor_frame, timestamp=t)

reconstructed = scache.recall_from_partial_cue(partial_frame, observed_mask=known_channels_bool, biorthogonal=True)
delta_shock = scache.query_associative(masked_deviation_cue)
```

### Zero-PyTorch `NumPy` + C99/SIMD `.scar` `mmap` & `Zarr` Plugin

```python
import numpy as np
from scar_codec import (
    BiorthogonalObliqueProjectorNumPy,
    NumPyVQ4ScarCodec,
    ScarCodecE8,
    ScarCodecND,
    ScarMmapFile,
    ScarZarrCodec,
    SurpriseGatedAnomalySCacheNumPy,
    save_scar_file,
)

# 1. Zero-PyTorch C99/SIMD + Option B exact-zero mask + deterministic L_inf bound + OS mmap:
pkg = NumPyVQ4ScarCodec(rank=16, abs_tolerance=0.05, preserve_exact_zeros="auto").encode(field_2d_np)
save_scar_file(pkg, "archive.scar")
with ScarMmapFile("archive.scar") as mf:  # verify_crc=True by default!
    strip64 = mf.read_block_o1(row_idx=64, block_idx=2)              # ~1.9 us 1-call mmap!
    batch = mf.read_blocks_gather_o1(rows=[0, 10], blocks=[1, 3])    # ~0.44 us/block batched!

# 2. Gosset E8 (`1.000 bpw`), 3D Spectral-Tucker Cubes (`ScarCodecND`) & Zarr (`SZR6` CRC32):
pkg_e8 = ScarCodecE8(rank=8, preserve_exact_zeros="auto").encode(field_2d_np)
pkg_3d = ScarCodecND(spectral_rank=18, spatial_scar_rank=16, biorthogonal=True).encode(cube_3d_np)
voxel_strip = ScarCodecND.decode_voxel_strip_o1(pkg_3d, v_chan=10, spatial_block_idx=4)
zarr_chunk = ScarZarrCodec(mode="vq4", abs_tolerance=1e-4, preserve_exact_zeros="auto").encode(arr_any_dtype)

# 3. Calibrated Oblique Jammer Nulling (`C V_{perp}`) & Fixed 34,816 B Dual SCache:
proj = BiorthogonalObliqueProjectorNumPy.fit_from_interference_calibration(calib_run, signal_prior_u, subspace_rank=2)
clean = proj.project_clean(observation)
scache = SurpriseGatedAnomalySCacheNumPy(channels=64, surprise_threshold=3.5)
```
