# Deep Adversarial Scientific, Mathematical & Security Audit — `ScarCodec v6.3.0`

> **Scientific Mandate:** Zero speculation. Every assertion below is proven via (1) exact source-code inspection (`scar_codec/`), (2) closed-form mathematical derivation, and (3) deterministic, zero-Gaussian (`AGENTS.md` §5 compliant) empirical execution in [`audit_scar_codec_v6_3.py`](audit_scar_codec_v6_3.py) and [`test_adversarial_scar_codec_v6_3.py`](test_adversarial_scar_codec_v6_3.py) ([`results/scar_codec_v6_3_adversarial_telemetry.json`](results/scar_codec_v6_3_adversarial_telemetry.json)).

---

## 1. Packaging, CI & Zenodo `v3.0` Replication Archive Defects

1. **`ScarCodec_v6_3_Replication_v3.0.zip` Cannot Execute Its Own CI or Reproduce 5 of 10 Archives:**
   - Packaged [`.github/workflows/scar_codec_ci.yml`](../.github/workflows/scar_codec_ci.yml) (`L63`) invokes [`tests/test_biorthogonal_v7_3_and_codec.py`](../tests/test_biorthogonal_v7_3_and_codec.py) (`L16`: `from scar_field import ...`), yet `scar_field/` is omitted from `ScarCodec_v6_3_Replication_v3.0.zip` (`ModuleNotFoundError` on clean checkout).
   - The replication zip excludes raw data (`26.23 MB`) and omits [`scripts/benchmark_scar_codec_expanded_real_physics_v2_0.py`](../scripts/benchmark_scar_codec_expanded_real_physics_v2_0.py), which is the downloader for `LIGO GW150914`, `IRIS Tohoku`, `MIT-BIH 119`, `NOAA OISST v2`, and `ROSAT`. Running [`benchmark_physics_lab_full_biorthogonal_v6_2.py`](../scripts/benchmark_physics_lab_full_biorthogonal_v6_2.py) or [`benchmark_scar_codec_v6_3_forensic_real_data.py`](../scripts/benchmark_scar_codec_v6_3_forensic_real_data.py) from the zip crashes with `FileNotFoundError`.
2. **`ScarZarrCodec` Silently Disables `biorthogonal=True` & Lacks Native Zarr v3 Support:**
   - [`scar_codec/zarr_codec.py`](../scar_codec/zarr_codec.py) (`L41-L94`) never exposes or forwards `biorthogonal=True`, forcing Zarr/Xarray/Dask users onto legacy `v6.0` greedy orthogonal mode.
   - Despite advertising *"Cloud Zarr v3"* in [`benchmark_scar_codec_modern_sota_v3_0.py`](../scripts/benchmark_scar_codec_modern_sota_v3_0.py) (`L10`), `ScarZarrCodec` only subclasses legacy Zarr v2 `numcodecs.abc.Codec` and CI pins `"zarr>=2.16,<3.0"`.
3. **Version & CLI Skew + Committed `AGENTS.md` §5 Gaussian RNG Sites:**
   - Root [`pyproject.toml`](../pyproject.toml) (`L44-L52`) omits `scar-codec` CLI; [`scar_codec_full_biorthogonal_physics_v6_2_audit.json`](../results/scar_codec_full_biorthogonal_physics_v6_2_audit.json) (`L3`) and [`scar_codec_modern_sota_v3_0_audit.json`](../results/scar_codec_modern_sota_v3_0_audit.json) (`L3`) record `"scar_codec_version": "6.0.0"`.
   - Committed `HEAD` (`v6.3.0`) contained `5` Gaussian RNG calls (`numpy_engine.py:352`, `core.py:168`, `cli.py:31,62,64`).

---

## 2. Refutation of Hypothesis 1 — "29-Decade Deterministic $\|X - \widehat{X}\|_\infty \le \varepsilon$" & "$0$-ULP Across $200\text{ dB}$"

- **Published Claims:** [`paper/paper.md`](../paper/paper.md) (`L48`) and [`paper_latex/public_data_paper/main.tex`](../paper_latex/public_data_paper/main.tex) (`L43, 137`).

### 2.1 Exact Mathematical Ceiling: `~10.5` Intra-Array Decades (`~210 dB`), NOT `29` Decades

`compute_lossless_pow2_scale` (`numpy_engine.py:179-181`) sets a single array-wide factor $g_{\text{scale}} \in (\text{amax}/4096,\, \text{amax}/2048]$, while all 6 Dekker passes store residuals in **unscaled IEEE-754 `float16`** (`min positive subnormal = 2^{-24}`):

$$\Delta_{\min} = g_{\text{scale}}\cdot 2^{-24} \in \left(\frac{\text{amax}}{2^{36}},\, \frac{\text{amax}}{2^{35}}\right] \approx [1.455\times 10^{-11},\, 2.910\times 10^{-11}]\cdot\text{amax}.$$

Any residual $|x_i - \hat{x}_i| \le \frac{1}{2}\Delta_{\min}$ rounds to `0.0` in `float16` and terminates refinement. [`benchmark_scar_codec_v6_3_forensic_real_data.py`](../scripts/benchmark_scar_codec_v6_3_forensic_real_data.py) (`L144-L156`) masked this by testing `[1.0, 5e-10]` only at `tol = 1e-10 > 2.91e-11` and testing `tol = 1e-30` (`0-ULP`) only on `273.15 ± 12 K` (`< 1 dB` dynamic range).

### 2.2 Empirically Verified `abs_tolerance` & IEEE-754 Breaks

| Counterexample | Requested `abs_tolerance` | Measured `max_abs_err` / Outcome | Violation Factor |
| :--- | :---: | :---: | :---: |
| Paper's own `200 dB` `hdr_block` (`[1.0, 5e-10, 0.0]`) | `1e-30` (`0-ULP`) / `1e-12` | **`6.1710e-12`** (`array_equal = False`, `~111,000` ULPs) | **`6.17x`** (`0-ULP` false) |
| Intra-block `220 dB` (`[1.0, 1e-11]`) on `ScarCodecE8` | `1e-12` | **`1.0000e-11`** (`1e-11` reconstructed as `0.0`) | **`10.0x`** |
| Intra-block `220 dB` 3D cube on `ScarCodecND` | `1e-12` | **`5.9605e-8`** + **`576` duplicate `0.0` spikes** | **`59,605x`** |
| Literal `29`-decade span (`[1.5e8, 1e-21]`) on `VQ4` | `1e-22` | **`1.0000e-21`** (`1e-21` wiped to `0.0`) | **`10.0x`** |
| Real `NASA Spitzer[240:256, 480:608] + 273.15 K` (`PhysicalVQ4` & `ND`) | `1e-6` | **`1.2207e-4`** (`cur_rem -= vf` vs `out += vf` non-associativity) | **`122.1x`** |
| Valid normal `float32` (`tiny[0,0] = 1e-36`) | `1e-38` | **`256 / 256` (`100%`) `NaN`** (`np.float32(inv_g_scale) -> +inf`) | Full data loss |
| `ScarZarrCodec` on `float64` (`linspace(0.1, 1.0, 64)`) | `1e-12` | **`2.8951e-8`** (`zarr_codec.py:67` casts `float64 -> float32`) | **`28,951x`** |
| Tight `1e-7` bound on quasi-harmonic `[128, 128]` `FP32` | `1e-7` | `202,432 B` vs `65,536 B` raw (`0.3237x` compression) | **`3.09x` bloat** |

- **`>2GV` Claim False (`c_kernels.c:6`):** `spike_flat_idx_i32` (`<i4`) wraps flat indices $\ge 2^{31}$ to negative `int32` and `num_spikes` (`c_int32`) overflows at `400M` floats $\times 6$ passes $= 2.4\text{B} > 2^{31}-1$.

---

## 3. Refutation of Hypothesis 2 — "Zero Mask Bleed (`0.0000 °C` Antarctica & `0.0` Bolocam Vacuum)" & Raw FITS `NaN` Crash

1. **Out-of-the-Box Crash on Real FITS Files:** Passing raw `spitzer_irac.fits` (`3` `NaN`s) or `gc_bolocam_gps.fits` (`20,399` `NaN`s = `5.00%`) directly to `ScarCodec` raises `ValueError: Input field contains NaN or Inf`. Benchmark scripts pre-converted `NaN -> 0.0`, erasing the distinction between unobserved sky and `0.0 Jy/beam` emission.
2. **Two Algebraic Mask-Bleed Channels:** (i) Codeword `0` is assigned *after* dense $\mathrm{FWHT}_{64}$, so coastal/boundary blocks spread quantization error across all 64 pixels under $\mathrm{FWHT}_{64}^{-1}$; (ii) rowwise low-rank `INT4` scars $\mathbf{B}_q\mathbf{A}_q$ bleed across every masked pixel on any row containing signal — including **`43` aligned 100%-zero 64-pixel interior blocks across Eurasia/Africa (`max_bleed = 4.584 °C`)**!
3. **3D `NOAA OISST v2` (`23.60x`) & `CSO Bolocam` Mask Bleed:** [`benchmark_scar_codec_v6_3_forensic_real_data.py`](../scripts/benchmark_scar_codec_v6_3_forensic_real_data.py) (`L213`) copied a 2D `jan_2d` metric as `noaa_oisst_3d_antarctica_leak_c`. In true 3D `ScarCodecND` (`nd_e8.py:628-634`), $180 \times 360 = 64{,}800$ folds into `eigen_cols = 256` ($168 \times 360 = 236 \times 256 + 64$), mixing Antarctica row `168` with Southern Ocean pixels on folded row `236`:
   - **3D `NOAA OISST` (`23.60x` paper config):** Antarctica pure-zero rows bleed **`0.12705 °C`** (**`1.61x` worse than `SZ3`'s `0.079 °C`**); all continents bleed up to **`6.43–7.60 °C`**.
   - **2D `NOAA OISST` (`17.22x` `ScarCodecE8`):** Bleeds up to **`12.05 °C`** across **`100.0%`** of non-Antarctic continental land pixels (`4.47 °C` in `VQ4`).
   - **`CSO Bolocam` (`20,399` unmapped sky pixels):** Bleeds up to **`0.55556 Jy/beam` across `79.31%` of unmapped pixels** in `E8` (`9.3x` worse than `SZ3` `0.060`) and **`0.24236 Jy/beam`** in `VQ4` (`9.9x` worse than `SZ3` `0.024`).

---

## 4. Refutation of Hypothesis 3 — "`0.376 µs` `mmap` Reads (`25,991x > SPERR`)" & C99 Bit-Exactness

1. **Batch-vs-Single Read & Unchunked SOTA Asymmetry:**
   - `0.3765 µs` (`benchmark_scar_codec_v6_3_forensic_real_data.py:182`) divides a `4,096`-block in-RAM C gather (`decode_blocks_gather_o1`) by `4,096`. True single-call `ScarMmapFile.read_block_o1` takes **`4.43–5.88 µs`** (`~11.5x` slower).
   - `ZFP`, `SZ3`, and `SPERR` were timed by decompressing the **entire monolithic `513x1025` / `1015x1280` mosaic** (`525k–1.30M` floats) to read `64` floats! On fair Zarr/tile chunks (`4x64` / `64x64` on `Spitzer`):
     - **`ZFP` (`4x64` tile): `1.72 µs` (`2.6x–3.4x` FASTER than 1-call `ScarMmapFile.read_block_o1`!)**
     - **`SZ3` (`64x64` chunk): `21.15 µs` (`4.8x` vs `ScarMmapFile`, NOT `6,132x`!)**
     - **`SPERR` (`64x64` chunk): `39.99 µs` (`9.0x` vs `ScarMmapFile`, NOT `25,991x`!)**
2. **C99 vs. NumPy Non-Exactness & Linux Single-Threading:**
   - `use_c_accel=True` vs `False` differs on **`51.66%–59.1%`** of decoded floats (`max_diff = 1.91e-6 – 3.81e-6`, refuting `paper.md:47` *"bit-identical `NumPy` fallback"*).
   - Conway–Sloane C99 (`c_kernels.c:599-623`) diverges from NumPy `argmax` on zero/spinor ties (`L_inf = 4.0`), omits the $-H_8[0] = (-1.5,\dots,-1.5)$ pole, and uses macOS-only `#ifdef __APPLE__` GCD (**zero `pthread.h`**, running single-threaded on Linux).
3. **Table 2 Selective Metric Omissions (`v6_2_audit.json`):** At `11.77x` `Spitzer VQ4`, `SZ3` beat `ScarCodec` on both RMSE (`0.362` vs `4.590`) and top-32 peak error (`0.631` vs `0.930`); at `10.03x` `ROSAT VQ4` (omitted from Table 2), both `SPERR` (`4.99`) and `SZ3` (`5.08`) beat `ScarCodec` (`7.58`) on peak & RMSE; on `LIGO GW150914`, `biorthogonal=True` degraded merger cosine from `0.7916` to `0.7048`.

---

## 5. Refutation of Hypothesis 4 — "`34.8 KB` Dual `SCache`" Tautologies & "`-60 dB` Oblique Jammer"

### 5.1 Exposure of Slot-Self-Synthesis in All Four `Table 3` / `Figure 1B` Benchmarks

In [`benchmark_physics_lab_full_biorthogonal_v6_2.py`](../scripts/benchmark_physics_lab_full_biorthogonal_v6_2.py) (`L593-L715`), **every query vector in Table 3** (`eeg_sup`, `fusion_beat`, `sh_sup`, `seis_sup`) was synthetically built as a 2- or 3-vector linear combination peeked directly out of `sc.slot_vals_f16`! Evaluating on **genuine real anomaly frames** from the SHA-256 archives refutes three of the four claims:

- **`MIT-BIH 119` (`321` real PVCs & Query Speed):** `Frequent Directions` (`12,288 B`, `2.83x` smaller) beats `Biorthogonal Dual SCache` (**`0.98721` vs `0.98143`** across all 321 real PVCs; `0.99942` vs `0.99418` on `last_pvc`). Moreover, `Biorthogonal Dual SCache` query takes **`55.22 µs`** (`48x48` FP64 Gram solve) vs **`30.99 µs`** (`0.88 µs` cached) for `FD` — **`1.78x` SLOWER than `FD`**, falsifying `main.tex:151` (*"5.9x↑ query speed vs. FD"*, which spliced `Orthogonal` GEMV latency onto `Biorthogonal` accuracy!).
- **`NASA Space Shuttle` (True `8` radiator sensors `A2..A9`, removing clock col `A1` & fake `64D` lift):** Collapses from `0.99994` to **`0.67669`** (`< FD 0.68675`) on the `6` real Class 6/7 Bypass-Valve faults and **`0.00426`** (`vs FD 0.64308`) on the `809` Class-5 faults!
- **`IRIS Tohoku Mw 9.1` (`860` real `surprise > 4.0` quake frames):** Collapses from `0.99980` to **`0.23672`**.
- **Internal `SCache` Bugs:** `11,136 / 34,816 B` (`32.0%`) is 100% write-only dead RAM (`slot_keys_f16`, `recent_ring_f16`); `step=0` sets `ema_var = x_0^2` (blinding `273.15 K` sensors to `5,000σ` faults: `surprise = 1.0355`); shocks `> 65,504` overflow `slot_vals_f16` to `inf` returning **`NaN`**; `48` high spikes cause permanent slot lockout; DC shifts freeze EMA forever (`100%` false positives).

### 5.2 Algebraic MVDR Equivalence (`P_biorth` vs. Normalized `P_perp`) & Calibration Bug

For rank-1 unit vectors $\mathbf{u}_S, \mathbf{u}_J$ ($\mathbf{u}_S^\top\mathbf{u}_J = \cos\theta$):

$$\mathbf{u}_S^\top \mathbf{P}_{\text{biorth}} \equiv \frac{1}{\sin^2\theta}\,\mathbf{u}_S^\top \mathbf{P}_{\perp J} \equiv \frac{(\mathbf{P}_{\perp J}\mathbf{u}_S)^\top}{\|\mathbf{P}_{\perp J}\mathbf{u}_S\|_2^2}.$$

Restoring the scalar normalization `/ gain_mvdr` (which `v3_0:681` included and `v6_2:799` deleted) gives standard $\mathbf{P}_{\perp J}$ **slightly lower $L_2$ error than $\mathbf{P}_{\text{biorth}}$ (`0.0213` vs `0.0214`)** with `100%` amplitude retention! Furthermore, `fit_from_interference_calibration` (`numpy_engine.py:1065`, `core.py:658`) omits the promised $P_{\perp S}$ pre-projection (`100.0 / 100.0 = 0%` jammer suppression when target signal dominates calibration), $\theta = 3^\circ$ inflates white noise by **`+25.62 dB`**, rank-deficient zero bases corrupt `4` clean channels via Householder QR, and `[16, 16]` square `[T, C]` inputs project along the wrong axis (`leaked_norm = 3.873`).

---

## 6. Binary Container Security & C Stack Out-of-Bounds Write

1. **Arbitrary Relative C Stack Write (`c_kernels.c:196-200, 350-354`):** `deserialize_scar_buffer(..., verify_crc=True)` accepts unsorted negative `spike_flat_idx_i32 = [80, 80, -16]`. At `row_idx = 1, start_col = 0` (`flat_lo = 64`), binary search lands at `lo = 0` and at `lo = 2` computes **`off = -16 - 64 = -80`**, writing directly to `buf[-80]` on the C call stack.
2. **Three CRC32 Authentication Gaps:** `ScarMmapFile` defaults to `verify_crc=False` (`binary_format.py:303`); `.sfield.scar` omits its 64-byte header (`n_ent`, `rsv`) from CRC32 (`binary_format.py:394`); `ScarZarrCodec` places its `SZR6` header (`orig_dtype`, `orig_shape`) outside CRC32 (`zarr_codec.py:98`).

---

## 7. Positive Controls — What Survived Adversarial Attack

- **Zero-Byte-Overhead Biorthogonal RMSE Gains (`biorthogonal=True`):** Verified across all 2D/3D archives (`+8.56 dB` on `IRIS Tohoku`, `-27.06%` bytes on `MIT-BIH ±50 µV`, `1.1074 -> 0.8821 °C` ocean RMSE on 3D `NOAA OISST`).
- **Bright-Core Stellar/X-Ray Peak Preservation (`17x–22x` `E8`):** Genuinely beats byte-matched `SZ3`/`SPERR` by `2.19x–10.81x` on `Bolocam`, `ROSAT 17.1x`, and `Spitzer 21.3x`.
- **Real `PhysioNet 64-Ch EEG` Recall & SHA-256 Provenance:** `Biorthogonal Dual SCache` genuinely beats `FD` (`0.99422` vs `0.97937`) on real high-surprise cortical frames, and `100%` of the 16 public files + 5 Zenodo `v3.0` files pass SHA-256 verification.
