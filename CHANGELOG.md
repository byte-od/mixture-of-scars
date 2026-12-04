# Changelog

All notable changes to `ScarCodec`, `ScarCache`, `ScarNativeLM`, and `ScarField` are documented in this file.

## [6.5.0] — 2026-11-20 (`ScarCodec v6.5.0` Round-2 Hardening, Option B Sparse Zero-Mask Policy & Preprint Synchronization)

### Fixed & Hardened
- **`ScarCodec v6.5.0` (`scar_codec/`):**
  - **Option B Popcount-Indexed Sparse Zero-Mask Policy (`preserve_exact_zeros='auto' | True | False`, `FLAG_HAS_ZERO_MASK = 64`):** Hardware-`POPCNT` rank directory (`[dir_u64 | prefix_u64 | masks_u64]`) stores `O(1)` bitmasks solely for mixed boundary blocks (`+0 B` on `Gate G0` pure `{0.0, NaN}` blocks and oscillatory waves), achieving `0.00000 °C` bleed across `100%` of 2D coastal continents and 3D seasonal sea-ice masks and lowering 3D `NOAA OISST` ocean RMSE to `0.2117 °C` (`4.82x` below 3D `ZFP`).
  - **Length-Prefixed `SZR6` Zarr Trailers & Wide-Int / Complex Support (`zarr_codec.py`):** Separated `.scar` payload from `float64` (`_ZFLAG_F64_PATCH`) and wide-integer/float16 (`_ZFLAG_EXACT_ELEM_PATCH`) trailers via `_ZFLAG_LEN_PREFIXED` (`0` `.scar` `CRC32` conflicts), added `complex64`/`complex128` 64-aligned folding (`_ZFLAG_COMPLEX_PAIR`), `float64` subnormal `< 7e-46` protection, and overflow-free `int64`/`uint64` residuals.
  - **Extreme `±FLT_MAX` `0-ULP` Precision & Anti-Bloat Bypass:** Clamped `float64` base scaling (`[-FLT_MAX, +FLT_MAX]`) + `float64`-safe median infill + 14-pass Sterbenz–Dekker `float32` splitting across opposite-sign `±3.39e38` blocks without raw bypass, plus exact `serialized_scar_bytes()` container size bounds (`<= N * 4 + 64 B` across all `< 1,024` and `>= 1,024` shapes).
  - **Temporal-Orthogonal `P_biorth` Calibration & `34,816 B` `SCache` Variance-Step / Lockout Fixes:** Out-of-signal temporal projection (`C V_{perp, 1:r_J}` + `known_signal_waveform`), stationary broadband variance-step tracking (`0` impulse-storm corruption), Grassmannian novel-orthogonal fault capture (`100%`), observability-regularized partial-cue shrinkage, `ScarCViewStruct` `1.9 µs` 1-call `ScarMmapFile.read_block_o1` + `read_blocks_gather_o1`, and updated JOSS/arXiv/Zenodo manuscripts (`57/57` `ScarCodec` `pytest` suites passing).

## [6.4.0] — 2026-11-20 (`ScarCodec v6.4.0` & `ScarField v11.1-Harmonic` Full Adversarial Remediation)

### Fixed & Hardened
- **`ScarCodec v6.4.0` (`scar_codec/`):**
  - **Exact `0-ULP` & `45+`-Decade `L_inf` Precision:** Sterbenz–Dekker sequential `float32` residual splitting (`FLAG_F32_SPIKES`), clamped `[-126, 126]` `float64` `2^E` scaling (`0` `NaN`s at `1e-36`), raw incompressible `float32` bypass (`FLAG_RAW_BYPASS`, `<= 64 B` overhead on white noise), `64`-bit `>2GV` spike indices (`FLAG_SPIKE_IDX_I64`), and `float64` `<i8+<f8` Zarr residual patching (`ScarZarrCodec` `biorthogonal=True` default).
  - **Lossless IEEE-754 `NaN` Bitmasks & 3D Zero-Fiber Isolation:** `nan_mask_u64` (`FLAG_HAS_NAN_MASK`) encodes raw astronomical FITS files (`spitzer_irac.fits`, `gc_bolocam_gps.fits`) out-of-the-box with bit-identical `NaN` roundtrip; `ScarCodecND` `zero_fiber_u64` eliminates `100%` of 3D continent/coastal bleed (`0.0000 °C` across all `NOAA OISST` land cells while lowering ocean RMSE to `0.2255 °C`).
  - **C99/NumPy Bit-Identical Parity & Linux POSIX `pthreads`:** Compiled with `-ffp-contract=off`, non-FMA `float32` rank accumulation, Conway–Sloane $E_8$ tie-breaking aligned across C99, NumPy, and `ScarField` `@triton.jit` (`0.0` `L_inf` tie diff, `0.0%` non-bit-identical decode elements), `Gate G0` full `FWHT+INT4` skip on `scale == 0`, and POSIX `pthread.h` worker pool on Linux alongside macOS GCD.
  - **`34,816 B` `SCache` (`0` Dead Bytes) & Scale-Invariant `P_biorth`:** Welford `x_0` warmup (`273.15 K` safe), unit-norm `slot_vals_f16` (`1e5+` shock safe), Frequent-Directions-shrunk principal subspace keys in `slot_keys_f16` + stack-allocated C99 Cholesky solver (`13.2 µs` vs `31.2 µs` `FD`), Grassmannian collinear merge, rolling `recent_ring_f16` steady-state DC re-anchoring, and `1e-21`-safe out-of-signal SVD calibration for `BiorthogonalObliqueProjector[NumPy]`.
  - **Memory Safety & Container Authentication:** C99 `(uint64_t)off < 64ULL` stack bounds guard + sorted/bounded `spike_idx` deserialization check, `ScarMmapFile(..., verify_crc=True)` default, `.sfield.scar` `v8` full header+body `CRC32`, and `SZR6` Zarr header `CRC32`.
- **`ScarField v11.1.0` (`scar_field/` & Monorepo):**
  - **Zero-Gaussian `GF(8)` Bent/Kerdock MUB Frames & Zero-STE Tangent Bridges:** Exact `9`-MUB tight Parseval frame in $\mathbb{R}^{64}$ (`max_offdiag_cos == 0.125` Welch lower bound, `0` `torch.randn` calls, `0` `.detach()` STE sites), `_TernaryAdjointAutograd`, and active-row `heal_residual_scars_svd` masking.
  - **Strict $\mathcal{O}(T \cdot R_{\text{ring}})$ Sliding Ring & `MPS` 10-Step Halley Precision:** Replaced `[B, T, T]` `sim_all` matrices with zero-copy tiled `sliding_ring_spherical_cap_read`, fixed circular `repulsive_ring` chunk pointer updates (`cos == 1.0`), and tightened `_fast_skew_cayley_inv_cuda` (`n_steps=10`, Frobenius/L1 bound) for `0.0` `CPU` vs `MPS` drift and `1.000000` unit-norm reversibility.
  - **Full Multi-Hop Isometric Expansion, Zero-Bypass `Ghost-Jump`, & Non-Oracle `T3` Credit:** Generalized strided `in_col_map` + `extra_buses`/`cycle_mixers`/`extra_states` isometric lifting (`cos > 0.985`, `w_fast` norm exact), `ghost_jump_lookahead_step` (`cos == 1.0`), prototype-seeded intrinsic salience (`T3 == 100%` without oracle surprise), and `biorthogonal_conflict_free_tangent_merge` inside `ScarFieldHarmonicNativeTrainer`.
  - **Hardened Anti-Memorization Gates & Monorepo Sync:** Eliminated `require_world_support` oracle leak (Gate 6 + `answerable_false_abstention_rate`), overwrite-aware `biorth_write_density_pct` + exact `b_stride = 1` / epochal `biorth_sync_stride` parity across `proper_time_bus` and `BatchedScarFieldSuperEngine` (Gate 1), MRV/pairwise distinct-source stitch detection (Gate 2), Jelinek–Mercer `BPB` + Fenchel–Young telemetry (Gate 7), aligned `scar_field_v9.wgsl` (`0.96`/`1.0`), declared `torch>=2.4.0` + `huggingface_hub>=0.23.0`, and synced `huggingface_space/` (`0` missing/drifted files).

## [6.3.0] — 2026-11-17 (`ScarCodec v6.3-Biorthogonal` & `ScarField v8.0`)

### Added
- **`ScarCodec v6.3.0` (`scar_codec/`):**
  - Multithreaded C99 Conway–Sloane $\mathcal{O}(8)$ Gosset $E_8$ parity-coset encoder (`scar_conway_sloane_e8_encode_f32`), `FWHT-64` Rademacher batch kernel, and thread-local `float64` `VQ4` accumulator in `scar_codec/c_kernels.c` (`44.4–72.5 MB/s` single-CPU encode; `0.3765 µs` `mmap` random 64-float slice read).
  - Active-only `System 1 Gate G0` block compaction across C99, NumPy, PyTorch, and TypeScript/WebGPU surfaces with `0.0` RMSE drift and exact `0.0` vacuum/land mask preservation.
  - Zero-byte-overhead (`Δ = +0 B` `.scar`) biorthogonal smooth–shock–lattice decoupling (`biorthogonal=True`), Behrens–Scharf oblique interference projector (`BiorthogonalObliqueProjectorNumPy`), and `34,816 B` active-slot Dual Gram `SurpriseGatedAnomalySCacheNumPy`.
  - Standalone Zero-PyTorch wheel/sdist builder (`scripts/build_standalone_scar_codec_pypi.py`) verified in read-only (`0o555`) `site-packages`, 37-check adversarial IEEE-754/CRC32/concurrency forensic suite (`tests/test_physics_lab_production_forensic.py`), and Preprint `v3.0` SHA-256 replication kit (`zenodo_deposit_scarcodec_v3_0/`).
- **`ScarField v7.5-Fused` & `v8.0 Macro-Scout Geodesic Fleet` (`scar_field/`):**
  - Native `@triton.jit` GPU kernels (`triton_kernels.py`), zero-autograd analytical symplectic midpoint adjoints, bounded block-`2×2` recursive `Chunkwise WY` triangular solver, and 1-step causal shock-closure FIR (`87.5%` unseen 3-turn `O(1)` PIN recall with `0/24` stutters).
  - 3-tier `MacroScoutGeodesicFleet` + `SharedCrystalMacroSwarm` (`macro_scout_fleet.py`) with multi-stream CUDA concurrency, `Log`/`Exp` biorthogonal conflict-free tangent merge, and read-only shared `1.000 bpw` Gosset $E_8$ crystal distillation.

## [6.0.0] — 2026-11-16 (`ScarNativeLM v6.0`, `PointScarFlow v1.0` & `ScarCodec` 10-Archive Public Data Suite)
- Added `Chunkwise WY` parallel Widrow–Hoff scan, `SharedStageUniversalBase` + `ScarMoSExpertBank`, `HierarchicalSCacheAttentionV6` (`26` WGSL 1.0 compute shaders), `mos-digest` `.scarstore` CLI, and `PointScarFlow` 3D generator (`12` WGSL shaders).
- Added `ScarCodec` standalone `NumPy` + C99/SIMD engine, `.scar` `CRC32` `mmap` container, `ScarZarrCodec` (`numcodecs`), and 10-archive SHA-256 physical science benchmark (`LIGO`, `NASA Spitzer`, `CSO Bolocam`, `ROSAT`, `FCRAO`, `IRIS Tohoku`, `NOAA OISST`, `NASA Space Shuttle`, `MIT-BIH`, `PhysioNet`).

## [5.0.0] — 2026-11-15 (`ScarNativeLM v5.0` Tabula-Rasa Foundation)
- Introduced pure scar-native training from `step = 0` (`ScarNativeLinear` `D4-LUT256 VQ4-STE`, `DifferentiableSCacheAttention`, `LanguageNullspaceProjector`, and `DetachedScarStore` with cryptographic `0x00` GDPR erasure) and WGSL Shaders `#21`–`#22`.

## [4.0.0] — 2026-11-14 (`VQ4-Scar` 2-Pass Residual Healing & 20-Shader WebGPU Engine)
- Replaced Gaussian scalar quantization across native and WebGPU engines with 4D `D4-LUT256` vector micro-scars, `FWHT-64` Rademacher rotation, and 2-pass `INT4` residual scar healing; added `SurpriseGatedAnomalySCache` (`34,816 B`).

## [3.0.0] — 2026-11-12 (Online `.scarstore` HTTP 206 Library, Sinkhorn Re-Basin & Sub-2-Bit MoS)
- Added `mos-store` HTTP 206 Range-streaming cartridge library, `mos-rebasin` shared-grid SwiGLU compression, `mos-graft` zero-data SVD scar grafting, and 20-shader WebGPU browser inference (`Qwen2.5-3B`).

## [1.2.0] — 2026-11-09 (`Mixture of Scars` 72B Streaming & `SCache` $\mathcal{O}(1)$ Memory)
- Added sequential INT4 + rank-64 SVD scar streaming (`Qwen2.5-72B` under `< 2.2 GB` active group buffer) and `SCacheDynamicCache` constant-memory associative replacement for linear $\mathcal{O}(T)$ KV caches (`v0.4.0`–`v1.2.0`).
