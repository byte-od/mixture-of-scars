# Adversarial Scientific & Architectural Audit — `ScarField` (`v9.0–v9.3`, `v10.0-MultiHop`, `v11` Harmonic Core) & Monorepo Packaging

> **Scientific Mandate:** Zero speculation. Every finding below is backed by exact file/line citations, mathematical derivations, and deterministic execution in [`audit_scar_field_latest.py`](audit_scar_field_latest.py) and [`test_adversarial_scar_field_latest.py`](test_adversarial_scar_field_latest.py) ([`results/scar_field_latest_adversarial_telemetry.json`](results/scar_field_latest_adversarial_telemetry.json)).

---

## 1. Monorepo Packaging, Sync & Architectural Rule Violations

1. **Missing WebGPU Shader in Distributions:** [`pyproject.toml`](../pyproject.toml) (`L75-L78`) omits `scar_field` from `[tool.setuptools.package-data]` and `scar_field/webgpu/` has no `__init__.py`; [`mixture_of_scars.egg-info/SOURCES.txt`](../mixture_of_scars.egg-info/SOURCES.txt) confirms [`scar_field_v9.wgsl`](../scar_field/webgpu/scar_field_v9.wgsl) is excluded from builds.
2. **Broken Dependency Specifiers:** `pyproject.toml:38` declares `torch>=2.0.0`, while [`scar_field/engine.py`](../scar_field/engine.py) (`L342`) requires `nn.RMSNorm` (PyTorch `>=2.4.0`), and [`scar_cache/convert_qwen.py`](../scar_cache/convert_qwen.py) (`L22`, imported unconditionally by `import scar_cache`) requires undeclared `huggingface_hub`.
3. **Severe `huggingface_space/` Drift:** Missing `>= 8` `scar_field/*.py` modules and out-of-sync across `>= 6` core files because [`scripts/deploy_huggingface_space.py`](../scripts/deploy_huggingface_space.py) (`L16-L20`) only copies `scar_cache/*.py`.
4. **Hidden $\mathcal{O}(T^2)$ Quadratic Memory Allocation Inside `ScarField` (`AGENTS.md` §2 Violation):** Both [`scar_field/proper_time_bus.py`](../scar_field/proper_time_bus.py) (`L1142`) and [`scar_field/batched_super_fleet.py`](../scar_field/batched_super_fleet.py) (`L1702`) materialize dense `sim_all = torch.matmul(q_ring, k_cat.transpose(-2, -1))` of shape `[B, T, R_off + T]` (`> 3.25 GiB` at $T = 16{,}384, B = 1$) merely to mask outside `ring_len = 64`.
5. **`AGENTS.md` §5 (`Zero Gaussianas` & `Zero STE`) Violations:** Committed `HEAD` contained `>= 18` `torch.randn` call sites across `scar_field/` (including `7` inside `spectral_init_v10.py`), while `quantize_ternary_ste` and $E_8$ `STE` (`e8_lattice.py`, `batched_super_fleet.py`, `elastic_mos.py`) remain active in the primary training path.

---

## 2. `ScarField v10.0` Live Checkpoints & Broken Anti-Memorization Gates

1. **On-Disk `v10.0` Checkpoints Score `0.0%` Intelligence & Exceed `8.00 BPB` Random Baseline:**
   - Evaluating `artifacts/scarfield_v10_0_tabula_rasa/paused_step700.sfield.scar` (and `phase0_step1200_clean.sfield.scar`) yields `genuine_intelligence_score = 0.0` (`nonce = 0.0`, `compositional = 0.0`, `code = 0.0`), `0/6` on `blind_natural_eval`, and **`BPB = 8.4825 > 8.0000`** on held-out English prose due to Tsallis-1.5 out-of-cap support clamping (`.clamp(min=1e-6)` $\implies 19.93$ bits/byte penalty).
2. **All Three `anti_memorization_eval.py` Gates Broken:**
   - **Gate 6 (Oracle Test-Label Leak):** [`anti_memorization_eval.py`](../scar_field/anti_memorization_eval.py) passes `require_world_support=False` on answerable tasks (`L387, 415, 435`) and `require_world_support=True` **only** on `should_abstain=True` tasks (`L451`). Without that oracle flag, `epistemic_acc` collapses from **`100.0%` $\to$ `0.0%`**; with uniform `True`, false abstention on valid answerable prompts is **`75.0%`** (`100.0%` on `v9.3_edge_60m`).
   - **Gate 1 (Write-Density Overwrite Blindness & Default Sync Asymmetry):** `audit_step_vs_sequence_parity` computes `biorth_valid.sum() / L` (`<= M / L`), ignoring slot overwrites. An engine mutating slots on **`> 25%`** of steps reports **`7.27% <= 12.0%` (`PASS`)**; meanwhile, default `ScarFieldConfig(biorth_slots=32)` leaves `biorth_sync_stride = 0`, degrading step-vs-sequence cosine to **`0.9677`**.
   - **Gate 2 (Stitch-Detector First-Hit Bypass):** `break` on first corpus substring hit (`L108`) collapses a 2-source verbatim splice (`longest_verbatim_substr_chars >= 70`) sharing a common prefix into `distinct_training_sources_matched = 1` (`is_multi_source_splice = False`).

---

## 3. `Isometric Geodesic Expansion`, `Ghost-Jump`, `repulsive_ring`, `MPS` Halley & `WGSL` Breaks

- **Isometric Expansion Broken on `v10.0-MultiHop`:** [`geodesic_expansion.py`](../scar_field/geodesic_expansion.py) omits `extra_buses` and `cycle_mixers`, dropping `384 -> 512` and `384 -> 768` (`2x`) step-0 score cosine from `1.0000` to **`0.788` / `0.783`**, while `lift_kalman_bus_state_isometric` wipes `extra_states[0].w_fast` norm (`1.143 -> 0.0`).
- **Interactive `Ghost-Jump` Bypasses `46.95%` of `v10.0` Parameters:** [`engine.py`](../scar_field/engine.py) (`L755-L831`) skips `cycle_mixers` and `extra_buses` (`11,967,225 / 25,490,725` parameters), degrading step-1 lookahead cosine vs true `step_byte_raw_scores` to **`0.6260`**.
- **Chunked `repulsive_ring` Overwrite Bug:** `forward_sequence` (`proper_time_bus.py:1195-1214`) writes tail vectors starting at index `0` instead of `st.repulsive_ptr` (`6 + 3` vs `9` tokens yields `ptr = 3` vs `1`, `min_max_cos = 0.1766`).
- **`MPS`/`CUDA` 4-Step Halley Spectrum Collapse:** Under mixed-scale skew generators (`15` strong correlated cols + `4` active scar cols), global `0.54 * ||M||_1 * ||M||_inf` scaling stalls small eigenvalues on `MPS`, diverging from `CPU` by **`> 0.04`**, breaking unit norm (`0.9971`), and inflating reversibility error **`> 20,000x`**.
- **WebGPU `scar_field_v9.wgsl` Mismatch:** Zero host runner/test exists in the repo, 6 sub-kernels are absent, and repulsive anti-loop hardcodes `2.5 * max(0, sim - 0.88)^2` (`L704-L707`) vs Python's `1.0 * max(0, sim - 0.96)^2`.

---

## 4. `ScarField v11` Harmonic Core (`harmonic_native_learning.py`) Breaks & Positive Controls

1. **Hidden `FP32` Shadow Weights vs. Strictly Discrete `1.000 bpw` $E_8$ Crystal Pinning:** `Block64KalmanE8Updater` accumulates updates in `FP32` `weight_sphere` + `FP32` `mom_buf` (`> 64 bpw` continuous state). Snapping `weight_sphere` to the actual quantized `1.000 bpw` $E_8$ + ternary operator after each step drops `T1` accuracy from `95.83%` to **`20.67%`** due to $E_8$ Voronoi cell pinning.
2. **Overcomplete (`rows > cols`) Parseval Frame Break:** Row-normalizing reduced QR on `256 x 64` (`harmonic_native_learning.py:93-98`) breaks tight-frame isotropy (`||U^T U - 4 I||_max = 0.1310`) and induces `max_offdiag_cos = 0.8229` (explaining why Gaussian $T=0$ `98.00%` beat Harmonic $T=0$ `95.83%` in `d4_harmonic_native_learning_5suites.json`).
3. **Dead Advertised Merge & External Surprise Oracle:** `biorthogonal_conflict_free_tangent_merge` is called **`0` times** in `v11`; `d_bus = 256` stalls `good_val > 0.25` at **`0.0%`** active samples at $T=0$; and removing `T3`'s hardcoded binary oracle surprise mask drops $T=128$ accuracy from **`100.0%` $\to$ `43.75%`**.
4. **Positive Controls (Survived Adversarial Attack):** `ReversibleBlockCayleyHarmonicMixer.invert_mixer` achieves `< 1e-6` exact algebraic inversion, and `ReversibleSymplecticCayleyFlow`'s custom zero-tape backward matches unrolled PyTorch autograd to **`~1.2e-7`** on CPU.
