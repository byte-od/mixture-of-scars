# E2E Test Suite (`R1`–`R5`, Post-Transformer & Post-Backprop) — `tests/e2e_r1_r5/`

Opaque-box, requirement-driven 4-tier E2E test suite (**164 tests total**) aligned to `PROJECT.md` Features `#1–#14`:
- **Tier 1 (`test_tier1_features.py`):** `70` isolated feature verification tests (`5` per feature across `F01–F14`).
- **Tier 2 (`test_tier2_boundaries.py`):** `70` boundary, IEEE-754, and negative tests (`5` per feature across `F01–F14`).
- **Tier 3 (`test_tier3_cross_feature.py`):** `16` pairwise cross-feature integration tests across `R1–R5`.
- **Tier 4 (`test_tier4_workloads.py`):** `8` end-to-end application workloads on Apple Metal `mps:0` & CPU.

## Mandatory Anti-OOM & GPU Execution Protocol (Apple M2 / `mps:0`)

All commands importing `torch` MUST run serially under `/tmp/scar_mps_gpu.lock` with paired MPS watermark guardrails (never `pytest -n auto`):

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \
/usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python -m pytest tests/e2e_r1_r5 -m tier1 -q

PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \
/usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python -m pytest tests/e2e_r1_r5 -m tier2 -q

PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \
/usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python -m pytest tests/e2e_r1_r5 -m tier3 -q

PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \
/usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python -m pytest tests/e2e_r1_r5 -m tier4 -q
```

Full strict run (`0` failures, `0` skips, `0` xfails):
```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \
/usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python -m pytest tests/e2e_r1_r5 -q
```
