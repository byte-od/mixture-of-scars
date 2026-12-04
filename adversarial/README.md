# Adversarial Scientific Verification Suite (`adversarial/`)

> **Strict Scientific Protocol:** Zero speculation and zero modifications to any project file outside `adversarial/`. Every mathematical refutation, numerical edge case, benchmark audit, security vulnerability, and positive control is proved deterministically using `0` Gaussian RNG calls (`AGENTS.md` §5 compliant).

---

## Contents of `adversarial/`

| File | Role |
| :--- | :--- |
| [`SCARFIELD_V11_2_ADVERSARIAL_REPORT.md`](SCARFIELD_V11_2_ADVERSARIAL_REPORT.md) | **Latest (`v11.2.0`)** peer-review evaluation of **`ScarField v11.2.0`** & `blindagem_scarfield_v11_2_relatorio.md` (`AGENTS.md` §§1–6): verifies the `20:09` positive controls and proves `10` mathematical, systems, security, WebGPU twin, IEEE-754, and 14-pillar synergy breaks. |
| [`audit_scar_field_v11_2.py`](audit_scar_field_v11_2.py) & [`test_adversarial_scar_field_v11_2.py`](test_adversarial_scar_field_v11_2.py) | Deterministic audit & `pytest` suite (`10/10` passing) for `ScarField v11.2.0` -> [`results/scar_field_v11_2_adversarial_telemetry.json`](results/scar_field_v11_2_adversarial_telemetry.json). |
| [`SCARCODEC_V6_5_ADVERSARIAL_REPORT.md`](SCARCODEC_V6_5_ADVERSARIAL_REPORT.md) | **Latest (`v6.5.0`)** adversarial evaluation of **`ScarCodec v6.5.0`** & `blindagem_scarcoded_v6_5_relatorio.md`: verifies `v6.4 -> v6.5` targeted fixes and proves `9` breaks across Option B's $O(1/W)$ perimeter-to-area deactivation, `P_biorth` `629%` jammer injection, `ScarZarrCodec.decode(out=...)` silent data loss, `SCache` 42-decade `LIGO` blindness, `-0.0f` sign loss, phantom `E8` Hero star, `ScarCodecND` missing `.scar`/`mmap`, `PhysicalVQ4ScarCodec` missing `biorthogonal`, and `ROSAT`/`Tohoku`/JSON discrepancies. |
| [`audit_scar_codec_v6_5.py`](audit_scar_codec_v6_5.py) & [`test_adversarial_scar_codec_v6_5.py`](test_adversarial_scar_codec_v6_5.py) | Deterministic audit & `pytest` suite (`12/12` passing) for `ScarCodec v6.5.0` -> [`results/scar_codec_v6_5_adversarial_telemetry.json`](results/scar_codec_v6_5_adversarial_telemetry.json). |
| [`SCARFIELD_V11_1_ADVERSARIAL_REPORT.md`](SCARFIELD_V11_1_ADVERSARIAL_REPORT.md), [`audit_scar_field_v11_1.py`](audit_scar_field_v11_1.py) & [`test_adversarial_scar_field_v11_1.py`](test_adversarial_scar_field_v11_1.py) | Historical `ScarField v11.1.0` baseline (`pytest` auto-skips on `v11.2.0`). |
| [`SCARCODEC_V6_4_ADVERSARIAL_REPORT.md`](SCARCODEC_V6_4_ADVERSARIAL_REPORT.md), [`audit_scar_codec_v6_4.py`](audit_scar_codec_v6_4.py) & [`test_adversarial_scar_codec_v6_4.py`](test_adversarial_scar_codec_v6_4.py) | Historical `ScarCodec v6.4.0` baseline (kept schema-compatible with `tests/test_scar_codec_v6_5_hardening.py`; `pytest` auto-skips on `v6.5.0`). |
| [`SCARFIELD_V9_V10_V11_ADVERSARIAL_REPORT.md`](SCARFIELD_V9_V10_V11_ADVERSARIAL_REPORT.md), [`audit_scar_field_latest.py`](audit_scar_field_latest.py) & [`test_adversarial_scar_field_latest.py`](test_adversarial_scar_field_latest.py) | Historical `ScarField` baseline (kept schema-compatible with `tests/test_scar_field_v11_1_hardening.py`; `pytest` auto-skips on `v11.2.0`). |
| [`SCARCODEC_V6_3_ADVERSARIAL_REPORT.md`](SCARCODEC_V6_3_ADVERSARIAL_REPORT.md), [`audit_scar_codec_v6_3.py`](audit_scar_codec_v6_3.py) & [`test_adversarial_scar_codec_v6_3.py`](test_adversarial_scar_codec_v6_3.py) | Historical `ScarCodec v6.3.0` baseline. |
| [`run_all_adversarial_audits.py`](run_all_adversarial_audits.py) | Master runner for `ScarCodec v6.5.0` + `ScarField v11.2.0` telemetry generation. |

---

## Reproducing the Latest Proofs (`ScarCodec v6.5.0` & `ScarField v11.2.0`)

```bash
uv run pytest adversarial/test_adversarial_scar_field_v11_2.py adversarial/test_adversarial_scar_codec_v6_5.py -v
```
