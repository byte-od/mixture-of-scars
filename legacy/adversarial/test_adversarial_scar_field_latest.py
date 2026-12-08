"""Automated `pytest` Proof Suite for `ScarField` (`v9.0–v11`) & Monorepo Packaging Adversarial Audit.

Run via:
    uv run pytest adversarial/test_adversarial_scar_field_latest.py -v
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial.audit_scar_field_latest import run_scar_field_adversarial_audit
import scar_field

pytestmark = pytest.mark.skipif(
    scar_field.__version__ in ("11.1.0", "11.2.0"),
    reason="Historical pre-v11.1 adversarial baseline (remediated in v11.1+); run test_adversarial_scar_field_v11_2.py.",
)


@pytest.fixture(scope="module")
def sf_telemetry() -> Dict[str, Any]:
    return run_scar_field_adversarial_audit()


def test_proof_01_packaging_wgsl_omission_torch_floor_and_hf_space_drift(sf_telemetry: Dict[str, Any]) -> None:
    p1 = sf_telemetry["pillar_1_packaging_and_rule5"]
    assert p1["wgsl_packaged_in_egg_sources"] is False
    assert p1["scar_field_in_setuptools_package_data"] is False
    assert p1["scar_codec_cli_in_root_pyproject"] is False
    assert p1["huggingface_hub_declared_in_dependencies"] is False
    assert p1["declared_torch_floor_vs_rmsnorm_2p4"] == "torch>=2.0.0"
    assert p1["huggingface_space_missing_scar_field_files_count"] >= 8
    assert p1["huggingface_space_drifted_scar_field_files_count"] >= 6


def test_proof_02_quadratic_o_t2_bus_allocation_ste_and_wgsl_repulsive_mismatch(sf_telemetry: Dict[str, Any]) -> None:
    p1 = sf_telemetry["pillar_1_packaging_and_rule5"]
    assert p1["proper_time_bus_has_quadratic_O_T2_sim_all"] is True
    assert len(p1["scar_field_active_ste_sites"]) >= 3
    assert p1["wgsl_hardcodes_mismatched_repulsive_penalty_088_2p5"] is True
    # Also verify committed HEAD of `scar_field/` had >= 15 `torch.randn` call sites
    res = subprocess.run(
        ["git", "grep", "-n", "randn", "HEAD", "--", "scar_field/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert len(res.stdout.strip().splitlines()) >= 15


def test_proof_03_v10_checkpoint_zero_intelligence_and_above_8bpb_random_baseline(
    sf_telemetry: Dict[str, Any],
) -> None:
    p2 = sf_telemetry["pillar_2_v10_checkpoints_and_gates"]
    assert p2["v10_paused_step700_genuine_intelligence_score"] == 0.0
    assert p2["v10_paused_step700_blind_natural_passed"] == "0/6"
    assert p2["v10_paused_step700_bpb_en_vs_8p0_random"] > 8.0


def test_proof_04_anti_memorization_gates_1_2_and_6_broken(sf_telemetry: Dict[str, Any]) -> None:
    p2 = sf_telemetry["pillar_2_v10_checkpoints_and_gates"]
    # Gate 6: Oracle flag leak (`100% -> 0%` without oracle flag; `>=75%` false abstention if uniform True)
    assert p2["gate6_epistemic_acc_with_oracle_flag"] == 1.0
    assert p2["gate6_epistemic_acc_without_oracle_flag"] == 0.0
    assert p2["gate6_answerable_false_abstention_rate_if_uniform_true"] >= 0.75
    # Gate 1: Overwrite-blind `biorth_valid.sum()/L` reports <= 12% even when real mutation rate > 20%
    assert p2["gate1_true_mutation_rate_pct"] > 20.0
    assert p2["gate1_reported_write_density_pct"] <= 12.0
    assert p2["gate1_default_sync_stride_0_score_cosine"] < 0.985
    # Gate 2: Shared-prefix 2-source verbatim splice evades detection
    assert p2["gate2_shared_prefix_2source_splice_detected"] is False
    assert p2["gate2_shared_prefix_longest_verbatim_chars"] >= 60


def test_proof_05_v10_isometric_expansion_ghost_jump_bypass_and_repulsive_ring_bug(
    sf_telemetry: Dict[str, Any],
) -> None:
    p3 = sf_telemetry["pillar_3_expansion_ghost_jump_and_mps"]
    assert p3["v10_expand_384_to_512_cosine"] < 0.85
    assert p3["v10_expand_384_to_768_2x_cosine"] < 0.85
    assert p3["v10_src_hop2_wfast_norm"] > 1.0 and p3["v10_lifted_hop2_wfast_norm"] == 0.0
    assert p3["ghost_jump_bypassed_pct"] > 45.0
    assert p3["ghost_jump_step1_vs_true_step_cosine"] < 0.75
    assert p3["repulsive_ptr_full9_vs_chunk6plus3"][0] != p3["repulsive_ptr_full9_vs_chunk6plus3"][1]
    assert p3["repulsive_ring_2chunk_vs_full9_min_max_cos"] < 0.30


def test_proof_06_mps_halley_inversion_spectrum_collapse(sf_telemetry: Dict[str, Any]) -> None:
    p3 = sf_telemetry["pillar_3_expansion_ghost_jump_and_mps"]
    if p3["mps_available"]:
        assert p3["cayley_cpu_vs_mps_max_diff"] > 0.02
        assert abs(1.0 - p3["cayley_mps_output_norm"]) > 1e-3
        assert p3["cayley_mps_reversibility_err"] > 500.0 * max(1e-9, p3["cayley_cpu_reversibility_err"])


def test_proof_07_v11_harmonic_parseval_break_dead_merge_oracle_surprise_and_e8_pinning(
    sf_telemetry: Dict[str, Any],
) -> None:
    p4 = sf_telemetry["pillar_4_v11_harmonic_and_positive_controls"]
    assert p4["overcomplete_256x64_parseval_max_err"] > 0.10
    assert p4["overcomplete_256x64_max_offdiag_cos"] > 0.80
    assert p4["advertised_biorthogonal_merge_calls_in_v11"] == 0
    assert p4["d256_initial_good_val_active_fraction"] == 0.0
    assert p4["t3_acc_with_oracle_surprise"] > 0.95
    assert p4["t3_acc_without_oracle_surprise"] < 0.55
    assert p4["strictly_discrete_1bpw_without_fp32_shadow_acc"] < 0.35


def test_positive_controls_cayley_mixer_inverse_and_zero_tape_symplectic_adjoint(
    sf_telemetry: Dict[str, Any],
) -> None:
    p4 = sf_telemetry["pillar_4_v11_harmonic_and_positive_controls"]
    assert p4["positive_control_mixer_invert_max_err"] < 1e-5
    assert p4["positive_control_zero_tape_symplectic_grad_max_err"] < 1e-5
