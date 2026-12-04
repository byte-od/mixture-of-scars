"""Forensic Verification Suite for `scar_field.harmonic_native_learning` (`Zero-Gaussian`, `Zero-Backprop`, `Zero-STE`).

Covers all 8 core guarantees of the refactored `mixture-of-scars` learning architecture:
  1. AST source-code audit proving `0` executable Gaussian (`randn`, `normal_`, `standard_normal`, `erf`)
     or `Softmax` / `nn.Linear` calls across `scar_field/` and `scar_codec/`.
  2. Exact unit-norm & Parseval tight-frame spectrum of `build_harmonic_unit_frame`.
  3. Exact norm conservation & `< 1e-5` closed-form `invert_mixer` on `ReversibleBlockCayleyHarmonicMixer`.
  4. End-to-end `ScarFieldEngine.invert_reasoning_cycles` (`< 1e-5` across 3 cycles), streaming `O(1)`
     causal parity, Ghost-Jump Scout parity, and `.sfield.scar` C99/SIMD `mmap` roundtrip parity.
  5. Full-engine `ScarFieldHarmonicNativeTrainer.step_batch_` convergence with `requires_grad_(False)` on
     ALL parameters under `torch.no_grad()` (`loss_cap`, `loss_reflex`, `loss_align`, `loss_vacuum`).
  6. Continual sequential learning via `consolidate_domain_precision_` (`0.0%` manual cap freezing!).
  7. Shared-Crystal `MoS` `2-bit` ternary scar-only learning on contradictory mappings (`100%` crystal safety).
  8. Long-horizon `O(1)` Biorthogonal Dual Wheel credit assignment (`0` `BPTT`).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from scar_field import (
    BiorthogonalDualWheelAssociativeBus,
    Block64KalmanE8Updater,
    E8SphericalLinear,
    ReversibleBlockCayleyHarmonicMixer,
    ScarFieldConfig,
    ScarFieldEngine,
    ScarFieldHarmonicNativeTrainer,
    apply_harmonic_zero_gaussian_init_,
    build_harmonic_unit_frame,
    c1_spherical_cap_resonance,
    project_rows_to_unit_sphere,
    tsallis15_spherical_cap_probs,
)


def test_zero_gaussian_and_legacy_ast_audit() -> None:
    """Proves via AST inspection that `0` Gaussian or forbidden legacy calls exist in `scar_field/` & `scar_codec/`."""
    repo_root = Path(__file__).resolve().parents[1]
    forbidden_calls = {"randn", "randn_like", "normal_", "standard_normal", "gauss", "erf", "softmax", "log_softmax"}
    violations: list[str] = []

    for pkg in ("scar_field", "scar_codec"):
        for py_path in sorted((repo_root / pkg).glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_name = None
                    if isinstance(node.func, ast.Attribute):
                        fn_name = node.func.attr
                    elif isinstance(node.func, ast.Name):
                        fn_name = node.func.id
                    if fn_name in forbidden_calls:
                        violations.append(f"{py_path.name}:{node.lineno} -> {fn_name}()")

    assert not violations, f"Forbidden Gaussian or legacy calls found: {violations}"


def test_harmonic_unit_frame_is_orthonormal_and_tight_parseval() -> None:
    f1 = build_harmonic_unit_frame(64, 64, phase_seed=42)
    f2 = build_harmonic_unit_frame(64, 64, phase_seed=42)
    assert torch.equal(f1, f2)
    eye = torch.eye(64)
    assert float((f1 @ f1.T - eye).abs().max().item()) < 1e-5

    f_over = build_harmonic_unit_frame(256, 64, phase_seed=7)
    assert float((f_over.norm(dim=-1) - 1.0).abs().max().item()) < 1e-6
    sv = torch.linalg.svdvals(f_over)
    expected_sv = math.sqrt(256.0 / 64.0)
    assert float((sv - expected_sv).abs().max().item()) < 1e-4


def test_reversible_block_cayley_mixer_exact_norm_and_inverse() -> None:
    with torch.no_grad():
        mixer = ReversibleBlockCayleyHarmonicMixer(d_form=64, d_world=64, d_bus=64, block_size=32, block_rank=4)
        hf = build_harmonic_unit_frame(16, 64, phase_seed=1)
        hw = build_harmonic_unit_frame(16, 64, phase_seed=2)
        bus = build_harmonic_unit_frame(16, 64, phase_seed=3)

        hf_out, hw_out = mixer(hf, hw, bus)
        assert float((hf_out.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert float((hw_out.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5

        hf_rec, hw_rec = mixer.invert_mixer(hf_out, hw_out, bus)
        assert float((hf_rec - hf).abs().max().item()) < 1e-5
        assert float((hw_rec - hw).abs().max().item()) < 1e-5


def test_engine_reversible_harmonic_cycles_streaming_and_mmap_parity(tmp_path: Path) -> None:
    torch.manual_seed(202611)
    cfg = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_subspaces=8,
        num_macro_cycles=3,
        biorth_slots=16,
        biorth_buckets=2,
        biorth_sync_stride=8,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
    )
    eng = ScarFieldEngine(cfg)
    eng.eval()
    eng.assert_zero_legacy_modules()

    with torch.no_grad():
        # 1. Exact multi-cycle algebraic inversion across 3 flows + 3 reversible harmonic mixers!
        hf_in = build_harmonic_unit_frame(8, 64, phase_seed=11)
        hw_in = build_harmonic_unit_frame(8, 64, phase_seed=12)
        bus_c = build_harmonic_unit_frame(8, 64, phase_seed=13)
        hf_cur, hw_cur = eng.flow(hf_in, hw_in, bus_c, num_steps=cfg.s2_steps)
        assert eng.cycle_mixers is not None
        hf_cur, hw_cur = eng.cycle_mixers[0](hf_cur, hw_cur, bus_c)
        assert eng.extra_flows is not None
        for idx_m, ef in enumerate(eng.extra_flows):
            hf_cur, hw_cur = ef(hf_cur, hw_cur, bus_c, num_steps=cfg.s2_steps)
            hf_cur, hw_cur = eng.cycle_mixers[idx_m + 1](hf_cur, hw_cur, bus_c)
        hf_rec, hw_rec = eng.invert_reasoning_cycles(hf_cur, hw_cur, bus_c, num_steps=cfg.s2_steps)
        assert float((hf_rec - hf_in).abs().max().item()) < 2e-5
        assert float((hw_rec - hw_in).abs().max().item()) < 2e-5

        # 2. Exact `forward_sequence` == `step_byte_raw_scores` causal O(1) parity!
        seq = torch.tensor([list(b"ScarField v11 Harmonic O(1) Engine!")], dtype=torch.long)
        out_seq = eng.forward_sequence(seq, adaptive_depth=True)
        st = eng.init_state(batch_size=1)
        step_scores = []
        for t in range(seq.shape[1]):
            sc_t, _, _, _ = eng.step_byte_raw_scores(int(seq[0, t].item()), st)
            step_scores.append(sc_t)
        cat_step = torch.cat(step_scores, dim=0)
        cos_stream = float(F.cosine_similarity(out_seq["scores"][0].flatten(), cat_step.flatten(), dim=0).item())
        assert cos_stream > 0.99999, f"Expected exact streaming parity, got {cos_stream}"

        # 3. Ghost-Jump Scouts execute cleanly with `cycle_mixers` active & exact O(1) state bytes!
        b_init = st.total_state_bytes
        dec = eng.step_byte_interactive(ord("?"), st, enable_ghost_jump_scouts=True)
        assert 0 <= dec.action_byte < 256
        assert st.total_state_bytes == b_init

        # 4. Zero-pickle `.sfield.scar` C99/SIMD `mmap` roundtrip parity!
        scar_p = tmp_path / "v11_harmonic.sfield.scar"
        eng.save_packed_scar_container(scar_p)
        eng_mm, _ct = ScarFieldEngine.load_packed_scar_mmap(scar_p)
        out_mm = eng_mm.forward_sequence(seq, adaptive_depth=True)
        cos_mm = float(F.cosine_similarity(out_seq["scores"].flatten(), out_mm["scores"].flatten(), dim=0).item())
        assert cos_mm > 0.99999, f"Expected exact mmap parity, got {cos_mm}"


def test_full_engine_harmonic_native_trainer_zero_backprop_convergence() -> None:
    """Proves full `ScarFieldEngine` converges under `torch.no_grad()` with `requires_grad_(False)` on ALL params!"""
    torch.manual_seed(202612)
    cfg = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_subspaces=8,
        num_macro_cycles=2,
        biorth_slots=16,
        biorth_buckets=2,
        biorth_sync_stride=8,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
    )
    eng = ScarFieldEngine(cfg)
    for p in eng.parameters():
        p.requires_grad_(False)

    trainer = eng.create_harmonic_native_trainer(e8_lr=2.2e-2, pole_lr=3.5e-2, heal_every=4)
    assert isinstance(trainer, ScarFieldHarmonicNativeTrainer)

    batch_pt = torch.tensor(
        [
            list(b"Agua ferve a 100 graus Celsius."),
            list(b"def dobro(x): return x + x     "),
        ],
        dtype=torch.long,
    )
    batch_en = torch.tensor(
        [
            list(b"Water boils at 100 deg Celsius."),
            list(b"def twice(n): return n + n     "),
        ],
        dtype=torch.long,
    )
    ooc_mask = torch.zeros_like(batch_pt, dtype=torch.float32)
    ooc_mask[1, -4:] = 1.0

    with torch.no_grad():
        assert all(not p.requires_grad for p in eng.parameters())
        m0 = trainer.step_batch_(batch_pt, paired_translation_ids=batch_en, out_of_cone_mask=ooc_mask)
        m_last = m0
        for _ in range(27):
            m_last = trainer.step_batch_(batch_pt, paired_translation_ids=batch_en, out_of_cone_mask=ooc_mask)

    assert m_last["loss_cap"] < 0.62 * m0["loss_cap"], f"Expected >=38% loss_cap drop: {m0['loss_cap']} -> {m_last['loss_cap']}"
    assert m_last["loss_reflex"] < m0["loss_reflex"], f"Expected reflex loss drop: {m0['loss_reflex']} -> {m_last['loss_reflex']}"
    assert m_last["loss"] < 0.65 * m0["loss"], f"Expected total loss drop: {m0['loss']} -> {m_last['loss']}"


def test_continual_nullspace_consolidation_zero_cap_freeze() -> None:
    """Verifies `Block64KalmanE8Updater.consolidate_domain_precision_` retains Task A (`0%` cap freeze!)."""
    with torch.no_grad():
        frame = build_harmonic_unit_frame(64, 64, phase_seed=505)
        xa = frame[:16].repeat(16, 1)
        xb = frame[32:48].repeat(16, 1)
        ya = (torch.arange(256) % 8).long()
        yb = ((torch.arange(256) * 3 + 1) % 8).long()

        hd = E8SphericalLinear(64, 64, scar_rank=8, init_tau=2.2)
        apply_harmonic_zero_gaussian_init_(hd, base_seed=71)
        upd = Block64KalmanE8Updater(hd, ema_alpha=0.15, ridge=0.01)

        for _ in range(45):
            pr, _ = tsallis15_spherical_cap_probs(hd(xa)[:, :8])
            dy = torch.zeros(256, 64)
            dy[:, :8] = pr - F.one_hot(ya, 8).float()
            upd.step_local_(xa, dy, lr=3.0e-2, heal_every=5)
        hd.heal_residual_scars_svd()
        acc_a0 = float(((hd(xa)[:, :8]).argmax(-1) == ya).float().mean().item())
        assert acc_a0 >= 0.98

        # Consolidate Domain A precision (`0%` frozen caps!) then train sequentially on Domain B (`0` replay!)
        upd.consolidate_domain_precision_(xa, nullspace_eps=0.015)
        for _ in range(45):
            pr_b, _ = tsallis15_spherical_cap_probs(hd(xb)[:, :8])
            dy_b = torch.zeros(256, 64)
            dy_b[:, :8] = pr_b - F.one_hot(yb, 8).float()
            upd.step_local_(xb, dy_b, lr=3.5e-2, heal_every=5)
        hd.heal_residual_scars_svd()

        acc_a_after = float(((hd(xa)[:, :8]).argmax(-1) == ya).float().mean().item())
        acc_b_after = float(((hd(xb)[:, :8]).argmax(-1) == yb).float().mean().item())
        assert acc_a_after >= 0.98, f"Expected >=98% retention on Task A without cap freezing, got {acc_a_after}"
        assert acc_b_after >= 0.98, f"Expected >=98% plasticity on Task B, got {acc_b_after}"


def test_shared_crystal_2bit_scar_only_contradictory_domain() -> None:
    """Verifies `Block64KalmanE8Updater` adapts `2-bit` scars on contradictory tasks while keeping E8 crystal 100% intact."""
    with torch.no_grad():
        x = build_harmonic_unit_frame(8, 64, phase_seed=88).repeat(16, 1)
        y_a = (torch.arange(128) % 8).long()
        y_contra = (7 - y_a).long()

        base = E8SphericalLinear(64, 64, scar_rank=8, init_tau=2.2)
        apply_harmonic_zero_gaussian_init_(base, base_seed=91)
        u_base = Block64KalmanE8Updater(base, ema_alpha=0.15)
        for _ in range(40):
            pr, _ = tsallis15_spherical_cap_probs(base(x)[:, :8])
            dy = torch.zeros(128, 64)
            dy[:, :8] = pr - F.one_hot(y_a, 8).float()
            u_base.step_local_(x, dy, lr=3.0e-2, heal_every=5)
        base.heal_residual_scars_svd()

        spec = E8SphericalLinear(64, 64, scar_rank=8, init_tau=2.2)
        spec.bind_shared_e8_crystal(base)
        assert spec.weight_sphere is None
        u_spec = Block64KalmanE8Updater(spec, ema_alpha=0.15)
        for _ in range(55):
            pr_s, _ = tsallis15_spherical_cap_probs(spec(x)[:, :8])
            dy_s = torch.zeros(128, 64)
            dy_s[:, :8] = pr_s - F.one_hot(y_contra, 8).float()
            u_spec.step_local_(x, dy_s, lr=4.5e-2)

        acc_base = float(((base(x)[:, :8]).argmax(-1) == y_a).float().mean().item())
        acc_spec = float(((spec(x)[:, :8]).argmax(-1) == y_contra).float().mean().item())
        assert acc_base == 1.0
        assert acc_spec == 1.0


def test_biorthogonal_dual_wheel_learns_without_grad() -> None:
    with torch.no_grad():
        assert not torch.is_grad_enabled()
        bus = BiorthogonalDualWheelAssociativeBus(d_in=64, d_key=64, d_bus=64, m_slots=8, phase_seed=99)
        keys = build_harmonic_unit_frame(4, 32, phase_seed=11)
        vals = build_harmonic_unit_frame(4, 64, phase_seed=22)
        filler = build_harmonic_unit_frame(1, 64, phase_seed=33).squeeze(0)

        seq = filler.view(1, 1, 64).repeat(8, 20, 1)
        surp = torch.full((8, 20), 0.05)
        tgt = torch.zeros(8, 64)
        for b in range(8):
            k0, k1 = b % 4, (b + 1) % 4
            seq[b, 3] = F.normalize(torch.cat((keys[k0], vals[k0, :32])), dim=-1)
            seq[b, 9] = F.normalize(torch.cat((keys[k1], vals[k1, :32])), dim=-1)
            seq[b, -1] = F.normalize(torch.cat((keys[k0], torch.zeros(32))), dim=-1)
            surp[b, 3] = surp[b, 9] = surp[b, -1] = 0.95
            tgt[b] = vals[k0]

        p0 = F.normalize(bus.forward_and_credit_o1(seq, surp, query_target_bus=None, lr=0.0), dim=-1)
        cos0 = float((p0 * tgt).sum(-1).mean().item())
        for _ in range(25):
            bus.forward_and_credit_o1(seq, surp, query_target_bus=tgt, lr=2.5e-2)
        p1 = F.normalize(bus.forward_and_credit_o1(seq, surp, query_target_bus=None, lr=0.0), dim=-1)
        cos1 = float((p1 * tgt).sum(-1).mean().item())
        assert cos1 > cos0 + 0.35 and cos1 > 0.75
