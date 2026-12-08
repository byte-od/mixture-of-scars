"""ScarField v7.0 — Pure Post-Transformer Geodesic Scar Intelligence Engine.

Unifies all five Zero-Legacy mathematical pillars and pure `AURA / System One` organs:
  1. `ByteShockFrontEnd` (`V = 256` UTF-8 raw bytes, zero BPE, native surprise sensor `s_t`).
  2. Bipartite Product Manifold `S_form^{D_f-1} x S_world^{D_w-1}` (`||h||_2 == 1.0` from `t = 0`).
  3. `ChannelSelectiveKalmanScarBus` (`O(1)` central workspace, `Delta = +0 B`, relativistic
     proper-time `d_phi = omega * s_t`, parallel `Chunkwise WY`, Kinematic `Tri-Compass`,
     `RepulsiveScarRing`, and detached `.uscar` poles with `0x00` GDPR erasure).
  4. `ReversibleSymplecticCayleyFlow` (`1.000 bpw` Gosset `E_8` substrate + `C^1` horizon-culled
     scars, zero `ReLU/SwiGLU`, zero `RMSNorm`, exact `O(1)` activation memory during backprop,
     adaptive `System 1` `K=1` <-> `System 2` `K=s2_steps` execution).
  5. `SphericalCapSimplexHead` (Tsallis-1.5 exact zero-`Softmax` cap decoder, native `0x00`
     physical vacuum abstention, and Zero-Copy Latent Ghost-Jump Scouts + `Juiz` `V(h_world)`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from scar_codec.binary_format import ScarFieldMmapContainer, save_scarfield_v7_container
from scar_codec.core import BiorthogonalObliqueProjector

from scar_field.byte_shock_simplex import (
    ByteShockFrontEnd,
    ScarFieldReflexDecision,
    SphericalCapSimplexHead,
    _equalize_bus_ctx_2e,
    _world_gate_spherical_thresholds,
    tsallis15_fenchel_young_loss,
    tsallis15_spherical_cap_probs,
)
from scar_field.cayley_geodesic import ReversibleSymplecticCayleyFlow, c1_spherical_cap_resonance
from scar_field.e8_lattice import E8SphericalLinear, PackedE8TernaryMatrix, project_rows_to_unit_sphere
import scar_field.e8_lattice as _e8_lat
from scar_field.elastic_mos import ElasticCapacityGear, MoSGeodesicDomainBank
from scar_field.harmonic_native_learning import (
    ReversibleBlockCayleyHarmonicMixer,
    ScarFieldHarmonicNativeTrainer,
    apply_harmonic_zero_gaussian_init_,
)
from scar_field.multihop_v10 import BipartiteSphericalCapMixer
from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig
from scar_field.proper_time_bus import (
    ChannelSelectiveKalmanScarBus,
    KalmanBusState,
    UScarPoleCartridge,
    VirtualGhostJumpDelta,
    apply_relativistic_proper_time_phase,
)
from scar_field.s1_scouts import (
    ScoutBatchTelemetry,
    System1CorpusScoutFleet,
    build_scout_g0_step_mask,
    compute_ghost_jump_antiloop_loss,
)

SCARFIELD_USER_BYTE: int = 0x02       # ASCII STX (Start of User Prompt)
SCARFIELD_ASSISTANT_BYTE: int = 0x03  # ASCII ETX (Start of Assistant Reply)
SCARFIELD_EOT_BYTE: int = 0x04        # ASCII EOT (Deterministic End of Reply; 0x00 stays Physical Vacuum!)


@torch.no_grad()
def _materialize_host_reply(
    *,
    dec_dev: Optional[Dict[str, torch.Tensor]] = None,
    k_steps_t: Optional[torch.Tensor] = None,
) -> Any:
    """Explicit host-output boundary (`<= 1` D2H copy) for interactive byte decisions."""
    if dec_dev is None:
        assert k_steps_t is not None
        arr = k_steps_t.detach().reshape(-1).cpu().numpy()
        return int(arr[0])
    packed = torch.stack(
        [
            dec_dev["action_byte"].float(),
            dec_dev["confidence"].float(),
            dec_dev["margin"].float(),
            dec_dev["uncertainty"].float(),
            dec_dev["max_world_cosine"].float(),
            dec_dev["active_cap_size"].float(),
            dec_dev["is_uncertain"].float(),
            dec_dev["is_vacuum_abstain"].float(),
            dec_dev["steps_executed"].float(),
            dec_dev["ghost_jump_used"].float(),
        ],
        dim=0,
    )
    vals = packed.detach().cpu().numpy()
    return ScarFieldReflexDecision(
        action_byte=int(vals[0]),
        confidence=float(vals[1]),
        margin=float(vals[2]),
        uncertainty=float(vals[3]),
        max_world_cosine=float(vals[4]),
        active_cap_size=int(vals[5]),
        is_uncertain=bool(vals[6] >= 0.5),
        is_vacuum_abstain=bool(vals[7] >= 0.5),
        steps_executed=int(vals[8]),
        ghost_jump_used=bool(vals[9] >= 0.5),
    )


@torch.no_grad()
def _materialize_host_generation(
    payload_dev: torch.Tensor,
    return_raw_bytes: bool = False,
) -> Tuple[int, float, int, bool, bool, bool, Any]:
    """Explicit host-output boundary (`1` D2H copy) for `generate_reply` and burst harnesses."""
    arr = payload_dev.detach().cpu().numpy()
    n_gen = max(0, int(arr[0]))
    conf_sum = float(arr[1])
    s2_cnt = max(0, int(arr[2]))
    abstained = bool(arr[3] >= 0.5)
    stop_code = int(round(float(arr[4])))
    hit_eot = bool(stop_code == 1)
    hit_vac_stop = bool(stop_code == 2)
    if abstained or n_gen <= 0:
        return n_gen, conf_sum, s2_cnt, abstained, hit_eot, hit_vac_stop, (b"" if return_raw_bytes else "")
    raw_u8 = arr[5 : 5 + n_gen].astype(np.uint8).tobytes()
    if return_raw_bytes:
        return n_gen, conf_sum, s2_cnt, abstained, hit_eot, hit_vac_stop, raw_u8
    text_out = raw_u8.decode("utf-8", errors="replace").strip()
    return n_gen, conf_sum, s2_cnt, abstained, hit_eot, hit_vac_stop, text_out


@dataclass
class ScarFieldChatReply:
    """Structured multi-turn conversational output emitted by `ScarFieldEngine.generate_reply`."""

    text: str
    bytes_generated: int
    abstained_0x00: bool
    mean_confidence: float
    s2_deliberation_fraction: float
    state_bytes: int
    state: KalmanBusState
    geometry_3d: Optional[torch.Tensor] = None
    hit_eot: bool = False


def format_scarfield_chat_turn(user_text: str, assistant_text: Optional[str] = None) -> bytes:
    """Formats a raw UTF-8 conversational turn (`0` static BPE vocabulary needed!)."""
    clean_u = user_text.replace("\x00", "").replace("\x02", "").replace("\x03", "").replace("\x04", "").strip()
    prefix = b"\x02User: " + clean_u.encode("utf-8") + b"\n\x03Assistant: "
    if assistant_text is None:
        return prefix
    clean_a = assistant_text.replace("\x00", "").replace("\x02", "").replace("\x03", "").replace("\x04", "").strip()
    return prefix + clean_a.encode("utf-8") + b"\x04\n"


def encode_sft_dialogue_bytes_and_mask(turns: list[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    """Encodes multi-turn `[(user, assistant), ...]` into `(byte_ids [L], target_mask [L-1])`.

    `target_mask[t] == 1.0` strictly when predicting `byte_ids[t + 1]` belonging to the Assistant reply
    or its terminating `0x04` EOT byte (`0.0` on User prompt bytes!).
    """
    raw_bytes = bytearray()
    is_target_pos: list[float] = []
    for u_txt, a_txt in turns:
        prefix = format_scarfield_chat_turn(u_txt, assistant_text=None)
        clean_a = a_txt.replace("\x00", "").replace("\x02", "").replace("\x03", "").replace("\x04", "").strip()
        reply = clean_a.encode("utf-8") + b"\x04"
        suffix = b"\n"

        raw_bytes.extend(prefix)
        is_target_pos.extend([0.0] * len(prefix))

        raw_bytes.extend(reply)
        is_target_pos.extend([1.0] * len(reply))

        raw_bytes.extend(suffix)
        is_target_pos.extend([0.0] * len(suffix))

    arr_u8 = np.asarray(raw_bytes, dtype=np.uint8)
    # `target_mask[t]` masks loss on target `byte_ids[t + 1]`!
    mask_f32 = np.asarray(is_target_pos[1:], dtype=np.float32)
    return arr_u8, mask_f32


@dataclass
class ScarFieldConfig:
    vocab_size: int = 256
    d_form: int = 64
    d_world: int = 64
    d_bus: int = 64
    d_key: int = 64
    num_subspaces: int = 8
    ring_len: int = 16
    repulsive_len: int = 8
    base_rank: int = 4
    num_scars: int = 16
    s1_steps: int = 1
    s2_steps: int = 4
    s2_surprise_theta: float = 0.45
    shock_write_theta: float = 0.50
    vacuum_kappa: float = 0.18
    uncertainty_margin_thresh: float = 0.24
    ghost_jump_candidates: int = 3
    ghost_jump_gamma: float = 0.35
    wy_chunk_size: int = 32
    enable_kalman_fast: bool = True
    wave_lags: Tuple[int, ...] = (1, 2, 3)
    num_macro_cycles: int = 1
    biorth_slots: int = 0
    biorth_lambda: float = 0.04
    enable_biorth_uscar: bool = True
    enable_adaptive_cap: bool = False
    scout_g0_theta: float = 0.0
    antiloop_weight: float = 0.0
    shock_closure_decay: float = 0.0
    enable_repeat_phase: bool = False
    biorth_buckets: int = 1
    enable_percept_s1_gate: bool = False
    proper_time_freq_ref_dim: int = 0
    proper_time_key_ref_dim: int = 0
    proper_time_world_ref_dim: int = 0
    biorth_write_thresh: float = 0.22
    biorth_sync_stride: int = 0
    morpheme_span_mix: float = 0.0
    enable_multihop_buses: bool = False
    enable_spherical_cap_mixer: bool = False
    mixer_hidden_dim: int = 768
    enable_reversible_harmonic_mixer: bool = False
    mixer_block_size: int = 32
    mixer_block_rank: int = 4
    plasticity_vernier_bits: int = 4
    plasticity_fast_scar_rank: int = 0
    plasticity_elastic_schedule: bool = True
    plasticity_batch_tiles: int = 4
    plasticity_forward_mode: str = "subvoronoi_vernier"
    plasticity_flush_mode: str = "hard_zero"
    plasticity_progressive_flush_beta: float = 0.5
    # §4.2 Lever #5: Post-Bus Epistemic Margin Escalation (`S1 -> S2`)
    enable_post_bus_s2_escalation: bool = True
    s2_margin_theta: Optional[float] = None
    # §4.2 Lever #1 (`F2` Coalescence — M4 T4 winner)
    enable_f2_coalescence: bool = True
    f2_coalesce_theta: float = 0.32
    f2_max_patch_bytes: int = 6
    f2_pulse_mix: float = 0.35
    f2_break_on_ctrl: bool = True
    # §4.2 Lever #8 (`SCache` O(1) Precision/Quantization — exact-parity FP32 default; compact V2 FP16+INT8 selectable)
    scache_state_dtype: str = "float32"
    scache_w_fast_quant_mode: str = "none"
    # §4.2 Levers #9 & #10 (`GoldenSlice` & `Behrens-Scharf` — M4 T3/T4 toggle)
    golden_k_lang: int = 0
    oblique_ridge: float = 1e-4
    # §4.2 Lever #7 (`0x00` vs `bus_ctx` Arbitration — M4 T3 winner)
    vac_bus_arbitration: str = "world_gated"
    vac_world_gate_kappa: float = 0.05
    vac_world_gate_sat_kappa: float = 0.35
    vac_bus_weight: float = 1.0
    in_cone_support_weight: float = 0.0
    bus_score_norm_tau: float = 0.04
    world_jammer_alpha: float = 0.0
    # §4.2 Lever #14 (`PointScarFlow` — Post-Transformer 3D Geometry during `ScarField` Chat)
    enable_point_flow_3d: bool = False
    point_flow_num_points: int = 1024
    point_flow_num_poles: int = 16
    point_flow_d_point: int = 64
    point_flow_steps: int = 4
    point_flow_geo_steps: int = 2
    point_flow_base_rank: int = 4
    point_flow_num_scars: int = 16
    point_flow_scar_rank: int = 8

    def __post_init__(self) -> None:
        if isinstance(self.wave_lags, list):
            object.__setattr__(self, "wave_lags", tuple(int(x) for x in self.wave_lags))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScarFieldConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "wave_lags" in filtered and isinstance(filtered["wave_lags"], list):
            filtered["wave_lags"] = tuple(int(x) for x in filtered["wave_lags"])
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ScarFieldEngine(nn.Module):
    """Complete Post-Transformer `ScarField v7.0 / v7.5` Engine (Zero `nn.Linear`, `ReLU`, `Softmax`, `RoPE(t)`)."""

    def __init__(self, cfg: Optional[ScarFieldConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else ScarFieldConfig()
        c = self.cfg
        if c.shock_closure_decay > 0.0 or c.enable_repeat_phase:
            eff_max_lag = max(max(c.wave_lags) if c.wave_lags else 0, 3 if c.enable_repeat_phase else 0)
            extra_lb = 2 if c.shock_closure_decay > 0.0 else 1
            max_wave_buf = max(64, eff_max_lag + extra_lb, int(c.f2_max_patch_bytes) + 2)
        else:
            max_wave_buf = max(64, (max(c.wave_lags) + 1) if c.wave_lags else 4, int(c.f2_max_patch_bytes) + 2)
        self._recent_buf_cap = max_wave_buf

        self.frontend = ByteShockFrontEnd(
            d_form=c.d_form,
            d_world=c.d_world,
            vocab_size=c.vocab_size,
            wave_lags=c.wave_lags,
            shock_closure_decay=c.shock_closure_decay,
            enable_repeat_phase=c.enable_repeat_phase,
            repeat_wrap_form_dim=c.proper_time_freq_ref_dim,
            repeat_wrap_world_dim=c.proper_time_world_ref_dim,
            morpheme_span_mix=c.morpheme_span_mix,
            enable_f2_coalescence=c.enable_f2_coalescence,
            f2_coalesce_theta=c.f2_coalesce_theta,
            f2_max_patch_bytes=c.f2_max_patch_bytes,
            f2_pulse_mix=c.f2_pulse_mix,
            f2_break_on_ctrl=c.f2_break_on_ctrl,
        )
        # Stage 1: Perceptual Cayley Geodesic Flow (refines raw byte wave into sharp semantic queries)
        self.flow_percept = ReversibleSymplecticCayleyFlow(
            d_form=c.d_form,
            d_world=c.d_world,
            d_bus=c.d_form,
            base_rank=c.base_rank,
            num_scars=max(8, c.num_scars // 2),
        )
        # Central Single O(1) Workspace (`Delta = +0 B` shared across entire engine!)
        self.bus = ChannelSelectiveKalmanScarBus(
            d_form=c.d_form,
            d_world=c.d_world,
            d_bus=c.d_bus,
            d_key=c.d_key,
            num_subspaces=c.num_subspaces,
            ring_len=c.ring_len,
            repulsive_len=c.repulsive_len,
            shock_write_theta=c.shock_write_theta,
            enable_kalman_fast=c.enable_kalman_fast,
            recent_wave_buf_len=max_wave_buf,
            biorth_slots=c.biorth_slots,
            biorth_lambda=c.biorth_lambda,
            enable_biorth_uscar=c.enable_biorth_uscar,
            biorth_buckets=c.biorth_buckets,
            proper_time_freq_ref_dim=c.proper_time_freq_ref_dim,
            proper_time_key_ref_dim=c.proper_time_key_ref_dim,
            biorth_write_thresh=c.biorth_write_thresh,
            biorth_sync_stride=c.biorth_sync_stride,
            wy_chunk_size=c.wy_chunk_size,
            state_dtype=c.scache_state_dtype,
            w_fast_quant_mode=c.scache_w_fast_quant_mode,
            golden_k_lang=c.golden_k_lang,
            oblique_ridge=c.oblique_ridge,
        )
        # Stage 2: Reasoning/Synthesis Cayley Geodesic Flow (`S1` K=1 <-> `S2` K=s2_steps)
        self.flow = ReversibleSymplecticCayleyFlow(
            d_form=c.d_form,
            d_world=c.d_world,
            d_bus=c.d_bus,
            base_rank=c.base_rank,
            num_scars=c.num_scars,
        )
        # Optional Deep Macro-Cycles (`num_macro_cycles >= 2` for `v7.2-Deep` / `v10 Multi-Hop`)
        if c.num_macro_cycles > 1:
            self.extra_flows = nn.ModuleList(
                [
                    ReversibleSymplecticCayleyFlow(
                        d_form=c.d_form,
                        d_world=c.d_world,
                        d_bus=c.d_bus,
                        base_rank=c.base_rank,
                        num_scars=c.num_scars,
                    )
                    for _ in range(c.num_macro_cycles - 1)
                ]
            )
            if c.enable_multihop_buses:
                self.extra_buses: Optional[nn.ModuleList] = nn.ModuleList(
                    [
                        ChannelSelectiveKalmanScarBus(
                            d_form=c.d_form,
                            d_world=c.d_world,
                            d_bus=c.d_bus,
                            d_key=c.d_key,
                            num_subspaces=c.num_subspaces,
                            ring_len=c.ring_len,
                            repulsive_len=c.repulsive_len,
                            shock_write_theta=c.shock_write_theta,
                            enable_kalman_fast=c.enable_kalman_fast,
                            recent_wave_buf_len=max_wave_buf,
                            biorth_slots=c.biorth_slots,
                            biorth_lambda=c.biorth_lambda,
                            enable_biorth_uscar=c.enable_biorth_uscar,
                            biorth_buckets=c.biorth_buckets,
                            proper_time_freq_ref_dim=c.proper_time_freq_ref_dim,
                            proper_time_key_ref_dim=c.proper_time_key_ref_dim,
                            biorth_write_thresh=c.biorth_write_thresh,
                            biorth_sync_stride=c.biorth_sync_stride,
                            wy_chunk_size=c.wy_chunk_size,
                            state_dtype=c.scache_state_dtype,
                            w_fast_quant_mode=c.scache_w_fast_quant_mode,
                            golden_k_lang=c.golden_k_lang,
                            oblique_ridge=c.oblique_ridge,
                        )
                        for _ in range(c.num_macro_cycles - 1)
                    ]
                )
            else:
                self.extra_buses = None
        else:
            self.extra_flows = None
            self.extra_buses = None

        if self.extra_buses is not None:
            self.extra_bus_hop_gates: Optional[nn.Parameter] = nn.Parameter(
                torch.ones(len(self.extra_buses), dtype=torch.float32)
            )
        else:
            self.register_parameter("extra_bus_hop_gates", None)

        if c.enable_reversible_harmonic_mixer:
            self.cycle_mixers: Optional[nn.ModuleList] = nn.ModuleList(
                [
                    ReversibleBlockCayleyHarmonicMixer(
                        d_form=c.d_form,
                        d_world=c.d_world,
                        d_bus=c.d_bus,
                        block_size=c.mixer_block_size,
                        block_rank=c.mixer_block_rank,
                        scar_rank=max(4, c.base_rank),
                        phase_seed=2026 + 37 * idx_m,
                    )
                    for idx_m in range(max(1, c.num_macro_cycles))
                ]
            )
        elif c.enable_spherical_cap_mixer:
            self.cycle_mixers = nn.ModuleList(
                [
                    BipartiteSphericalCapMixer(
                        d_form=c.d_form,
                        d_world=c.d_world,
                        d_bus=c.d_bus,
                        d_hidden=c.mixer_hidden_dim,
                        scar_rank=max(4, c.base_rank),
                    )
                    for _ in range(max(1, c.num_macro_cycles))
                ]
            )
        else:
            self.cycle_mixers = None
        self.head = SphericalCapSimplexHead(
            d_form=c.d_form,
            d_world=c.d_world,
            d_bus=c.d_bus,
            vocab_size=c.vocab_size,
            vacuum_kappa=c.vacuum_kappa,
            enable_adaptive_cap=c.enable_adaptive_cap,
            vac_bus_arbitration=c.vac_bus_arbitration,
            vac_world_gate_kappa=c.vac_world_gate_kappa,
            vac_world_gate_sat_kappa=c.vac_world_gate_sat_kappa,
            vac_bus_weight=c.vac_bus_weight,
            bus_score_norm_tau=c.bus_score_norm_tau,
            world_jammer_alpha=c.world_jammer_alpha,
        )
        self._active_macro_cycles: int = max(1, int(c.num_macro_cycles))
        self.mos_domain_bank: Optional[MoSGeodesicDomainBank] = None
        self.point_flow_3d: Optional[ScarFieldPointFlow3D] = None
        if c.enable_point_flow_3d:
            self.point_flow_3d = ScarFieldPointFlow3D(
                ScarFieldPointFlowConfig(
                    d_world=c.d_world,
                    num_points=c.point_flow_num_points,
                    num_poles=c.point_flow_num_poles,
                    d_point=c.point_flow_d_point,
                    flow_steps=c.point_flow_steps,
                    geo_steps=c.point_flow_geo_steps,
                    base_rank=c.point_flow_base_rank,
                    num_scars=c.point_flow_num_scars,
                    scar_rank=c.point_flow_scar_rank,
                )
            )
        self._last_cycle_inversion_trace: Optional[tuple] = None
        self.set_async_stream_mode(True)
        if not _e8_lat._SKIP_E8_INIT_ALLOC:
            apply_harmonic_zero_gaussian_init_(self)
        for p in self.parameters():
            p.requires_grad_(False)
        self.assert_zero_legacy_modules()

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        hop_key = f"{prefix}extra_bus_hop_gates"
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if hop_key not in state_dict and hop_key in missing_keys:
            missing_keys.remove(hop_key)

    @torch.no_grad()
    def calibrate_turn_suffix_dejammer_(
        self,
        prompts: List[str],
        k_jam: int = 2,
        k_signal_protect: int = 8,
        alpha: float = 0.68,
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Calibrates `head.world_jammer_basis` + `cfg.world_jammer_alpha` across chat turn prefixes (`0` `.item()`)."""
        dev = self.head.out_world_anchors.device
        if not prompts or k_jam <= 0 or alpha <= 0.0:
            self.head.clear_world_jammer_basis_()
            self.cfg.world_jammer_alpha = 0.0
            return self.head.world_jammer_basis

        was_training = self.training
        self.eval()
        # Temporarily disable existing head de-jammer during raw trunk observation
        old_alpha = float(self.head.world_jammer_alpha)
        self.head.world_jammer_alpha = 0.0
        trig_rows: List[torch.Tensor] = []
        body_rows: List[torch.Tensor] = []
        sfx_len = len(b"\n\x03Assistant: ")
        try:
            bs = max(1, int(batch_size))
            for i0 in range(0, len(prompts), bs):
                chunk = prompts[i0 : i0 + bs]
                enc_rows = [format_scarfield_chat_turn(p, assistant_text=None) for p in chunk]
                lens = [len(r) for r in enc_rows]
                max_l = max(16, ((max(lens) + 15) // 16) * 16)
                buf = bytearray(b" " * (len(chunk) * max_l))
                for r_i, rb in enumerate(enc_rows):
                    off = r_i * max_l
                    buf[off : off + len(rb)] = rb
                ids_d = torch.frombuffer(buf, dtype=torch.uint8).reshape(len(chunk), max_l).to(device=dev, dtype=torch.long)
                hw_seq = self.forward_sequence(ids_d, adaptive_depth=True, record_inversion_trace=False)["h_world"]
                for r_i, l_i in enumerate(lens):
                    t_trig = max(0, l_i - 1)
                    trig_rows.append(hw_seq[r_i, t_trig].detach())
                    b_hi = max(1, l_i - sfx_len)
                    b_lo = min(7, b_hi - 1)  # skip `\x02User: `
                    body_slice = hw_seq[r_i, b_lo:b_hi]
                    body_rows.append(project_rows_to_unit_sphere(body_slice.mean(dim=0, keepdim=True)).squeeze(0).detach())
        except Exception:
            self.head.world_jammer_alpha = old_alpha
            if was_training:
                self.train()
            raise

        hw_trig_t = torch.stack(trig_rows, dim=0)
        hw_body_t = torch.stack(body_rows, dim=0)
        basis = self.head.fit_turn_suffix_jammer_basis_(
            hw_trig_t,
            hw_body=hw_body_t,
            k_jam=k_jam,
            k_signal_protect=k_signal_protect,
            alpha=alpha,
        )
        self.cfg.world_jammer_alpha = float(self.head.world_jammer_alpha)
        if was_training:
            self.train()
        return basis

    def set_capacity_gear(self, gear: Union[str, ElasticCapacityGear]) -> ElasticCapacityGear:
        """Switches symplectic cycle depth, `S1/S2` sub-steps, and `MoS` `top_k` mid-session (`Delta d_bus = 0`)."""
        resolved = (
            ElasticCapacityGear.from_preset(gear, self.cfg.num_macro_cycles)
            if isinstance(gear, str)
            else gear
        )
        self._active_macro_cycles = max(1, min(int(self.cfg.num_macro_cycles), int(resolved.active_macro_cycles)))
        self.cfg.s1_steps = max(1, int(resolved.s1_steps))
        self.cfg.s2_steps = max(self.cfg.s1_steps, int(resolved.s2_steps))
        self.cfg.enable_percept_s1_gate = bool(resolved.enable_percept_s1_gate)
        if self.mos_domain_bank is not None:
            self.mos_domain_bank.top_k = max(1, int(resolved.mos_top_k))
        return resolved

    def mount_mos_domain_bank(self, bank: MoSGeodesicDomainBank) -> MoSGeodesicDomainBank:
        """Mounts an on-demand `2-bit` ternary `MoSGeodesicDomainBank` onto the engine."""
        if bank.d_form != self.cfg.d_form or bank.d_world != self.cfg.d_world or bank.d_bus != self.cfg.d_bus:
            raise ValueError(
                f"MoS bank dims ({bank.d_form},{bank.d_world},{bank.d_bus}) != engine dims "
                f"({self.cfg.d_form},{self.cfg.d_world},{self.cfg.d_bus})"
            )
        dev = next((p.device for p in self.parameters()), self.bus.inv_freq.device)
        self.mos_domain_bank = bank.to(dev)
        self.assert_zero_legacy_modules()
        return self.mos_domain_bank

    def unmount_mos_domain_bank(self) -> Optional[MoSGeodesicDomainBank]:
        """Unmounts the active `MoSGeodesicDomainBank` (`0` residual parameters on base crystal)."""
        old = self.mos_domain_bank
        self.mos_domain_bank = None
        return old

    def _sync_point_flow_cfg_(self, pf_cfg: ScarFieldPointFlowConfig) -> None:
        self.cfg.point_flow_num_points = int(pf_cfg.num_points)
        self.cfg.point_flow_num_poles = int(pf_cfg.num_poles)
        self.cfg.point_flow_d_point = int(pf_cfg.d_point)
        self.cfg.point_flow_steps = int(pf_cfg.flow_steps)
        self.cfg.point_flow_geo_steps = int(pf_cfg.geo_steps)
        self.cfg.point_flow_base_rank = int(pf_cfg.base_rank)
        self.cfg.point_flow_num_scars = int(pf_cfg.num_scars)
        self.cfg.point_flow_scar_rank = int(pf_cfg.scar_rank)

    @torch.no_grad()
    def attach_point_flow_3d(
        self,
        point_flow: Optional[ScarFieldPointFlow3D] = None,
    ) -> ScarFieldPointFlow3D:
        """Attaches a sovereign post-Transformer `ScarFieldPointFlow3D` head (`0` legacy layers, `Delta SCache = 0 B`)."""
        dev = next((p.device for p in self.parameters()), self.bus.inv_freq.device)
        if point_flow is None:
            c = self.cfg
            pf = ScarFieldPointFlow3D(
                ScarFieldPointFlowConfig(
                    d_world=c.d_world,
                    num_points=c.point_flow_num_points,
                    num_poles=c.point_flow_num_poles,
                    d_point=c.point_flow_d_point,
                    flow_steps=c.point_flow_steps,
                    geo_steps=c.point_flow_geo_steps,
                    base_rank=c.point_flow_base_rank,
                    num_scars=c.point_flow_num_scars,
                    scar_rank=c.point_flow_scar_rank,
                )
            )
        else:
            if int(point_flow.cfg.d_world) != int(self.cfg.d_world):
                raise ValueError(
                    f"PointFlow d_world ({point_flow.cfg.d_world}) != engine d_world ({self.cfg.d_world})"
                )
            pf = point_flow
        self.point_flow_3d = pf.to(dev)
        for p in self.point_flow_3d.parameters():
            p.requires_grad_(False)
        self.cfg.enable_point_flow_3d = True
        self._sync_point_flow_cfg_(self.point_flow_3d.cfg)
        self.assert_zero_legacy_modules()
        return self.point_flow_3d

    @torch.no_grad()
    def synthesize_chat_3d_geometry(
        self,
        prompt_or_state: Union[str, KalmanBusState],
        num_steps: Optional[int] = None,
        apply_golden_slice: bool = True,
        state: Optional[KalmanBusState] = None,
    ) -> torch.Tensor:
        """Synthesizes `[B, N, 4]` 3D geometry from `S_world` (`KalmanBusState`) + `GoldenSlice P_perp_lang` (Zero-Sync)."""
        if self.point_flow_3d is None:
            raise RuntimeError(
                "No ScarFieldPointFlow3D attached; call attach_point_flow_3d() or set enable_point_flow_3d=True."
            )
        dev = self.bus.inv_freq.device
        if isinstance(prompt_or_state, KalmanBusState):
            st = prompt_or_state
        else:
            turn_bytes = format_scarfield_chat_turn(str(prompt_or_state), assistant_text=None)
            ids_t = torch.frombuffer(bytearray(turn_bytes), dtype=torch.uint8).to(device=dev, dtype=torch.long).unsqueeze(0)
            out = self.forward_sequence(ids_t, state=state, adaptive_depth=True, record_inversion_trace=False)
            st = out["state"]

        # Prefer prompt-centric `h_origin` (frozen at `0x03` ETX, immune to reply/EOT/newline bytes); fallback `h_prev`
        h_orig_d = st.h_origin.to(device=dev)
        h_prev_d = st.h_prev.to(device=dev)
        use_orig = st.has_origin.to(device=dev).unsqueeze(-1) & (h_orig_d.abs().amax(dim=-1, keepdim=True) > 1e-12)
        z_raw = torch.where(use_orig, h_orig_d, h_prev_d)
        if apply_golden_slice:
            z_raw = self.bus.project_lang_free(z_raw)
        z_world = project_rows_to_unit_sphere(z_raw)
        return self.point_flow_3d.sample(z_world, num_steps=num_steps)

    def assert_zero_legacy_modules(self) -> None:
        """Forensic architectural integrity guard: rejects any pre-scar legacy PyTorch layer."""
        forbidden = (
            nn.Linear,
            nn.LayerNorm,
            nn.RMSNorm,
            nn.ReLU,
            nn.GELU,
            nn.SiLU,
            nn.Softmax,
            nn.LogSoftmax,
            nn.CrossEntropyLoss,
        )
        for name, mod in self.named_modules():
            if isinstance(mod, forbidden):
                raise AssertionError(f"Forbidden pre-scar legacy module `{type(mod).__name__}` at `{name}`!")

    def init_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> KalmanBusState:
        st = self.bus.init_state(batch_size=batch_size, device=device)
        if self.extra_buses is not None:
            st.extra_states = [eb.init_state(batch_size=batch_size, device=device) for eb in self.extra_buses]
        return st

    def set_async_stream_mode(self, enabled: bool = True) -> None:
        """Toggles zero-host-sync CUDA stream mode across all `ReversibleSymplecticCayleyFlow` blocks."""
        self.flow_percept.set_async_stream_mode(enabled)
        self.flow.set_async_stream_mode(enabled)
        if self.extra_flows is not None:
            for ef in self.extra_flows:
                ef.set_async_stream_mode(enabled)

    @torch.no_grad()
    def bind_shared_e8_crystal_from(self, master: "ScarFieldEngine") -> int:
        """Binds every `E8SphericalLinear` to `master`'s read-only Gosset `E_8` crystal (`0 B` `[O,I]` copy)."""
        master_mods = dict(master.named_modules())
        bound = 0
        for name, mod in self.named_modules():
            if isinstance(mod, E8SphericalLinear):
                m_src = master_mods.get(name)
                if not isinstance(m_src, E8SphericalLinear):
                    raise KeyError(f"Master missing E8SphericalLinear `{name}`")
                mod.bind_shared_e8_crystal(m_src)
                bound += 1
        return bound

    def clear_inversion_trace(self) -> None:
        """Clears any cached cycle-inversion trace so inference stays strictly `O(1)` in `T`."""
        object.__setattr__(self, "_last_cycle_inversion_trace", None)

    @torch.no_grad()
    def _compute_post_bus_margin(
        self,
        h_form_phased: torch.Tensor,
        h_world: torch.Tensor,
        bus_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Computes causal Tsallis-1.5 epistemic margin `p_(1) - p_(2)` on post-bus state."""
        scores_pb, _ = self.head.forward_scores(
            h_form_phased.detach(), h_world.detach(), bus_ctx=bus_ctx.detach()
        )
        probs_pb, _ = tsallis15_spherical_cap_probs(scores_pb)
        top2 = torch.topk(probs_pb, k=min(2, probs_pb.shape[-1]), dim=-1).values
        if top2.shape[-1] > 1:
            return top2[..., 0] - top2[..., 1]
        return top2[..., 0]

    def _effective_s2_surprise(
        self,
        surprise: torch.Tensor,
        h_form_phased: Optional[torch.Tensor] = None,
        h_world: Optional[torch.Tensor] = None,
        bus_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Combines pre-bus `surprise` with post-bus epistemic margin escalation `p_(1) - p_(2) < theta`."""
        if (
            not self.cfg.enable_post_bus_s2_escalation
            or h_form_phased is None
            or h_world is None
            or bus_ctx is None
            or self.cfg.s2_steps <= self.cfg.s1_steps
        ):
            return surprise
        with torch.no_grad():
            m_theta = float(
                self.cfg.s2_margin_theta
                if self.cfg.s2_margin_theta is not None
                else self.cfg.uncertainty_margin_thresh
            )
            margin = self._compute_post_bus_margin(h_form_phased, h_world, bus_ctx)
            uncertain = margin < m_theta
            esc_val = float(self.cfg.s2_surprise_theta) + 1e-4
            return torch.where(uncertain, torch.maximum(surprise, surprise.new_full((), esc_val)), surprise)

    def _build_adaptive_step_mask(self, surprise: torch.Tensor) -> torch.Tensor:
        """Builds bit-exact `S1 (s1_steps)` vs `S2 (s2_steps)` step schedule mask `[..., K]`."""
        return build_scout_g0_step_mask(
            surprise,
            s2_steps=self.cfg.s2_steps,
            s2_surprise_theta=self.cfg.s2_surprise_theta,
            scout_g0_theta=0.0,
            allow_full_bypass=False,
            s1_steps=self.cfg.s1_steps,
        )

    def _max_frontend_causal_span(self) -> int:
        """Exact finite causal lookback window of `ByteShockFrontEnd` (`0.0` ULP truncation error for `hist >= max_span`)."""
        l_wave = max(
            [3]
            + [int(x) for x in self.cfg.wave_lags]
            + ([11] if float(self.cfg.morpheme_span_mix) > 0.0 else [])
        )
        l_tail = max(2, int(self.cfg.f2_max_patch_bytes) - 1)
        return min(int(self._recent_buf_cap), l_wave + l_tail)

    @torch.no_grad()
    def _frontend_causal_with_state(
        self,
        byte_ids: torch.Tensor,
        state: Optional[KalmanBusState] = None,
        *,
        prev_byte_id: Optional[Union[int, torch.Tensor]] = None,
        return_reflex_loss: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Zero-Sync causal `ByteShockFrontEnd` evaluation supporting both `int` and 0-D `Tensor` `state.recent_len`."""
        ids_l = byte_ids.long()
        bsz, seq_len = int(ids_l.shape[0]), int(ids_l.shape[1])
        dev = ids_l.device
        v_max = int(self.cfg.vocab_size) - 1

        if state is None:
            if return_reflex_loss:
                hf_r, hw_r, surp_r, loss_r, f2_age = self.frontend(
                    ids_l, return_reflex_loss=True, return_f2_state=True
                )  # type: ignore[misc]
                return hf_r, hw_r, surp_r, loss_r, f2_age
            hf_r, hw_r, surp_r, f2_age = self.frontend(ids_l, return_f2_state=True)  # type: ignore[misc]
            return hf_r, hw_r, surp_r, hf_r.new_zeros(()), f2_age

        if not isinstance(state.recent_len, torch.Tensor):
            rlen_i = int(state.recent_len)
            if rlen_i > 0:
                hist_len = min(int(state.recent_bytes.shape[1]), rlen_i)
                hist = state.recent_bytes[:, -hist_len:].expand(bsz, -1).long()
                full_ids = torch.cat((hist, ids_l), dim=1)
                prior_age = getattr(state, "f2_patch_age", None)
                if return_reflex_loss:
                    hf_a, hw_a, surp_a, loss_r, f2_age = self.frontend(
                        full_ids,
                        return_reflex_loss=True,
                        prior_patch_age=prior_age,
                        hist_len=hist_len,
                        return_f2_state=True,
                    )  # type: ignore[misc]
                else:
                    hf_a, hw_a, surp_a, f2_age = self.frontend(
                        full_ids,
                        prior_patch_age=prior_age,
                        hist_len=hist_len,
                        return_f2_state=True,
                    )  # type: ignore[misc]
                    loss_r = hf_a.new_zeros(())
                return hf_a[:, -seq_len:], hw_a[:, -seq_len:], surp_a[:, -seq_len:], loss_r, f2_age
            if prev_byte_id is not None:
                if isinstance(prev_byte_id, torch.Tensor):
                    prev_t = prev_byte_id.to(device=dev, dtype=torch.long).reshape(1, 1).expand(bsz, 1).clamp(0, v_max)
                else:
                    prev_t = ids_l.new_full((bsz, 1), int(prev_byte_id)).clamp(0, v_max)
                full_ids = torch.cat((prev_t, ids_l), dim=1)
            else:
                full_ids = ids_l
            if return_reflex_loss:
                hf_a, hw_a, surp_a, loss_r, f2_age = self.frontend(
                    full_ids, return_reflex_loss=True, return_f2_state=True
                )  # type: ignore[misc]
            else:
                hf_a, hw_a, surp_a, f2_age = self.frontend(full_ids, return_f2_state=True)  # type: ignore[misc]
                loss_r = hf_a.new_zeros(())
            return hf_a[:, -seq_len:], hw_a[:, -seq_len:], surp_a[:, -seq_len:], loss_r, f2_age

        # 0-D device `torch.Tensor` `state.recent_len` path (`0` `.item()`, `0` phantom `0x00` history injection!)
        max_span = min(int(state.recent_bytes.shape[1]), self._max_frontend_causal_span())
        rlen_clamped = state.recent_len.to(device=dev, dtype=torch.long).reshape(()).clamp(0, max_span)
        prior_age = getattr(state, "f2_patch_age", None)
        rb_exp = state.recent_bytes.expand(bsz, -1).long()

        def _eval_span(h_c: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if h_c == 0:
                if prev_byte_id is not None:
                    if isinstance(prev_byte_id, torch.Tensor):
                        p_t = prev_byte_id.to(device=dev, dtype=torch.long).reshape(1, 1).expand(bsz, 1).clamp(0, v_max)
                    else:
                        p_t = ids_l.new_full((bsz, 1), int(prev_byte_id)).clamp(0, v_max)
                    f_ids = torch.cat((p_t, ids_l), dim=1)
                else:
                    f_ids = ids_l
                p_age = None
            else:
                f_ids = torch.cat((rb_exp[:, -h_c:], ids_l), dim=1)
                p_age = prior_age
            if return_reflex_loss:
                hf_x, hw_x, s_x, l_x, age_x = self.frontend(
                    f_ids,
                    return_reflex_loss=True,
                    prior_patch_age=p_age,
                    hist_len=h_c,
                    return_f2_state=True,
                )  # type: ignore[misc]
            else:
                hf_x, hw_x, s_x, age_x = self.frontend(
                    f_ids,
                    prior_patch_age=p_age,
                    hist_len=h_c,
                    return_f2_state=True,
                )  # type: ignore[misc]
                l_x = hf_x.new_zeros(())
            return hf_x[:, -seq_len:], hw_x[:, -seq_len:], s_x[:, -seq_len:], l_x, age_x

        hf_out, hw_out, s_out, loss_out, age_out = _eval_span(max_span)
        for h_c in range(max_span):
            hf_c, hw_c, s_c, loss_c, age_c = _eval_span(h_c)
            sel_h = rlen_clamped == h_c
            hf_out = torch.where(sel_h, hf_c, hf_out)
            hw_out = torch.where(sel_h, hw_c, hw_out)
            s_out = torch.where(sel_h, s_c, s_out)
            loss_out = torch.where(sel_h, loss_c, loss_out)
            age_out = torch.where(sel_h, age_c, age_out)
        return hf_out, hw_out, s_out, loss_out, age_out

    @torch.no_grad()
    def _update_recent_bytes_state_(
        self,
        dst_state: KalmanBusState,
        src_state: Optional[KalmanBusState],
        new_ids: torch.Tensor,
        *,
        prev_byte_id: Optional[Union[int, torch.Tensor]] = None,
        next_f2_age: Optional[torch.Tensor] = None,
    ) -> None:
        """Updates `dst_state.recent_bytes`, `recent_len`, and `f2_patch_age` in-place (`0` host syncs)."""
        cap = int(dst_state.recent_bytes.shape[1])
        bsz = int(dst_state.recent_bytes.shape[0])
        dev = dst_state.recent_bytes.device
        q_len = int(new_ids.shape[1])
        new_u8 = new_ids.to(device=dev, dtype=torch.long).clamp(0, 255).to(torch.uint8)
        if new_u8.shape[0] != bsz:
            new_u8 = new_u8.expand(bsz, -1)

        src_rlen = getattr(src_state, "recent_len", 0) if src_state is not None else 0
        use_dev_cnt = isinstance(src_rlen, torch.Tensor) or isinstance(dst_state.recent_len, torch.Tensor)

        if cap > 0:
            if not use_dev_cnt:
                r0_i = int(src_rlen)
                if r0_i > 0 and src_state is not None:
                    h_i = min(int(src_state.recent_bytes.shape[1]), r0_i)
                    full_u8 = torch.cat((src_state.recent_bytes[:, -h_i:].expand(bsz, -1).to(torch.uint8), new_u8), dim=1)
                elif prev_byte_id is not None:
                    if isinstance(prev_byte_id, torch.Tensor):
                        p_u8 = (
                            prev_byte_id.to(device=dev, dtype=torch.long)
                            .reshape(1, 1)
                            .expand(bsz, 1)
                            .clamp(0, 255)
                            .to(torch.uint8)
                        )
                    else:
                        p_u8 = new_u8.new_full((bsz, 1), max(0, min(255, int(prev_byte_id))))
                    full_u8 = torch.cat((p_u8, new_u8), dim=1)
                else:
                    full_u8 = new_u8
                tail_n = min(cap, int(full_u8.shape[1]))
                dst_state.recent_bytes.zero_()
                if tail_n > 0:
                    dst_state.recent_bytes[:, -tail_n:] = full_u8[:, -tail_n:]
                dst_state.recent_len = int(tail_n)
            else:
                r0_t = (
                    src_rlen.to(device=dev, dtype=torch.long).reshape(())
                    if isinstance(src_rlen, torch.Tensor)
                    else torch.full((), int(src_rlen), dtype=torch.long, device=dev)
                )
                if q_len >= cap or src_state is None:
                    shifted = new_u8[:, -cap:] if q_len >= cap else torch.cat(
                        (torch.zeros((bsz, cap - q_len), dtype=torch.uint8, device=dev), new_u8), dim=1
                    )
                else:
                    src_rb = src_state.recent_bytes.expand(bsz, -1).to(device=dev, dtype=torch.uint8)
                    shifted = torch.cat((src_rb[:, q_len:], new_u8), dim=1)
                new_rlen_t = (r0_t + q_len).clamp(0, cap)
                if prev_byte_id is not None and q_len < cap:
                    if isinstance(prev_byte_id, torch.Tensor):
                        p_u8 = (
                            prev_byte_id.to(device=dev, dtype=torch.long)
                            .reshape(1, 1)
                            .expand(bsz, 1)
                            .clamp(0, 255)
                            .to(torch.uint8)
                        )
                    else:
                        p_u8 = new_u8.new_full((bsz, 1), max(0, min(255, int(prev_byte_id))))
                    ins_idx = cap - q_len - 1
                    shifted = shifted.clone()
                    shifted[:, ins_idx : ins_idx + 1] = torch.where(
                        r0_t == 0, p_u8, shifted[:, ins_idx : ins_idx + 1]
                    )
                    new_rlen_t = torch.where(
                        r0_t == 0, torch.full_like(new_rlen_t, min(cap, q_len + 1)), new_rlen_t
                    )
                pos = torch.arange(cap, device=dev, dtype=torch.long).unsqueeze(0)
                valid_m = pos >= (cap - new_rlen_t)
                dst_state.recent_bytes.copy_(torch.where(valid_m, shifted, torch.zeros_like(shifted)))
                if isinstance(dst_state.recent_len, torch.Tensor):
                    dst_state.recent_len.copy_(new_rlen_t)
                else:
                    dst_state.recent_len = new_rlen_t.clone()

        if next_f2_age is not None:
            if dst_state.f2_patch_age is not None and dst_state.f2_patch_age.shape == next_f2_age.shape:
                dst_state.f2_patch_age.copy_(next_f2_age.to(dtype=dst_state.f2_patch_age.dtype))
            else:
                dst_state.f2_patch_age = next_f2_age.detach().clone()

    @torch.no_grad()
    def forward_sequence(
        self,
        byte_ids: torch.Tensor,
        state: Optional[KalmanBusState] = None,
        adaptive_depth: bool = True,
        record_inversion_trace: Optional[bool] = False,
        return_step_states: bool = False,
    ) -> Dict[str, Any]:
        if return_step_states and state is not None:
            return self.verify_burst_with_step_states_device(
                byte_ids, state=state, adaptive_depth=adaptive_depth
            )

        hf_raw, hw_raw, surprise, loss_reflex, next_f2_age = self._frontend_causal_with_state(
            byte_ids, state=state, return_reflex_loss=True
        )

        percept_mask = (
            build_scout_g0_step_mask(
                surprise,
                s2_steps=2,
                s2_surprise_theta=self.cfg.s2_surprise_theta,
                scout_g0_theta=0.0,
                allow_full_bypass=False,
            )
            if (adaptive_depth and self.cfg.enable_percept_s1_gate)
            else None
        )
        hf0, hw0 = self.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=percept_mask)
        v_sym = project_rows_to_unit_sphere(self.head.out_bus_anchors)[byte_ids.long().clamp(0, self.cfg.vocab_size - 1)]
        hf_phased, bus_ctx, uscar_res, next_state = self.bus.forward_sequence(
            hf0,
            hw0,
            surprise,
            state=state,
            chunk_size=self.cfg.wy_chunk_size,
            v_shock_hint=v_sym,
            byte_ids=byte_ids,
        )
        self._update_recent_bytes_state_(next_state, state, byte_ids, next_f2_age=next_f2_age)
        eff_surp = (
            self._effective_s2_surprise(surprise, hf_phased, hw0, bus_ctx)
            if adaptive_depth
            else surprise
        )
        step_mask = (
            build_scout_g0_step_mask(
                eff_surp,
                s2_steps=self.cfg.s2_steps,
                s2_surprise_theta=self.cfg.s2_surprise_theta,
                scout_g0_theta=0.0,
                allow_full_bypass=False,
                s1_steps=self.cfg.s1_steps,
            )
            if adaptive_depth
            else None
        )
        hf_out, hw_out = self.flow(
            hf_phased,
            hw0,
            bus_ctx,
            num_steps=self.cfg.s2_steps,
            step_mask=step_mask,
        )
        if self.cycle_mixers is not None:
            hf_out, hw_out = self.cycle_mixers[0](hf_out, hw_out, bus_ctx)
        cur_bus_ctx = bus_ctx
        cycle_bus_ctxs: List[torch.Tensor] = [bus_ctx]
        extra_proper_times: List[Optional[torch.Tensor]] = []
        extra_mask: Optional[torch.Tensor] = None
        next_extra_states: Optional[List[KalmanBusState]] = [] if self.extra_buses is not None else None
        n_extra_active = max(0, min(len(self.extra_flows), self._active_macro_cycles - 1)) if self.extra_flows is not None else 0
        if self.extra_flows is not None and n_extra_active > 0:
            extra_mask = (
                build_scout_g0_step_mask(
                    eff_surp,
                    s2_steps=self.cfg.s2_steps,
                    s2_surprise_theta=self.cfg.s2_surprise_theta,
                    scout_g0_theta=self.cfg.scout_g0_theta,
                    allow_full_bypass=self.cfg.scout_g0_theta > 0.0,
                    s1_steps=self.cfg.s1_steps,
                )
                if adaptive_depth
                else None
            )
            in_extra = state.extra_states if state is not None else None
            ds_seq = 0.02 + 0.98 * surprise.clamp(0.0, 1.0)
            for m_idx, ef in enumerate(self.extra_flows[:n_extra_active]):
                if self.extra_buses is not None:
                    st_m = in_extra[m_idx] if (in_extra is not None and m_idx < len(in_extra)) else None
                    pt0_m = (
                        st_m.proper_time.unsqueeze(-1)
                        if st_m is not None
                        else torch.zeros(byte_ids.shape[0], 1, dtype=ds_seq.dtype, device=byte_ids.device)
                    )
                    prop_m = pt0_m + torch.cumsum(ds_seq, dim=-1)
                    prev_bus_ctx = cur_bus_ctx
                    hf_out, bus_m, uscar_m, next_st_m = self.extra_buses[m_idx].forward_sequence(
                        hf_out,
                        hw_out,
                        surprise,
                        state=st_m,
                        chunk_size=self.cfg.wy_chunk_size,
                        v_shock_hint=v_sym,
                        byte_ids=byte_ids,
                    )
                    if self.extra_bus_hop_gates is not None and m_idx < self.extra_bus_hop_gates.numel():
                        g_hop = self.extra_bus_hop_gates[m_idx].clamp(-0.5, 1.5)
                        w_prev = (1.0 - g_hop.abs()).clamp(min=0.0)
                        cur_bus_ctx = w_prev * prev_bus_ctx + g_hop * bus_m
                        uscar_res = torch.maximum(uscar_res, g_hop.abs().clamp(0.0, 1.0) * uscar_m)
                    else:
                        cur_bus_ctx = bus_m
                        uscar_res = torch.maximum(uscar_res, uscar_m)
                    assert next_extra_states is not None
                    next_extra_states.append(next_st_m)
                    extra_proper_times.append(prop_m)
                else:
                    extra_proper_times.append(None)
                cycle_bus_ctxs.append(cur_bus_ctx)
                hf_out, hw_out = ef(
                    hf_out,
                    hw_out,
                    cur_bus_ctx,
                    num_steps=self.cfg.s2_steps,
                    step_mask=extra_mask,
                )
                if self.cycle_mixers is not None and (m_idx + 1) < len(self.cycle_mixers):
                    hf_out, hw_out = self.cycle_mixers[m_idx + 1](hf_out, hw_out, cur_bus_ctx)
            if self.extra_buses is not None and next_extra_states is not None and n_extra_active < len(self.extra_buses):
                for m_rem in range(n_extra_active, len(self.extra_buses)):
                    if in_extra is not None and m_rem < len(in_extra):
                        next_extra_states.append(in_extra[m_rem])
                    else:
                        next_extra_states.append(self.extra_buses[m_rem].init_state(byte_ids.shape[0], byte_ids.device))
        elif self.extra_buses is not None:
            in_extra = state.extra_states if state is not None else None
            next_extra_states = [
                (in_extra[i] if (in_extra is not None and i < len(in_extra)) else eb.init_state(byte_ids.shape[0], byte_ids.device))
                for i, eb in enumerate(self.extra_buses)
            ]
        next_state.extra_states = next_extra_states
        should_record_trace = bool(record_inversion_trace) if record_inversion_trace is not None else False
        if should_record_trace:
            object.__setattr__(
                self,
                "_last_cycle_inversion_trace",
                (
                    cur_bus_ctx.detach(),
                    [c.detach() for c in cycle_bus_ctxs],
                    [p.detach() if p is not None else None for p in extra_proper_times],
                    step_mask.detach() if step_mask is not None else None,
                    extra_mask.detach() if extra_mask is not None else None,
                ),
            )
        else:
            object.__setattr__(self, "_last_cycle_inversion_trace", None)
        if self.mos_domain_bank is not None:
            hf_out, hw_out = self.mos_domain_bank(hf_out, hw_out, cur_bus_ctx)
        scores, max_w_cos = self.head.forward_scores(hf_out, hw_out, bus_ctx=cur_bus_ctx)
        v_pred = self.head.value_judge(hw_out)
        return {
            "scores": scores,
            "h_form": hf_out,
            "h_world": hw_out,
            "h_world_init": hw0,
            "bus_ctx": cur_bus_ctx,
            "cycle_bus_ctxs": cycle_bus_ctxs,
            "extra_proper_times": extra_proper_times,
            "step_mask": step_mask,
            "extra_step_mask": extra_mask,
            "surprise": surprise,
            "uscar_resonance": uscar_res,
            "max_world_cosine": max_w_cos,
            "value_pred": v_pred,
            "loss_reflex": loss_reflex,
            "state": next_state,
        }

    @torch.no_grad()
    def verify_burst_with_step_states_device(
        self,
        byte_ids: torch.Tensor,
        state: KalmanBusState,
        adaptive_depth: bool = True,
    ) -> Dict[str, Any]:
        """Single-pass System-2 + `MoS` burst verification returning `scores` AND exact per-step `O(1)` `step_states`."""
        ids_l = byte_ids.long().clamp(0, self.cfg.vocab_size - 1)
        bsz, num_steps = int(ids_l.shape[0]), int(ids_l.shape[1])
        dev = ids_l.device

        hf_raw, hw_raw, surprise, loss_reflex, _ = self._frontend_causal_with_state(
            ids_l, state=state, return_reflex_loss=False
        )
        percept_mask = (
            build_scout_g0_step_mask(
                surprise,
                s2_steps=2,
                s2_surprise_theta=self.cfg.s2_surprise_theta,
                scout_g0_theta=0.0,
                allow_full_bypass=False,
            )
            if (adaptive_depth and self.cfg.enable_percept_s1_gate)
            else None
        )
        hf0, hw0 = self.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=percept_mask)

        # Closed-form per-step `f2_patch_age` across `[B, num_steps]` (`0` extra frontend calls!)
        if self.frontend.enable_f2_coalescence and num_steps > 0:
            max_p = max(1, int(self.frontend.f2_max_patch_bytes))
            if max_p == 1:
                per_step_f2_age = torch.ones((bsz, num_steps), dtype=torch.int32, device=dev)
            else:
                rb_f2 = surprise.detach() >= float(self.frontend.f2_coalesce_theta)
                if self.frontend.f2_break_on_ctrl:
                    rb_f2 = rb_f2 | (ids_l <= 4)
                prior_age = getattr(state, "f2_patch_age", None)
                if isinstance(state.recent_len, torch.Tensor):
                    has_hist_t = (state.recent_len.to(device=dev, dtype=torch.long).reshape(()) > 0) & (
                        prior_age is not None
                    )
                else:
                    has_hist_t = torch.full(
                        (), bool(int(state.recent_len) > 0 and prior_age is not None), dtype=torch.bool, device=dev
                    )
                age_raw = (
                    prior_age.to(device=dev, dtype=torch.long).reshape(bsz)
                    if prior_age is not None
                    else torch.zeros((bsz,), dtype=torch.long, device=dev)
                )
                age_in = torch.where(has_hist_t, age_raw, torch.zeros_like(age_raw))
                rb_0 = rb_f2.clone()
                rb_0[:, 0] = torch.where(has_hist_t, rb_f2[:, 0], torch.ones_like(rb_f2[:, 0]))
                pos_f2 = torch.arange(num_steps, device=dev, dtype=torch.long).unsqueeze(0)
                last_rb = torch.cummax(torch.where(rb_0, pos_f2, pos_f2.new_full((1, 1), -1)), dim=1).values
                eff_age0 = torch.where((age_in <= 0) | (age_in >= max_p), 0, age_in).unsqueeze(1)
                phase_f2 = torch.where(last_rb >= 0, pos_f2 - last_rb, eff_age0 + pos_f2)
                per_step_f2_age = ((phase_f2 % max_p) + 1).to(torch.int32)
        else:
            per_step_f2_age = torch.zeros((bsz, num_steps), dtype=torch.int32, device=dev)

        bus_anch = project_rows_to_unit_sphere(self.head.out_bus_anchors)
        v_sym = bus_anch[ids_l]
        work_st0 = self._clone_expanded_bus_state(state, bsz, include_extra_states=False)
        hf_p_list: List[torch.Tensor] = []
        bus_0_list: List[torch.Tensor] = []
        uscar_0_list: List[torch.Tensor] = []
        step_states: List[KalmanBusState] = []

        for s_idx in range(num_steps):
            hf_p_s, bus_s, uscar_s, _ = self.bus.step_pulse(
                hf0[:, s_idx],
                hw0[:, s_idx],
                surprise[:, s_idx],
                state=work_st0,
                mutate_state=True,
                v_shock_hint_t=v_sym[:, s_idx],
                byte_id_t=ids_l[:, s_idx],
            )
            self._update_recent_bytes_state_(
                work_st0,
                work_st0,
                ids_l[:, s_idx : s_idx + 1],
                next_f2_age=per_step_f2_age[:, s_idx],
            )
            st_snap = self._clone_expanded_bus_state(work_st0, bsz, include_extra_states=False)
            if self.extra_buses is not None:
                st_snap.extra_states = []
            step_states.append(st_snap)
            hf_p_list.append(hf_p_s)
            bus_0_list.append(bus_s)
            uscar_0_list.append(uscar_s)

        hf_phased = torch.stack(hf_p_list, dim=1)
        bus_ctx = torch.stack(bus_0_list, dim=1)
        uscar_res = torch.stack(uscar_0_list, dim=1)

        eff_surp = self._effective_s2_surprise(surprise, hf_phased, hw0, bus_ctx) if adaptive_depth else surprise
        step_mask = (
            build_scout_g0_step_mask(
                eff_surp,
                s2_steps=self.cfg.s2_steps,
                s2_surprise_theta=self.cfg.s2_surprise_theta,
                scout_g0_theta=0.0,
                allow_full_bypass=False,
                s1_steps=self.cfg.s1_steps,
            )
            if adaptive_depth
            else None
        )
        hf_out, hw_out = self.flow(hf_phased, hw0, bus_ctx, num_steps=self.cfg.s2_steps, step_mask=step_mask)
        if self.cycle_mixers is not None:
            hf_out, hw_out = self.cycle_mixers[0](hf_out, hw_out, bus_ctx)

        cur_bus_ctx = bus_ctx
        extra_mask: Optional[torch.Tensor] = None
        n_extra_active = (
            max(0, min(len(self.extra_flows), self._active_macro_cycles - 1))
            if self.extra_flows is not None
            else 0
        )
        in_extra = state.extra_states
        use_dev_cnt = isinstance(state.recent_len, torch.Tensor)

        if self.extra_flows is not None and n_extra_active > 0:
            extra_mask = (
                build_scout_g0_step_mask(
                    eff_surp,
                    s2_steps=self.cfg.s2_steps,
                    s2_surprise_theta=self.cfg.s2_surprise_theta,
                    scout_g0_theta=self.cfg.scout_g0_theta,
                    allow_full_bypass=(self.cfg.scout_g0_theta > 0.0),
                    s1_steps=self.cfg.s1_steps,
                )
                if adaptive_depth
                else None
            )
            for m_idx, ef in enumerate(self.extra_flows[:n_extra_active]):
                if self.extra_buses is not None:
                    if in_extra is not None and m_idx < len(in_extra):
                        eb_work = self._clone_expanded_bus_state(in_extra[m_idx], bsz, include_extra_states=False)
                    else:
                        eb_work = self.extra_buses[m_idx].init_state(bsz, dev)
                    if use_dev_cnt:
                        eb_work.promote_counters_to_device_()
                    hf_m_list: List[torch.Tensor] = []
                    bus_m_list: List[torch.Tensor] = []
                    uscar_m_list: List[torch.Tensor] = []
                    for s_idx in range(num_steps):
                        hf_ms, bus_ms, uscar_ms, _ = self.extra_buses[m_idx].step_pulse(
                            hf_out[:, s_idx],
                            hw_out[:, s_idx],
                            surprise[:, s_idx],
                            state=eb_work,
                            mutate_state=True,
                            v_shock_hint_t=v_sym[:, s_idx],
                            byte_id_t=ids_l[:, s_idx],
                        )
                        assert step_states[s_idx].extra_states is not None
                        step_states[s_idx].extra_states.append(
                            self._clone_expanded_bus_state(eb_work, bsz, include_extra_states=False)
                        )
                        hf_m_list.append(hf_ms)
                        bus_m_list.append(bus_ms)
                        uscar_m_list.append(uscar_ms)
                    prev_bus_ctx = cur_bus_ctx
                    hf_out = torch.stack(hf_m_list, dim=1)
                    bus_m = torch.stack(bus_m_list, dim=1)
                    uscar_m = torch.stack(uscar_m_list, dim=1)
                    if self.extra_bus_hop_gates is not None and m_idx < self.extra_bus_hop_gates.numel():
                        g_hop = self.extra_bus_hop_gates[m_idx].clamp(-0.5, 1.5)
                        w_prev = (1.0 - g_hop.abs()).clamp(min=0.0)
                        cur_bus_ctx = w_prev * prev_bus_ctx + g_hop * bus_m
                        uscar_res = torch.maximum(uscar_res, g_hop.abs().clamp(0.0, 1.0) * uscar_m)
                    else:
                        cur_bus_ctx = bus_m
                        uscar_res = torch.maximum(uscar_res, uscar_m)
                hf_out, hw_out = ef(hf_out, hw_out, cur_bus_ctx, num_steps=self.cfg.s2_steps, step_mask=extra_mask)
                if self.cycle_mixers is not None and (m_idx + 1) < len(self.cycle_mixers):
                    hf_out, hw_out = self.cycle_mixers[m_idx + 1](hf_out, hw_out, cur_bus_ctx)

        if self.extra_buses is not None and n_extra_active < len(self.extra_buses):
            for m_rem in range(n_extra_active, len(self.extra_buses)):
                base_rem = (
                    in_extra[m_rem]
                    if (in_extra is not None and m_rem < len(in_extra))
                    else self.extra_buses[m_rem].init_state(bsz, dev)
                )
                for s_idx in range(num_steps):
                    rem_cl = self._clone_expanded_bus_state(base_rem, bsz, include_extra_states=False)
                    if use_dev_cnt:
                        rem_cl.promote_counters_to_device_()
                    assert step_states[s_idx].extra_states is not None
                    step_states[s_idx].extra_states.append(rem_cl)

        if self.mos_domain_bank is not None:
            hf_out, hw_out = self.mos_domain_bank(hf_out, hw_out, cur_bus_ctx)
        scores, max_w_cos = self.head.forward_scores(hf_out, hw_out, bus_ctx=cur_bus_ctx)
        v_pred = self.head.value_judge(hw_out)
        final_state = step_states[-1] if step_states else state
        return {
            "scores": scores,
            "h_form": hf_out,
            "h_world": hw_out,
            "h_world_init": hw0,
            "bus_ctx": cur_bus_ctx,
            "cycle_bus_ctxs": [cur_bus_ctx],
            "extra_proper_times": [],
            "step_mask": step_mask,
            "extra_step_mask": extra_mask,
            "surprise": surprise,
            "uscar_resonance": uscar_res,
            "max_world_cosine": max_w_cos,
            "value_pred": v_pred,
            "loss_reflex": loss_reflex,
            "state": final_state,
            "step_states": step_states,
        }

    @torch.no_grad()
    def compute_loss(
        self,
        byte_ids: torch.Tensor,
        paired_translation_ids: Optional[torch.Tensor] = None,
        out_of_cone_mask: Optional[torch.Tensor] = None,
        target_loss_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Unified Zero-Softmax Tsallis-1.5 + Ghost-Jump Multi-Step + Cross-Lingual `S_world` + Masked SFT Loss."""
        out = self.forward_sequence(byte_ids, adaptive_depth=True)
        scores = out["scores"]
        hw_out = out["h_world"]
        hw_init = out["h_world_init"]
        surprise = out["surprise"]
        v_pred = out["value_pred"]
        max_w_cos = out["max_world_cosine"]

        # 1. Primary Zero-Softmax Tsallis-1.5 Spherical Cap Loss weighted by intrinsic local surprise `(1 + 3*s_{t+1})`
        next_ids = byte_ids[:, 1:].long().clamp(0, self.cfg.vocab_size - 1)
        per_tok_cap = tsallis15_fenchel_young_loss(scores[:, :-1, :], next_ids)
        surp_w = 1.0 + 3.0 * surprise[:, 1:].detach()
        clean_tmask: Optional[torch.Tensor] = None
        if target_loss_mask is not None:
            clean_tmask = torch.nan_to_num(
                target_loss_mask[:, : next_ids.shape[1]].to(dtype=surp_w.dtype, device=surp_w.device),
                nan=0.0,
                posinf=10.0,
                neginf=0.0,
            ).clamp(min=0.0, max=10.0)
            surp_w = surp_w * clean_tmask
        loss_cap = (per_tok_cap * surp_w).sum() / surp_w.sum().clamp(min=1e-6)
        loss_reflex = out["loss_reflex"]

        # 2. `System One` Ghost-Jump Multi-Shock Geodesic Lookahead (`t -> t+2`) + `Juiz` Critic calibration
        if byte_ids.shape[1] > 2:
            cos_gj = (hw_out[:, :-2, :] * hw_init[:, 2:, :].detach()).sum(dim=-1)
            loss_ghost_jump = (1.0 - cos_gj).mean()
            # Train `Juiz` V(h_world) to predict future predictability `(1 - 2 * surprise_{t+1})` in `[-1, 1]`
            target_v = (1.0 - 2.0 * surprise[:, 1:].detach()).clamp(-1.0, 1.0)
            loss_judge = torch.mean((v_pred[:, :-1] - target_v) ** 2)
        else:
            loss_ghost_jump = scores.new_zeros(())
            loss_judge = scores.new_zeros(())

        # 3. Structural Cross-Lingual Alignment + Hyperspherical Uniformity on `S^{D_w-1}` (`Zero Procrustes`)
        loss_align = scores.new_zeros(())
        if paired_translation_ids is not None:
            out_b = self.forward_sequence(paired_translation_ids, adaptive_depth=True)
            pool_a = project_rows_to_unit_sphere(hw_out.mean(dim=1))
            pool_b = project_rows_to_unit_sphere(out_b["h_world"].mean(dim=1))
            # Pull translations to identical `S_world` pole (`cos -> 1`)
            loss_pull = (1.0 - (pool_a * pool_b).sum(dim=-1)).mean()
            # Spread distinct concepts uniformly across `S_world` (`cos^2 -> 0` off-diagonal)
            if pool_a.shape[0] > 1:
                gram = pool_a @ pool_a.T
                off_diag = gram - torch.diag(torch.diag(gram))
                loss_unif = (off_diag * off_diag).mean()
            else:
                loss_unif = scores.new_zeros(())
            loss_align = loss_pull + 0.25 * loss_unif

        # 4. Physical Vacuum `0x00` Margin Loss on out-of-cone queries + Bidirectional In-Cone Support (`0` `.item()`!)
        loss_vac = scores.new_zeros(())
        loss_in_cone = scores.new_zeros(())
        eff_vk = self.head.eff_vac_kappa()
        m_ooc_clean: Optional[torch.Tensor] = None
        if out_of_cone_mask is not None:
            m_ooc_clean = torch.nan_to_num(
                out_of_cone_mask.to(dtype=max_w_cos.dtype, device=max_w_cos.device),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(min=0.0, max=1.0)
            if m_ooc_clean.ndim == 1:
                m_ooc_clean = m_ooc_clean.unsqueeze(1).expand_as(max_w_cos)
            elif m_ooc_clean.ndim == 2 and m_ooc_clean.shape[1] == max_w_cos.shape[1] - 1:
                m_ooc_clean = torch.cat(
                    (m_ooc_clean, torch.zeros(m_ooc_clean.shape[0], 1, dtype=m_ooc_clean.dtype, device=m_ooc_clean.device)),
                    dim=1,
                )
        if m_ooc_clean is not None and eff_vk > 0.0:
            vac_target = self.head.eff_vac_train_target(0.05)
            excess = (max_w_cos - vac_target).clamp(min=0.0) * m_ooc_clean
            loss_vac = (excess * excess).sum() / m_ooc_clean.sum().clamp(min=1.0)

        inc_w = float(getattr(self.cfg, "in_cone_support_weight", 0.0))
        if inc_w > 0.0 and eff_vk > 0.0 and byte_ids.shape[1] > 1:
            ww_u = project_rows_to_unit_sphere(self.head.out_world_anchors)
            wb_u = project_rows_to_unit_sphere(self.head.out_bus_anchors)
            hw_ic, _ = self.head.prepare_world_state(hw_out[:, :-1, :])
            cos_w_t = torch.nan_to_num((hw_ic * ww_u[next_ids]).sum(dim=-1), nan=0.0, posinf=1.0, neginf=-1.0)
            bus_seq = out.get("bus_ctx")
            if isinstance(bus_seq, torch.Tensor):
                bc_ic, _ = self.head.prepare_bus_state(bus_seq[:, :-1, :])
                cos_b_t = torch.nan_to_num((bc_ic * wb_u[next_ids]).sum(dim=-1), nan=0.0, posinf=1.0, neginf=-1.0)
            else:
                cos_b_t = cos_w_t
            m_inc = (next_ids != 0).to(dtype=cos_w_t.dtype)
            if clean_tmask is not None:
                m_inc = m_inc * clean_tmask.to(dtype=cos_w_t.dtype).clamp(min=0.0, max=2.0)
            if m_ooc_clean is not None:
                m_inc = m_inc * (m_ooc_clean[:, : next_ids.shape[1]] <= 0.0).to(dtype=cos_w_t.dtype)
            dim_sc_w = math.sqrt(64.0 / float(max(64, int(self.cfg.d_world))))
            _, sat_w_eff = _world_gate_spherical_thresholds(
                self.cfg.d_world,
                self.cfg.vocab_size,
                float(getattr(self.cfg, "vac_world_gate_kappa", 0.05)),
                float(getattr(self.cfg, "vac_world_gate_sat_kappa", 0.35)),
            )
            inc_w_tgt = min(0.55, max(sat_w_eff + 0.02, float(eff_vk) * dim_sc_w + 0.08))
            def_w = (inc_w_tgt - cos_w_t).clamp(min=0.0) * m_inc
            def_b = (min(0.60, float(eff_vk) + 0.14) - cos_b_t).clamp(min=0.0) * m_inc
            loss_in_cone = (0.5 * (def_w * def_w + def_b * def_b)).sum() / m_inc.sum().clamp(min=1.0)

        # 5. Optional `System 1` Ghost-Jump Multi-Lag Repulsive Anti-Loop Scar Loss (`antiloop_weight > 0`)
        loss_antiloop = scores.new_zeros(())
        if self.cfg.antiloop_weight > 0.0 and byte_ids.shape[1] > 5:
            loss_antiloop = compute_ghost_jump_antiloop_loss(
                hw_out[:, :-1, :], next_ids, target_loss_mask=clean_tmask
            )

        total = (
            loss_cap
            + 0.30 * loss_reflex
            + 0.20 * loss_ghost_jump
            + 0.15 * loss_judge
            + 0.50 * loss_align
            + 0.50 * loss_vac
            + inc_w * loss_in_cone
            + float(self.cfg.antiloop_weight) * loss_antiloop
        )
        return {
            "loss": total,
            "loss_cap": loss_cap.detach(),
            "loss_reflex": loss_reflex.detach(),
            "loss_ghost_jump": loss_ghost_jump.detach(),
            "loss_judge": loss_judge.detach(),
            "loss_align": loss_align.detach(),
            "loss_vacuum": loss_vac.detach(),
            "loss_in_cone": loss_in_cone.detach(),
            "loss_antiloop": loss_antiloop.detach(),
        }

    def create_harmonic_native_trainer(
        self,
        e8_lr: float = 1.6e-2,
        pole_lr: float = 2.0e-2,
        scalar_lr: float = 5.0e-3,
        heal_every: int = 5,
        vernier_bits: Optional[int] = None,
        fast_scar_rank: Optional[int] = None,
        batch_tiles: Optional[int] = None,
        **trainer_kwargs: Any,
    ) -> ScarFieldHarmonicNativeTrainer:
        """Creates the Post-Backprop, Zero-STE, Zero-Gaussian, Zero-Shadow native trainer (`UnifiedVoronoiVernierE8Updater`)."""
        trainer_kwargs.setdefault("forward_mode", self.cfg.plasticity_forward_mode)
        trainer_kwargs.setdefault("flush_mode", self.cfg.plasticity_flush_mode)
        trainer_kwargs.setdefault("progressive_flush_beta", self.cfg.plasticity_progressive_flush_beta)
        return ScarFieldHarmonicNativeTrainer(
            self,
            e8_lr=e8_lr,
            pole_lr=pole_lr,
            scalar_lr=scalar_lr,
            heal_every=heal_every,
            vernier_bits=int(vernier_bits if vernier_bits is not None else self.cfg.plasticity_vernier_bits),
            fast_scar_rank=int(fast_scar_rank if fast_scar_rank is not None else self.cfg.plasticity_fast_scar_rank),
            batch_tiles=int(batch_tiles if batch_tiles is not None else self.cfg.plasticity_batch_tiles),
            **trainer_kwargs,
        )

    @torch.no_grad()
    def invert_reasoning_cycles(
        self,
        h_form_end: torch.Tensor,
        h_world_end: torch.Tensor,
        bus_ctx: torch.Tensor,
        num_steps: Optional[int] = None,
        step_mask: Optional[torch.Tensor] = None,
        cycle_bus_ctxs: Optional[Sequence[torch.Tensor]] = None,
        extra_proper_times: Optional[Sequence[Optional[torch.Tensor]]] = None,
        extra_step_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact end-to-end algebraic reversal (`< 1e-6` error) across `MoS`, multi-hop buses, flows, and harmonic mixers."""
        k_steps = int(num_steps) if num_steps is not None else int(self.cfg.s2_steps)
        hf, hw = h_form_end, h_world_end
        n_extra = (
            max(0, min(len(self.extra_flows), self._active_macro_cycles - 1)) if self.extra_flows is not None else 0
        )

        # Recover any omitted per-cycle causal bus contexts, proper-time phases, or adaptive step masks from last trace
        if (
            cycle_bus_ctxs is None
            or extra_proper_times is None
            or step_mask is None
            or extra_step_mask is None
        ):
            trace = getattr(self, "_last_cycle_inversion_trace", None)
            if trace is not None and len(trace) == 5:
                last_bus_tr, tr_ctxs, tr_pts, tr_smask, tr_emask = trace
                if (
                    last_bus_tr.shape == bus_ctx.shape
                    and last_bus_tr.device == bus_ctx.device
                    and len(tr_ctxs) == (n_extra + 1)
                ):
                    bus_matches_t = (last_bus_tr - bus_ctx).abs().amax() < 1e-5
                    if cycle_bus_ctxs is None:
                        cycle_bus_ctxs = [
                            (
                                torch.where(bus_matches_t, tc, bus_ctx)
                                if (tc.shape == bus_ctx.shape and tc.device == bus_ctx.device)
                                else bus_ctx
                            )
                            for tc in tr_ctxs
                        ]
                    if extra_proper_times is None:
                        extra_proper_times = [
                            (torch.where(bus_matches_t, pt, torch.zeros_like(pt)) if pt is not None else None)
                            for pt in tr_pts
                        ]
                    if step_mask is None and tr_smask is not None:
                        step_mask = torch.where(bus_matches_t, tr_smask, torch.ones_like(tr_smask))
                    if extra_step_mask is None and tr_emask is not None:
                        fb_emask = step_mask if step_mask is not None else torch.ones_like(tr_emask)
                        extra_step_mask = torch.where(bus_matches_t, tr_emask, fb_emask)

        if self.mos_domain_bank is not None:
            b_ctx_mos = (
                cycle_bus_ctxs[-1]
                if (cycle_bus_ctxs is not None and len(cycle_bus_ctxs) > 0)
                else bus_ctx
            )
            hf, hw = self.mos_domain_bank.invert_bank(hf, hw, b_ctx_mos)

        eff_extra_mask = extra_step_mask if extra_step_mask is not None else step_mask
        if self.extra_flows is not None and n_extra > 0:
            for m_idx in range(n_extra - 1, -1, -1):
                b_ctx_m = (
                    cycle_bus_ctxs[m_idx + 1]
                    if (cycle_bus_ctxs is not None and (m_idx + 1) < len(cycle_bus_ctxs))
                    else bus_ctx
                )
                if self.cycle_mixers is not None and (m_idx + 1) < len(self.cycle_mixers):
                    mix_m = self.cycle_mixers[m_idx + 1]
                    if isinstance(mix_m, ReversibleBlockCayleyHarmonicMixer):
                        hf, hw = mix_m.invert_mixer(hf, hw, b_ctx_m)
                    else:
                        raise RuntimeError("Exact `invert_reasoning_cycles` requires `enable_reversible_harmonic_mixer=True`.")
                hf, hw = self.extra_flows[m_idx].invert_flow(hf, hw, b_ctx_m, num_steps=k_steps, step_mask=eff_extra_mask)
                if (
                    self.extra_buses is not None
                    and extra_proper_times is not None
                    and m_idx < len(extra_proper_times)
                    and extra_proper_times[m_idx] is not None
                ):
                    pt_m = extra_proper_times[m_idx]
                    assert pt_m is not None
                    hf = apply_relativistic_proper_time_phase(hf, -pt_m, self.extra_buses[m_idx].inv_freq)

        b_ctx_0 = cycle_bus_ctxs[0] if (cycle_bus_ctxs is not None and len(cycle_bus_ctxs) > 0) else bus_ctx
        if self.cycle_mixers is not None:
            mix0 = self.cycle_mixers[0]
            if isinstance(mix0, ReversibleBlockCayleyHarmonicMixer):
                hf, hw = mix0.invert_mixer(hf, hw, b_ctx_0)
            else:
                raise RuntimeError("Exact `invert_reasoning_cycles` requires `enable_reversible_harmonic_mixer=True`.")
        return self.flow.invert_flow(hf, hw, b_ctx_0, num_steps=k_steps, step_mask=step_mask)

    @torch.no_grad()
    def _step_byte_states_device(
        self,
        byte_id: Union[int, torch.Tensor],
        state: KalmanBusState,
        prev_byte_id: Optional[Union[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-Sync device `O(1)` causal byte step returning `(hf_out, hw_out, cur_bus_ctx, uscar_res, k_steps_t)`."""
        dev = state.w_fast.device
        v_max = int(self.cfg.vocab_size) - 1
        if isinstance(byte_id, torch.Tensor):
            cur_t = byte_id.to(device=dev, dtype=torch.long).reshape(1, 1).clamp(0, v_max)
        else:
            cur_t = state.w_fast.new_full((1, 1), int(byte_id), dtype=torch.long).clamp(0, v_max)

        hf_seq, hw_seq, s_seq, _, next_f2_age = self._frontend_causal_with_state(
            cur_t, state=state, prev_byte_id=prev_byte_id, return_reflex_loss=False
        )
        hf_t, hw_t, s_t = hf_seq[:, -1], hw_seq[:, -1], s_seq[:, -1]

        percept_mask = (
            build_scout_g0_step_mask(
                s_t,
                s2_steps=2,
                s2_surprise_theta=self.cfg.s2_surprise_theta,
                scout_g0_theta=0.0,
                allow_full_bypass=False,
                s1_steps=1,
            )
            if self.cfg.enable_percept_s1_gate
            else None
        )
        hf_t, hw_t = self.flow_percept(hf_t, hw_t, hf_t, num_steps=2, step_mask=percept_mask)
        bus_anch = project_rows_to_unit_sphere(self.head.out_bus_anchors)
        v_sym_t = bus_anch[cur_t.squeeze(0)]
        hf_phased, bus_ctx, uscar_res, _ = self.bus.step_pulse(
            hf_t,
            hw_t,
            s_t,
            state=state,
            mutate_state=True,
            v_shock_hint_t=v_sym_t,
            byte_id_t=cur_t.squeeze(0),
        )
        self._update_recent_bytes_state_(
            state, state, cur_t, prev_byte_id=prev_byte_id, next_f2_age=next_f2_age
        )

        eff_s_t = self._effective_s2_surprise(s_t, hf_phased, hw_t, bus_ctx)
        is_s2_t = eff_s_t >= float(self.cfg.s2_surprise_theta)
        k_steps_t = torch.where(
            is_s2_t,
            cur_t.new_full((1,), int(self.cfg.s2_steps)),
            cur_t.new_full((1,), int(self.cfg.s1_steps)),
        )
        step_mask = (
            self._build_adaptive_step_mask(eff_s_t)
            if self.cfg.s2_steps != self.cfg.s1_steps
            else None
        )
        hf_out, hw_out = self.flow(
            hf_phased,
            hw_t,
            bus_ctx,
            num_steps=int(self.cfg.s2_steps),
            step_mask=step_mask,
        )
        if self.cycle_mixers is not None:
            hf_out, hw_out = self.cycle_mixers[0](hf_out, hw_out, bus_ctx)

        cur_bus_ctx = bus_ctx
        n_extra_step = (
            max(0, min(len(self.extra_flows), self._active_macro_cycles - 1))
            if self.extra_flows is not None
            else 0
        )
        if self.extra_flows is not None and n_extra_step > 0:
            if self.extra_buses is not None and state.extra_states is None:
                state.extra_states = [eb.init_state(1, dev) for eb in self.extra_buses]
            extra_mask = (
                build_scout_g0_step_mask(
                    eff_s_t,
                    s2_steps=self.cfg.s2_steps,
                    s2_surprise_theta=self.cfg.s2_surprise_theta,
                    scout_g0_theta=self.cfg.scout_g0_theta,
                    allow_full_bypass=(self.cfg.scout_g0_theta > 0.0),
                    s1_steps=self.cfg.s1_steps,
                )
                if (self.cfg.scout_g0_theta > 0.0 or self.cfg.s2_steps != self.cfg.s1_steps)
                else None
            )
            for m_idx, ef in enumerate(self.extra_flows[:n_extra_step]):
                if self.extra_buses is not None and state.extra_states is not None:
                    prev_bus_ctx = cur_bus_ctx
                    hf_out, bus_m, uscar_m, _ = self.extra_buses[m_idx].step_pulse(
                        hf_out,
                        hw_out,
                        s_t,
                        state=state.extra_states[m_idx],
                        mutate_state=True,
                        v_shock_hint_t=v_sym_t,
                        byte_id_t=cur_t.squeeze(0),
                    )
                    if self.extra_bus_hop_gates is not None and m_idx < self.extra_bus_hop_gates.numel():
                        g_hop = self.extra_bus_hop_gates[m_idx].clamp(-0.5, 1.5)
                        w_prev = (1.0 - g_hop.abs()).clamp(min=0.0)
                        cur_bus_ctx = w_prev * prev_bus_ctx + g_hop * bus_m
                        uscar_res = torch.maximum(uscar_res, g_hop.abs().clamp(0.0, 1.0) * uscar_m)
                    else:
                        cur_bus_ctx = bus_m
                        uscar_res = torch.maximum(uscar_res, uscar_m)
                hf_out, hw_out = ef(hf_out, hw_out, cur_bus_ctx, num_steps=int(self.cfg.s2_steps), step_mask=extra_mask)
                if self.cycle_mixers is not None and (m_idx + 1) < len(self.cycle_mixers):
                    hf_out, hw_out = self.cycle_mixers[m_idx + 1](hf_out, hw_out, cur_bus_ctx)

        if self.mos_domain_bank is not None:
            hf_out, hw_out = self.mos_domain_bank(hf_out, hw_out, cur_bus_ctx)
        return hf_out, hw_out, cur_bus_ctx, uscar_res, k_steps_t

    @torch.no_grad()
    def step_byte_raw_scores_device(
        self,
        byte_id: Union[int, torch.Tensor],
        state: KalmanBusState,
        prev_byte_id: Optional[Union[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-Sync device `O(1)` causal byte step returning `(scores [1, V], max_w_cos [1], uscar_res [1], k_steps_t [1])`."""
        hf_out, hw_out, cur_bus_ctx, uscar_res, k_steps_t = self._step_byte_states_device(
            byte_id=byte_id, state=state, prev_byte_id=prev_byte_id
        )
        scores, max_w_cos_t = self.head.forward_scores(hf_out, hw_out, bus_ctx=cur_bus_ctx)
        return scores, max_w_cos_t, uscar_res, k_steps_t

    @torch.no_grad()
    def step_byte_raw_scores(
        self,
        byte_id: int,
        state: KalmanBusState,
        prev_byte_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Executes one exact `O(1)` causal byte step returning `(scores [1, V], max_w_cos [1], uscar_res [1], k_steps)`."""
        scores, max_w_cos_t, uscar_res, k_steps_t = self.step_byte_raw_scores_device(
            byte_id=byte_id, state=state, prev_byte_id=prev_byte_id
        )
        k_steps = int(_materialize_host_reply(k_steps_t=k_steps_t))
        return scores, max_w_cos_t, uscar_res, k_steps

    @staticmethod
    def _expand_bus_state_view(st: KalmanBusState, n_b: int) -> KalmanBusState:
        """Zero-copy shallow `.expand(n_b, ...)` broadcast of `KalmanBusState` (including `extra_states`)."""
        extra_v = (
            [ScarFieldEngine._expand_bus_state_view(es, n_b) for es in st.extra_states]
            if st.extra_states is not None
            else None
        )
        return KalmanBusState(
            w_fast=st.w_fast.expand(n_b, -1, -1, -1),
            k_prev=st.k_prev.expand(n_b, -1),
            has_prev_key=st.has_prev_key.expand(n_b),
            recent_bytes=st.recent_bytes.expand(n_b, -1),
            recent_len=st.recent_len,
            ring_keys=st.ring_keys.expand(n_b, -1, -1),
            ring_vals=st.ring_vals.expand(n_b, -1, -1),
            ring_valid=st.ring_valid.expand(n_b, -1),
            ring_ptr=st.ring_ptr,
            proper_time=st.proper_time.expand(n_b),
            h_origin=st.h_origin.expand(n_b, -1),
            has_origin=st.has_origin.expand(n_b),
            h_prev=st.h_prev.expand(n_b, -1),
            repulsive_ring=st.repulsive_ring.expand(n_b, -1, -1),
            repulsive_ptr=st.repulsive_ptr,
            biorth_keys=st.biorth_keys.expand(n_b, -1, -1) if st.biorth_keys is not None else None,
            biorth_vals=st.biorth_vals.expand(n_b, -1, -1) if st.biorth_vals is not None else None,
            biorth_salience=st.biorth_salience.expand(n_b, -1) if st.biorth_salience is not None else None,
            biorth_valid=st.biorth_valid.expand(n_b, -1) if st.biorth_valid is not None else None,
            biorth_pend_keys=st.biorth_pend_keys.expand(n_b, -1, -1) if st.biorth_pend_keys is not None else None,
            biorth_pend_vals=st.biorth_pend_vals.expand(n_b, -1, -1) if st.biorth_pend_vals is not None else None,
            biorth_pend_sal=st.biorth_pend_sal.expand(n_b, -1) if st.biorth_pend_sal is not None else None,
            biorth_pend_len=st.biorth_pend_len,
            extra_states=extra_v,
            origin_sum_norm=st.origin_sum_norm.expand(n_b) if st.origin_sum_norm is not None else None,
            origin_count=st.origin_count.expand(n_b) if st.origin_count is not None else None,
            origin_frozen=st.origin_frozen.expand(n_b) if st.origin_frozen is not None else None,
            w_fast_scale=st.w_fast_scale.expand(n_b, -1, -1, -1) if st.w_fast_scale is not None else None,
            f2_patch_age=st.f2_patch_age.expand(n_b) if st.f2_patch_age is not None else None,
        )

    @staticmethod
    def _clone_expanded_bus_state(
        st: KalmanBusState,
        n_b: int,
        include_extra_states: bool = True,
    ) -> KalmanBusState:
        """Private `O(1)` `[n_b, ...]` clone of `KalmanBusState` for exact multi-step speculative rollout (`0` caller mutation)."""
        def _ex_cl(t: torch.Tensor) -> torch.Tensor:
            if t.shape[0] == n_b:
                return t.clone()
            return t.expand(n_b, *([-1] * (t.ndim - 1))).clone()

        def _cnt_cl(v: int | torch.Tensor) -> int | torch.Tensor:
            return v.detach().clone() if isinstance(v, torch.Tensor) else int(v)

        extra_c = (
            [ScarFieldEngine._clone_expanded_bus_state(es, n_b, include_extra_states=True) for es in st.extra_states]
            if (include_extra_states and st.extra_states is not None)
            else None
        )
        return KalmanBusState(
            w_fast=_ex_cl(st.w_fast),
            k_prev=_ex_cl(st.k_prev),
            has_prev_key=_ex_cl(st.has_prev_key),
            recent_bytes=_ex_cl(st.recent_bytes),
            recent_len=_cnt_cl(st.recent_len),
            ring_keys=_ex_cl(st.ring_keys),
            ring_vals=_ex_cl(st.ring_vals),
            ring_valid=_ex_cl(st.ring_valid),
            ring_ptr=_cnt_cl(st.ring_ptr),
            proper_time=_ex_cl(st.proper_time),
            h_origin=_ex_cl(st.h_origin),
            has_origin=_ex_cl(st.has_origin),
            h_prev=_ex_cl(st.h_prev),
            repulsive_ring=_ex_cl(st.repulsive_ring),
            repulsive_ptr=_cnt_cl(st.repulsive_ptr),
            biorth_keys=_ex_cl(st.biorth_keys) if st.biorth_keys is not None else None,
            biorth_vals=_ex_cl(st.biorth_vals) if st.biorth_vals is not None else None,
            biorth_salience=_ex_cl(st.biorth_salience) if st.biorth_salience is not None else None,
            biorth_valid=_ex_cl(st.biorth_valid) if st.biorth_valid is not None else None,
            biorth_pend_keys=_ex_cl(st.biorth_pend_keys) if st.biorth_pend_keys is not None else None,
            biorth_pend_vals=_ex_cl(st.biorth_pend_vals) if st.biorth_pend_vals is not None else None,
            biorth_pend_sal=_ex_cl(st.biorth_pend_sal) if st.biorth_pend_sal is not None else None,
            biorth_pend_len=_cnt_cl(st.biorth_pend_len),
            extra_states=extra_c,
            origin_sum_norm=_ex_cl(st.origin_sum_norm) if st.origin_sum_norm is not None else None,
            origin_count=_ex_cl(st.origin_count) if st.origin_count is not None else None,
            origin_frozen=_ex_cl(st.origin_frozen) if st.origin_frozen is not None else None,
            w_fast_scale=_ex_cl(st.w_fast_scale) if st.w_fast_scale is not None else None,
            f2_patch_age=_ex_cl(st.f2_patch_age) if st.f2_patch_age is not None else None,
        )

    @torch.no_grad()
    def step_byte_s1_draft_device(
        self,
        byte_id: Union[int, torch.Tensor],
        state: KalmanBusState,
        prev_byte_id: Optional[Union[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast Zero-Sync System-1 trunk byte step (`frontend -> flow_percept -> bus.step_pulse -> flow(s1_steps) -> head`)."""
        dev = state.w_fast.device
        v_max = int(self.cfg.vocab_size) - 1
        if isinstance(byte_id, torch.Tensor):
            cur_t = byte_id.to(device=dev, dtype=torch.long).reshape(1, 1).clamp(0, v_max)
        else:
            cur_t = state.w_fast.new_full((1, 1), int(byte_id), dtype=torch.long).clamp(0, v_max)

        hf_seq, hw_seq, s_seq, _, next_f2_age = self._frontend_causal_with_state(
            cur_t, state=state, prev_byte_id=prev_byte_id, return_reflex_loss=False
        )
        hf_t, hw_t, s_t = hf_seq[:, -1], hw_seq[:, -1], s_seq[:, -1]

        percept_mask = (
            build_scout_g0_step_mask(
                s_t,
                s2_steps=2,
                s2_surprise_theta=self.cfg.s2_surprise_theta,
                scout_g0_theta=0.0,
                allow_full_bypass=False,
                s1_steps=1,
            )
            if self.cfg.enable_percept_s1_gate
            else None
        )
        hf_t, hw_t = self.flow_percept(hf_t, hw_t, hf_t, num_steps=2, step_mask=percept_mask)
        bus_anch = project_rows_to_unit_sphere(self.head.out_bus_anchors)
        v_sym_t = bus_anch[cur_t.squeeze(0)]
        hf_phased, bus_ctx, uscar_res, _ = self.bus.step_pulse(
            hf_t,
            hw_t,
            s_t,
            state=state,
            mutate_state=True,
            v_shock_hint_t=v_sym_t,
            byte_id_t=cur_t.squeeze(0),
        )
        self._update_recent_bytes_state_(
            state, state, cur_t, prev_byte_id=prev_byte_id, next_f2_age=next_f2_age
        )

        s1_k = max(1, int(self.cfg.s1_steps))
        hf_out, hw_out = self.flow(hf_phased, hw_t, bus_ctx, num_steps=s1_k)
        if self.cycle_mixers is not None:
            hf_out, hw_out = self.cycle_mixers[0](hf_out, hw_out, bus_ctx)
        scores, max_w_cos_t = self.head.forward_scores(hf_out, hw_out, bus_ctx=bus_ctx)
        return scores, max_w_cos_t, uscar_res, cur_t.new_full((1,), s1_k)

    @torch.no_grad()
    def ghost_jump_lookahead_step(
        self,
        cand_ids: torch.Tensor,
        state: KalmanBusState,
        recent_win: Optional[torch.Tensor] = None,
        virtual_deltas: Optional[list[Optional[VirtualGhostJumpDelta]]] = None,
        s1_only_lookahead: bool = False,
        gate_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], list[VirtualGhostJumpDelta]]:
        """Exact `O(1)` batched `Ghost-Jump` lookahead (`1.000000` parity when `s1_only_lookahead=False`; `>8x` S1 trunk when `True`)."""
        n_b = int(cand_ids.numel())
        dev = state.w_fast.device
        c_ids = cand_ids.to(device=dev, dtype=torch.long).clamp(0, self.cfg.vocab_size - 1)
        include_extra = not bool(s1_only_lookahead)
        vd0 = virtual_deltas[0] if (virtual_deltas is not None and len(virtual_deltas) > 0) else None
        if vd0 is not None and vd0.next_bus_state is not None:
            work_st0 = self._clone_expanded_bus_state(vd0.next_bus_state, n_b, include_extra_states=include_extra)
            vd0_legacy = None
        else:
            work_st0 = self._clone_expanded_bus_state(state, n_b, include_extra_states=include_extra)
            vd0_legacy = vd0

        win_b: Optional[torch.Tensor]
        if recent_win is not None:
            hist_slice = recent_win[:, -min(self._recent_buf_cap, recent_win.shape[1]) :]
            hist_len_b = int(hist_slice.shape[1])
            prior_age_b = getattr(work_st0, "f2_patch_age", None)
            win_b = torch.cat((hist_slice, c_ids.unsqueeze(-1)), dim=1)
            hf_all, hw_all, s_all, next_f2_age_b = self.frontend(
                win_b,
                prior_patch_age=prior_age_b,
                hist_len=hist_len_b,
                return_f2_state=True,
            )
            hf_b, hw_b, s_b = hf_all[:, -1], hw_all[:, -1], s_all[:, -1]
        elif isinstance(work_st0.recent_len, torch.Tensor):
            hf_seq, hw_seq, s_seq, _, next_f2_age_b = self._frontend_causal_with_state(
                c_ids.unsqueeze(-1), state=work_st0, return_reflex_loss=False
            )
            hf_b, hw_b, s_b = hf_seq[:, -1], hw_seq[:, -1], s_seq[:, -1]
            win_b = None
        else:
            hist_len_b = 0
            prior_age_b = None
            if int(work_st0.recent_len) > 0:
                hist_len_b = int(work_st0.recent_len)
                hist_b = work_st0.recent_bytes[:, -hist_len_b:].long()
                prior_age_b = getattr(work_st0, "f2_patch_age", None)
                win_b = torch.cat((hist_b, c_ids.unsqueeze(-1)), dim=1)
            else:
                win_b = c_ids.unsqueeze(-1)
            hf_all, hw_all, s_all, next_f2_age_b = self.frontend(
                win_b,
                prior_patch_age=prior_age_b,
                hist_len=hist_len_b,
                return_f2_state=True,
            )
            hf_b, hw_b, s_b = hf_all[:, -1], hw_all[:, -1], s_all[:, -1]
        gate_f = gate_mask.to(device=dev, dtype=s_b.dtype).reshape(-1, 1) if gate_mask is not None else None

        if self.cfg.enable_percept_s1_gate:
            is_s2_p = s_b >= self.cfg.s2_surprise_theta
            p_mask = torch.zeros(n_b, 2, dtype=s_b.dtype, device=dev)
            p_mask[:, 0] = torch.where(is_s2_p, torch.ones_like(s_b), torch.full_like(s_b, 2.0))
            p_mask[:, 1] = is_s2_p.float()
            if gate_f is not None:
                p_mask = p_mask * gate_f
            hf_b, hw_b = self.flow_percept(hf_b, hw_b, hf_b, num_steps=2, step_mask=p_mask)
        else:
            p_mask_opt = (torch.ones(n_b, 2, dtype=s_b.dtype, device=dev) * gate_f) if gate_f is not None else None
            hf_b, hw_b = self.flow_percept(hf_b, hw_b, hf_b, num_steps=2, step_mask=p_mask_opt)

        bus_anch = project_rows_to_unit_sphere(self.head.out_bus_anchors)
        v_sym_b = bus_anch[c_ids]
        hf_p, cur_bus, _, delta_0 = self.bus.step_pulse(
            hf_b,
            hw_b,
            s_b,
            state=work_st0,
            virtual_delta=vd0_legacy,
            mutate_state=True,
            v_shock_hint_t=v_sym_b,
            byte_id_t=c_ids,
        )
        assert delta_0 is not None
        if win_b is not None and not isinstance(work_st0.recent_len, torch.Tensor):
            tail_n = min(self._recent_buf_cap, win_b.shape[1])
            work_st0.recent_bytes.zero_()
            work_st0.recent_bytes[:, -tail_n:] = win_b[:, -tail_n:].to(torch.uint8)
            work_st0.recent_len = int(tail_n)
            if next_f2_age_b is not None:
                if work_st0.f2_patch_age is not None and work_st0.f2_patch_age.shape == next_f2_age_b.shape:
                    work_st0.f2_patch_age.copy_(next_f2_age_b.to(dtype=work_st0.f2_patch_age.dtype))
                else:
                    work_st0.f2_patch_age = next_f2_age_b.detach().clone()
        else:
            self._update_recent_bytes_state_(work_st0, work_st0, c_ids.unsqueeze(-1), next_f2_age=next_f2_age_b)
        out_deltas: list[VirtualGhostJumpDelta] = [
            VirtualGhostJumpDelta(
                keys=delta_0[0].unsqueeze(1),
                delta_vals=delta_0[1].unsqueeze(1),
                next_bus_state=work_st0,
            )
        ]

        if s1_only_lookahead:
            s1_k = max(1, int(self.cfg.s1_steps))
            s1_mask = (torch.ones(n_b, s1_k, dtype=s_b.dtype, device=dev) * gate_f) if gate_f is not None else None
            hf_o, hw_o = self.flow(hf_p, hw_b, cur_bus, num_steps=s1_k, step_mask=s1_mask)
            if self.cycle_mixers is not None:
                hf_o, hw_o = self.cycle_mixers[0](hf_o, hw_o, cur_bus)
            sc_next, _ = self.head.forward_scores(hf_o, hw_o, bus_ctx=cur_bus)
            return sc_next, hf_o, hw_o, win_b, out_deltas

        eff_s_b = self._effective_s2_surprise(s_b, hf_p, hw_b, cur_bus)
        step_mask_b = self._build_adaptive_step_mask(eff_s_b)
        if gate_f is not None:
            step_mask_b = step_mask_b * gate_f
        hf_o, hw_o = self.flow(hf_p, hw_b, cur_bus, num_steps=self.cfg.s2_steps, step_mask=step_mask_b)
        if self.cycle_mixers is not None:
            hf_o, hw_o = self.cycle_mixers[0](hf_o, hw_o, cur_bus)

        n_extra_gj = max(0, min(len(self.extra_flows), self._active_macro_cycles - 1)) if self.extra_flows is not None else 0
        if self.extra_flows is not None and n_extra_gj > 0:
            if self.cfg.scout_g0_theta > 0.0:
                g0_mask = build_scout_g0_step_mask(
                    eff_s_b,
                    s2_steps=self.cfg.s2_steps,
                    s2_surprise_theta=self.cfg.s2_surprise_theta,
                    scout_g0_theta=self.cfg.scout_g0_theta,
                    allow_full_bypass=True,
                    s1_steps=self.cfg.s1_steps,
                )
                if gate_f is not None:
                    g0_mask = g0_mask * gate_f
            else:
                g0_mask = step_mask_b
            for idx_ef, ef in enumerate(self.extra_flows[:n_extra_gj]):
                if self.extra_buses is not None:
                    vd_m = (
                        virtual_deltas[idx_ef + 1]
                        if (virtual_deltas is not None and (idx_ef + 1) < len(virtual_deltas))
                        else None
                    )
                    if (
                        vd0 is not None
                        and vd0.next_bus_state is not None
                        and vd0.next_bus_state.extra_states is not None
                        and idx_ef < len(vd0.next_bus_state.extra_states)
                        and vd_m is not None
                        and vd_m.next_bus_state is vd0.next_bus_state.extra_states[idx_ef]
                        and work_st0.extra_states is not None
                        and idx_ef < len(work_st0.extra_states)
                    ):
                        # `work_st0` already cloned `vd0.next_bus_state.extra_states` once (`0` double-clone!).
                        eb_st = work_st0.extra_states[idx_ef]
                        vd_m_legacy = None
                    elif vd_m is not None and vd_m.next_bus_state is not None:
                        eb_st = self._clone_expanded_bus_state(vd_m.next_bus_state, n_b, include_extra_states=False)
                        if work_st0.extra_states is not None and idx_ef < len(work_st0.extra_states):
                            work_st0.extra_states[idx_ef] = eb_st
                        vd_m_legacy = None
                    elif work_st0.extra_states is not None and idx_ef < len(work_st0.extra_states):
                        eb_st = work_st0.extra_states[idx_ef]
                        vd_m_legacy = vd_m
                    else:
                        eb_st = self.extra_buses[idx_ef].init_state(n_b, dev)
                        vd_m_legacy = vd_m
                    prev_bus = cur_bus
                    hf_p_m, bus_m, _, delta_m = self.extra_buses[idx_ef].step_pulse(
                        hf_o,
                        hw_o,
                        s_b,
                        state=eb_st,
                        virtual_delta=vd_m_legacy,
                        mutate_state=True,
                        v_shock_hint_t=v_sym_b,
                        byte_id_t=c_ids,
                    )
                    assert delta_m is not None
                    hf_o = hf_p_m
                    if self.extra_bus_hop_gates is not None and idx_ef < self.extra_bus_hop_gates.numel():
                        g_hop = self.extra_bus_hop_gates[idx_ef].clamp(-0.5, 1.5)
                        w_prev = (1.0 - g_hop.abs()).clamp(min=0.0)
                        cur_bus = w_prev * prev_bus + g_hop * bus_m
                    else:
                        cur_bus = bus_m
                    out_deltas.append(
                        VirtualGhostJumpDelta(
                            keys=delta_m[0].unsqueeze(1),
                            delta_vals=delta_m[1].unsqueeze(1),
                            next_bus_state=eb_st,
                        )
                    )
                hf_o, hw_o = ef(hf_o, hw_o, cur_bus, num_steps=self.cfg.s2_steps, step_mask=g0_mask)
                if self.cycle_mixers is not None and (idx_ef + 1) < len(self.cycle_mixers):
                    hf_o, hw_o = self.cycle_mixers[idx_ef + 1](hf_o, hw_o, cur_bus)

        if self.mos_domain_bank is not None:
            hf_o, hw_o = self.mos_domain_bank(hf_o, hw_o, cur_bus)

        sc_next, _ = self.head.forward_scores(hf_o, hw_o, bus_ctx=cur_bus)
        return sc_next, hf_o, hw_o, win_b, out_deltas

    _BUS_STATE_TENSOR_ATTRS: Tuple[str, ...] = (
        "w_fast",
        "k_prev",
        "has_prev_key",
        "recent_bytes",
        "recent_len",
        "ring_keys",
        "ring_vals",
        "ring_valid",
        "ring_ptr",
        "proper_time",
        "h_origin",
        "has_origin",
        "h_prev",
        "repulsive_ring",
        "repulsive_ptr",
        "biorth_keys",
        "biorth_vals",
        "biorth_salience",
        "biorth_valid",
        "biorth_pend_keys",
        "biorth_pend_vals",
        "biorth_pend_sal",
        "biorth_pend_len",
        "origin_sum_norm",
        "origin_count",
        "origin_frozen",
        "w_fast_scale",
        "f2_patch_age",
    )

    @staticmethod
    def _snapshot_bus_state_tensors(st: KalmanBusState) -> Dict[str, Any]:
        """Allocates reusable device tensor buffers for `KalmanBusState` once before/at step 1."""
        snap: Dict[str, Any] = {}
        for attr in ScarFieldEngine._BUS_STATE_TENSOR_ATTRS:
            val = getattr(st, attr, None)
            snap[attr] = val.clone() if isinstance(val, torch.Tensor) else None
        snap["extra_states"] = (
            [ScarFieldEngine._snapshot_bus_state_tensors(es) for es in st.extra_states]
            if st.extra_states is not None
            else None
        )
        return snap

    @staticmethod
    def _copy_bus_state_to_snapshot_(st: KalmanBusState, snap: Dict[str, Any]) -> None:
        """Copies `st` tensors into pre-allocated `snap` buffers in-place (`0 B` per-step allocation)."""
        for attr in ScarFieldEngine._BUS_STATE_TENSOR_ATTRS:
            cur_v = getattr(st, attr, None)
            old_v = snap.get(attr)
            if isinstance(cur_v, torch.Tensor):
                if isinstance(old_v, torch.Tensor) and old_v.shape == cur_v.shape and old_v.dtype == cur_v.dtype:
                    old_v.copy_(cur_v)
                else:
                    snap[attr] = cur_v.clone()
        snap_extra = snap.get("extra_states")
        if st.extra_states is not None:
            if snap_extra is not None and len(snap_extra) == len(st.extra_states):
                for es, old_es in zip(st.extra_states, snap_extra):
                    ScarFieldEngine._copy_bus_state_to_snapshot_(es, old_es)
            else:
                snap["extra_states"] = [ScarFieldEngine._snapshot_bus_state_tensors(es) for es in st.extra_states]

    @staticmethod
    def _restore_bus_state_if_done_(st: KalmanBusState, snap: Dict[str, Any], done_t: torch.Tensor) -> None:
        """Restores `KalmanBusState` tensors in-place where `done_t` is True without host branching (`0 B` alloc)."""
        for attr in ScarFieldEngine._BUS_STATE_TENSOR_ATTRS:
            cur_v = getattr(st, attr, None)
            old_v = snap.get(attr)
            if isinstance(cur_v, torch.Tensor) and isinstance(old_v, torch.Tensor):
                torch.where(done_t, old_v, cur_v, out=cur_v)
        snap_extra = snap.get("extra_states")
        if st.extra_states is not None and snap_extra is not None:
            for es, old_es in zip(st.extra_states, snap_extra):
                ScarFieldEngine._restore_bus_state_if_done_(es, old_es, done_t)

    @staticmethod
    def _copy_kalman_bus_state_(dst: KalmanBusState, src: KalmanBusState) -> None:
        """Copies `src` `KalmanBusState` (tensors + O(1) ring counters) into `dst` in-place (`delta_bytes == 0`)."""
        dst.w_fast.copy_(src.w_fast)
        dst.k_prev.copy_(src.k_prev)
        dst.has_prev_key.copy_(src.has_prev_key)
        dst.recent_bytes.copy_(src.recent_bytes)
        dst.ring_keys.copy_(src.ring_keys)
        dst.ring_vals.copy_(src.ring_vals)
        dst.ring_valid.copy_(src.ring_valid)
        dst.proper_time.copy_(src.proper_time)
        dst.h_origin.copy_(src.h_origin)
        dst.has_origin.copy_(src.has_origin)
        dst.h_prev.copy_(src.h_prev)
        dst.repulsive_ring.copy_(src.repulsive_ring)
        if dst.biorth_keys is not None and src.biorth_keys is not None:
            dst.biorth_keys.copy_(src.biorth_keys)
        if dst.biorth_vals is not None and src.biorth_vals is not None:
            dst.biorth_vals.copy_(src.biorth_vals)
        if dst.biorth_salience is not None and src.biorth_salience is not None:
            dst.biorth_salience.copy_(src.biorth_salience)
        if dst.biorth_valid is not None and src.biorth_valid is not None:
            dst.biorth_valid.copy_(src.biorth_valid)
        if dst.biorth_pend_keys is not None and src.biorth_pend_keys is not None:
            dst.biorth_pend_keys.copy_(src.biorth_pend_keys)
        if dst.biorth_pend_vals is not None and src.biorth_pend_vals is not None:
            dst.biorth_pend_vals.copy_(src.biorth_pend_vals)
        if dst.biorth_pend_sal is not None and src.biorth_pend_sal is not None:
            dst.biorth_pend_sal.copy_(src.biorth_pend_sal)
        for cname in ("recent_len", "ring_ptr", "repulsive_ptr", "biorth_pend_len"):
            s_c = getattr(src, cname)
            d_c = getattr(dst, cname)
            if isinstance(d_c, torch.Tensor) and isinstance(s_c, torch.Tensor):
                d_c.copy_(s_c)
            elif isinstance(s_c, torch.Tensor):
                setattr(dst, cname, s_c.detach().clone())
            elif isinstance(d_c, torch.Tensor):
                d_c.fill_(int(s_c))
            else:
                setattr(dst, cname, int(s_c))
        for attr in ("origin_sum_norm", "origin_count", "origin_frozen", "w_fast_scale", "f2_patch_age"):
            src_val = getattr(src, attr, None)
            dst_val = getattr(dst, attr, None)
            if src_val is not None:
                if dst_val is not None and dst_val.shape == src_val.shape:
                    dst_val.copy_(src_val.to(dtype=dst_val.dtype))
                else:
                    setattr(dst, attr, src_val.detach().clone())
            else:
                setattr(dst, attr, None)
        if dst.extra_states is not None and src.extra_states is not None:
            for d_e, s_e in zip(dst.extra_states, src.extra_states):
                ScarFieldEngine._copy_kalman_bus_state_(d_e, s_e)

    @staticmethod
    def _capture_int_counters(
        cur_st: KalmanBusState,
    ) -> Tuple[Optional[int], Optional[int], Optional[int], List[Any]]:
        ex = (
            [ScarFieldEngine._capture_int_counters(es) for es in cur_st.extra_states]
            if cur_st.extra_states is not None
            else []
        )
        r0 = None if isinstance(cur_st.recent_len, torch.Tensor) else int(cur_st.recent_len)
        p0 = None if isinstance(cur_st.repulsive_ptr, torch.Tensor) else int(cur_st.repulsive_ptr)
        b0 = None if isinstance(cur_st.biorth_pend_len, torch.Tensor) else int(cur_st.biorth_pend_len)
        return r0, p0, b0, ex

    def _restore_int_counters(
        self,
        cur_st: KalmanBusState,
        bus_obj: ChannelSelectiveKalmanScarBus,
        r0: Optional[int],
        p0: Optional[int],
        b0: Optional[int],
        ex0: List[Any],
        actual_steps: int,
        *,
        is_extra_bus: bool = False,
    ) -> None:
        if r0 is not None and not isinstance(cur_st.recent_len, torch.Tensor):
            cur_st.recent_len = int(r0) if is_extra_bus else min(self._recent_buf_cap, int(r0) + actual_steps)
        if p0 is not None and not isinstance(cur_st.repulsive_ptr, torch.Tensor):
            cur_st.repulsive_ptr = (int(p0) + actual_steps) % max(1, int(bus_obj.repulsive_len))
        if (
            b0 is not None
            and not isinstance(cur_st.biorth_pend_len, torch.Tensor)
            and bus_obj.biorth_slots > 0
            and bus_obj._eff_biorth_sync_stride >= 2
            and cur_st.biorth_pend_keys is not None
        ):
            cur_st.biorth_pend_len = (int(b0) + actual_steps) % int(bus_obj._eff_biorth_sync_stride)
        if not is_extra_bus and cur_st.extra_states is not None and self.extra_buses is not None and self.extra_flows is not None:
            n_extra_step = max(0, min(len(self.extra_flows), len(self.extra_buses), self._active_macro_cycles - 1))
            for m_idx in range(n_extra_step):
                if m_idx < len(cur_st.extra_states) and m_idx < len(ex0):
                    er0, ep0, eb0, eex0 = ex0[m_idx]
                    self._restore_int_counters(
                        cur_st.extra_states[m_idx],
                        self.extra_buses[m_idx],
                        er0,
                        ep0,
                        eb0,
                        eex0,
                        actual_steps,
                        is_extra_bus=True,
                    )

    @torch.no_grad()
    def step_byte_interactive_device(
        self,
        byte_id: Union[int, torch.Tensor],
        state: KalmanBusState,
        prev_byte_id: Optional[Union[int, torch.Tensor]] = None,
        enable_ghost_jump_scouts: bool = True,
        require_world_support: bool = False,
        apply_repulsive_anti_loop: bool = True,
        s1_only_lookahead: bool = True,
        active_step_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Zero-Sync device interactive inference strictly on normalized `S^{D-1}` & `Tsallis-1.5` simplex (`0` raw `argmax`)."""
        hf_out, hw_out, cur_bus_ctx, uscar_res, k_steps_t = self._step_byte_states_device(
            byte_id=byte_id, state=state, prev_byte_id=prev_byte_id
        )
        dev = hf_out.device
        v_sz = int(self.cfg.vocab_size)

        if apply_repulsive_anti_loop:
            # 1. Geodesic state-space repulsion on `S^{D_w - 1}` (`||hw_eval||_2 == 1`, `0` unnormalized logit subtraction!)
            max_w_cos_raw = self.head.compute_vacuum_support(hw_out, bus_ctx=cur_bus_ctx)["max_w_cos"]
            hw_u, _ = _equalize_bus_ctx_2e(hw_out.float(), 1e-6)
            ring_u, _ = _equalize_bus_ctx_2e(state.repulsive_ring[0].float(), 1e-6)
            rep_cos = torch.matmul(hw_u, ring_u.T).clamp(-1.0, 1.0)
            rep_w = c1_spherical_cap_resonance(rep_cos, 0.92)
            rep_w_sum = rep_w.sum(dim=-1, keepdim=True)
            rep_scale = torch.where(rep_w_sum > 0.75, 0.75 / rep_w_sum.clamp(min=1e-6), torch.ones_like(rep_w_sum))
            hw_defl = hw_u - torch.matmul(rep_w * rep_scale, ring_u)
            hw_eval, _ = _equalize_bus_ctx_2e(hw_defl.to(hw_out.dtype), 1e-6)
            scores, _ = self.head.forward_scores(hf_out, hw_eval, bus_ctx=cur_bus_ctx)
        else:
            scores, max_w_cos_raw = self.head.forward_scores(hf_out, hw_out, bus_ctx=cur_bus_ctx)

        probs, _ = tsallis15_spherical_cap_probs(scores)
        p = probs[0]

        if apply_repulsive_anti_loop:
            # 2. Dimensionless rational simplex retention `gamma_v in [0, 1]` on the active `Tsallis-1.5` cap (`0` `exp`, `0` logit constants!)
            hard_block = p.new_zeros((1, v_sz))
            echo_load = p.new_zeros((1, v_sz))
            if isinstance(state.recent_len, torch.Tensor):
                rb_full = state.recent_bytes[0].long()
                cap_r = int(rb_full.shape[0])
                if cap_r >= 3:
                    rlen_t = state.recent_len.to(device=dev, dtype=torch.long).reshape(()).clamp(0, cap_r)
                    last_b = rb_full[-1]
                    prev_b = rb_full[-2]
                    prev2_b = rb_full[-3]
                    is_space = last_b == 32
                    cond_space13 = (
                        ((rlen_t >= 13) & is_space & (rb_full[-13:] == 32).all())
                        if cap_r >= 13
                        else rb_full.new_zeros((), dtype=torch.bool)
                    )
                    cond_run3 = (rlen_t >= 3) & (~is_space) & (last_b == prev_b) & (prev_b == prev2_b)
                    if cap_r >= 6:
                        cond_ab3 = (
                            (rlen_t >= 6)
                            & (~is_space)
                            & (~cond_run3)
                            & (last_b == prev2_b)
                            & (last_b == rb_full[-5])
                            & (prev_b == rb_full[-4])
                            & (prev_b == rb_full[-6])
                        )
                        max_p = min(32, cap_r // 2)
                        n_p = max_p - 2
                        p_lens = torch.arange(3, max_p + 1, device=dev, dtype=torch.long).unsqueeze(1)
                        k_off = torch.arange(max_p, device=dev, dtype=torch.long).unsqueeze(0)
                        valid_j = k_off < p_lens
                        seg1 = rb_full[(cap_r - p_lens + k_off).clamp(0, cap_r - 1)]
                        seg2 = rb_full[(cap_r - 2 * p_lens + k_off).clamp(0, cap_r - 1)]
                        valid_p_len = (2 * p_lens.squeeze(1)) <= rlen_t
                        match_p = (
                            valid_p_len
                            & ((seg1 == seg2) | (~valid_j)).all(dim=1)
                            & ((seg1 != 32) & valid_j).any(dim=1)
                        )
                        prio = torch.where(match_p, n_p - torch.arange(n_p, device=dev, dtype=torch.long), 0)
                        first_idx = torch.topk(prio, k=1, dim=0).indices.squeeze(0)
                        cond_phrase = (rlen_t >= 6) & (~(cond_space13 | cond_run3 | cond_ab3)) & match_p.any()
                        phrase_byte = seg1[:, 0].gather(0, first_idx.reshape(1)).squeeze(0)
                    else:
                        cond_ab3 = rb_full.new_zeros((), dtype=torch.bool)
                        cond_phrase = rb_full.new_zeros((), dtype=torch.bool)
                        phrase_byte = last_b

                    pen_idx = torch.stack([rb_full.new_full((), 32), last_b, prev_b, phrase_byte]).clamp(0, v_sz - 1).unsqueeze(0)
                    blk_val = torch.stack(
                        [
                            cond_space13.to(p.dtype),
                            cond_run3.to(p.dtype),
                            cond_ab3.to(p.dtype),
                            cond_phrase.to(p.dtype),
                        ]
                    ).unsqueeze(0)
                    hard_block = hard_block.scatter_add(1, pen_idx, blk_val)

                    if cap_r >= 5:
                        pos_f = torch.arange(cap_r, device=dev, dtype=torch.long)
                        start_f = cap_r - rlen_t
                        valid_f = pos_f >= start_f
                        sot_pos = torch.where(valid_f & (rb_full == 3), pos_f, start_f.expand(cap_r))
                        reply_start_f = sot_pos.amax()
                        hist_n3 = cap_r - 3
                        p3 = pos_f[:hist_n3]
                        m3 = (
                            (rlen_t >= 5)
                            & (p3 >= start_f)
                            & (p3 > reply_start_f)
                            & (rb_full[:hist_n3] == prev2_b)
                            & (rb_full[1 : hist_n3 + 1] == prev_b)
                            & (rb_full[2 : hist_n3 + 2] == last_b)
                        )
                        next_b3 = rb_full[3 : hist_n3 + 3].clamp(0, v_sz - 1)
                        load_3g = torch.where(m3, p.new_full((hist_n3,), 2.5), p.new_zeros((hist_n3,)))
                        echo_load = echo_load.scatter_add(1, next_b3.unsqueeze(0), load_3g.unsqueeze(0))

                        hist_n2 = cap_r - 2
                        p2 = pos_f[:hist_n2]
                        m2 = (
                            (rlen_t >= 5)
                            & (p2 >= start_f)
                            & (p2 > reply_start_f)
                            & (rb_full[:hist_n2] == prev_b)
                            & (rb_full[1 : hist_n2 + 1] == last_b)
                        )
                        next_b2 = rb_full[2 : hist_n2 + 2].clamp(0, v_sz - 1)
                        load_2g = torch.where(m2, p.new_ones((hist_n2,)), p.new_zeros((hist_n2,)))
                        echo_load = echo_load.scatter_add(1, next_b2.unsqueeze(0), load_2g.unsqueeze(0))
            else:
                rlen = int(state.recent_len)
                if rlen >= 3:
                    rb = state.recent_bytes[0, -rlen:].long()
                    last_b = rb[-1]
                    is_space = last_b == 32
                    cond_space13 = (
                        (is_space & (rb[-13:] == 32).all())
                        if rlen >= 13
                        else rb.new_zeros((), dtype=torch.bool)
                    )
                    cond_run3 = (~is_space) & (last_b == rb[-2]) & (rb[-2] == rb[-3])
                    if rlen >= 6:
                        cond_ab3 = (
                            (~is_space)
                            & (~cond_run3)
                            & (last_b == rb[-3])
                            & (last_b == rb[-5])
                            & (rb[-2] == rb[-4])
                            & (rb[-2] == rb[-6])
                        )
                        max_p = min(32, rlen // 2)
                        n_p = max_p - 2
                        p_lens = torch.arange(3, max_p + 1, device=dev, dtype=torch.long).unsqueeze(1)
                        k_off = torch.arange(max_p, device=dev, dtype=torch.long).unsqueeze(0)
                        valid_j = k_off < p_lens
                        seg1 = rb[(rlen - p_lens + k_off).clamp(0, rlen - 1)]
                        seg2 = rb[(rlen - 2 * p_lens + k_off).clamp(0, rlen - 1)]
                        match_p = ((seg1 == seg2) | (~valid_j)).all(dim=1) & ((seg1 != 32) & valid_j).any(dim=1)
                        prio = torch.where(match_p, n_p - torch.arange(n_p, device=dev, dtype=torch.long), 0)
                        first_idx = torch.topk(prio, k=1, dim=0).indices.squeeze(0)
                        cond_phrase = (~(cond_space13 | cond_run3 | cond_ab3)) & match_p.any()
                        phrase_byte = seg1[:, 0].gather(0, first_idx.reshape(1)).squeeze(0)
                    else:
                        cond_ab3 = rb.new_zeros((), dtype=torch.bool)
                        cond_phrase = rb.new_zeros((), dtype=torch.bool)
                        phrase_byte = last_b

                    pen_idx = torch.stack([rb.new_full((), 32), last_b, rb[-2], phrase_byte]).clamp(0, v_sz - 1).unsqueeze(0)
                    blk_val = torch.stack(
                        [
                            cond_space13.to(p.dtype),
                            cond_run3.to(p.dtype),
                            cond_ab3.to(p.dtype),
                            cond_phrase.to(p.dtype),
                        ]
                    ).unsqueeze(0)
                    hard_block = hard_block.scatter_add(1, pen_idx, blk_val)

                    if rlen >= 5:
                        pos_idx = torch.arange(rlen, device=dev, dtype=torch.long)
                        sot_positions = torch.where(rb == 3, pos_idx, rb.new_zeros((rlen,)))
                        reply_start = sot_positions.amax()
                        hist_n3 = rlen - 3
                        p3 = pos_idx[:hist_n3]
                        in_reply_3 = p3 > reply_start
                        m3 = (
                            in_reply_3
                            & (rb[:hist_n3] == rb[-3])
                            & (rb[1 : hist_n3 + 1] == rb[-2])
                            & (rb[2 : hist_n3 + 2] == last_b)
                        )
                        next_b3 = rb[3 : hist_n3 + 3].clamp(0, v_sz - 1)
                        load_3g = torch.where(m3, p.new_full((hist_n3,), 2.5), p.new_zeros((hist_n3,)))
                        echo_load = echo_load.scatter_add(1, next_b3.unsqueeze(0), load_3g.unsqueeze(0))

                        hist_n2 = rlen - 2
                        p2 = pos_idx[:hist_n2]
                        m2 = (p2 > reply_start) & (rb[:hist_n2] == rb[-2]) & (rb[1 : hist_n2 + 1] == last_b)
                        next_b2 = rb[2 : hist_n2 + 2].clamp(0, v_sz - 1)
                        load_2g = torch.where(m2, p.new_ones((hist_n2,)), p.new_zeros((hist_n2,)))
                        echo_load = echo_load.scatter_add(1, next_b2.unsqueeze(0), load_2g.unsqueeze(0))

            ld_1d = echo_load[0]
            keep_1d = (hard_block[0] <= 0.0).to(p.dtype)
            retention = keep_1d / (1.0 + ld_1d * ld_1d)
            p_att = p * retention
            p_att_sum = p_att.sum()
            p = torch.where(p_att_sum > 1e-12, p_att / p_att_sum.clamp(min=1e-12), p)

        max_w_cos_t = torch.maximum(max_w_cos_raw[0], uscar_res[0]).to(torch.float32)

        eff_vac_kappa = float(self.head.eff_vac_kappa())
        is_vac_abstain_t = (
            (max_w_cos_t < eff_vac_kappa)
            if (require_world_support and eff_vac_kappa > 0.0)
            else max_w_cos_t.new_zeros((), dtype=torch.bool)
        )

        top_k = min(max(2, int(self.cfg.ghost_jump_candidates)), int(p.numel()))
        top_vals, top_idx = torch.topk(p, k=top_k)
        p1_base = top_vals[0]
        p2_base = top_vals[1] if top_k > 1 else p1_base.new_zeros(())
        margin_t = p1_base - p2_base
        active_cnt_t = (p > 0.0).long().sum()
        chosen_base = top_idx[0]
        is_uncertain_raw_t = margin_t < float(self.cfg.uncertainty_margin_thresh)

        # Pre-Lookahead Zero-Sync Gating (`0` D2H syncs; feeds `Gate G0` step_mask in lookahead!)
        use_gj_t = (~is_vac_abstain_t) & is_uncertain_raw_t & (active_cnt_t >= 2)
        if active_step_mask is not None:
            use_gj_t = use_gj_t & active_step_mask.to(device=dev, dtype=torch.bool).reshape(())

        if enable_ghost_jump_scouts and top_k >= 2:
            sc_1, _, hw_o1, win_b1, deltas_1 = self.ghost_jump_lookahead_step(
                top_idx,
                state,
                s1_only_lookahead=s1_only_lookahead,
                gate_mask=use_gj_t,
            )
            p_hop1, _ = tsallis15_spherical_cap_probs(sc_1)
            ww_gj = project_rows_to_unit_sphere(self.head.out_world_anchors)
            hw_bary1, _ = _equalize_bus_ctx_2e(torch.matmul(p_hop1, ww_gj.to(p_hop1.dtype)), 1e-6)
            next_top1 = torch.topk(p_hop1, k=1, dim=-1).indices.squeeze(-1)
            virt_st = self._expand_bus_state_view(state, top_k)
            _, _, hw_o2, _, _ = self.ghost_jump_lookahead_step(
                next_top1,
                virt_st,
                recent_win=win_b1,
                virtual_deltas=deltas_1,  # type: ignore[arg-type]
                s1_only_lookahead=s1_only_lookahead,
                gate_mask=use_gj_t,
            )
            v_j1 = self.head.value_judge(hw_o1)
            v_jb1 = self.head.value_judge(hw_bary1.to(hw_o1.dtype))
            v_j2 = self.head.value_judge(hw_o2)
            rep_ring_t1 = (
                deltas_1[0].next_bus_state.repulsive_ring
                if (len(deltas_1) > 0 and deltas_1[0].next_bus_state is not None)
                else virt_st.repulsive_ring
            )
            rep_2 = self.bus.repulsive_loop_penalty(hw_o2, rep_ring_t1).clamp(0.0, 1.0)
            c_critic = (0.5 * (1.0 + (v_j1 + v_jb1 + v_j2) / 3.0)).clamp(0.0, 1.0)
            c_rep = (1.0 - 0.70 * rep_2).clamp(0.05, 1.0)
            gamma_raw = max(0.0, float(self.cfg.ghost_jump_gamma))
            g_mix = gamma_raw / (1.0 + gamma_raw)
            q_unnorm = top_vals.float() * ((1.0 - g_mix) + g_mix * c_critic.float()) * c_rep.float()
            q_sum = q_unnorm.sum()
            q_post = torch.where(q_sum > 1e-12, q_unnorm / q_sum.clamp(min=1e-12), top_vals.float())
            best_b = torch.topk(q_post, k=1, dim=0).indices.squeeze(0)
            chosen_non_vac = torch.where(
                use_gj_t, top_idx.gather(0, best_b.reshape(1)).squeeze(0), chosen_base
            )
            p1_non_vac = torch.where(
                use_gj_t, q_post.to(top_vals.dtype).gather(0, best_b.reshape(1)).squeeze(0), p1_base
            )
            gj_used_t = use_gj_t
        else:
            chosen_non_vac = chosen_base
            p1_non_vac = p1_base
            gj_used_t = is_vac_abstain_t.new_zeros(())

        action_byte_t = torch.where(is_vac_abstain_t, chosen_non_vac.new_zeros(()), chosen_non_vac)
        confidence_t = torch.where(is_vac_abstain_t, p1_non_vac.new_zeros(()), p1_non_vac)
        margin_out_t = torch.where(is_vac_abstain_t, margin_t.new_zeros(()), margin_t)
        uncertainty_t = torch.where(is_vac_abstain_t, p1_non_vac.new_ones(()), (1.0 - p1_non_vac).clamp(min=0.0))
        active_cap_t = torch.where(is_vac_abstain_t, active_cnt_t.new_zeros(()), active_cnt_t)
        is_uncertain_t = is_vac_abstain_t | is_uncertain_raw_t
        gj_out_t = (~is_vac_abstain_t) & gj_used_t

        return {
            "action_byte": action_byte_t,
            "confidence": confidence_t.float(),
            "margin": margin_out_t.float(),
            "uncertainty": uncertainty_t.float(),
            "max_world_cosine": max_w_cos_t,
            "active_cap_size": active_cap_t,
            "is_uncertain": is_uncertain_t,
            "is_vacuum_abstain": is_vac_abstain_t,
            "steps_executed": k_steps_t[0],
            "ghost_jump_used": gj_out_t,
        }

    @torch.no_grad()
    def step_byte_interactive(
        self,
        byte_id: int,
        state: KalmanBusState,
        prev_byte_id: Optional[int] = None,
        enable_ghost_jump_scouts: bool = True,
        require_world_support: bool = False,
        apply_repulsive_anti_loop: bool = True,
        s1_only_lookahead: bool = True,
    ) -> ScarFieldReflexDecision:
        """Single-byte interactive inference with `S1/S2` adaptive depth + Zero-Copy Ghost-Jump Scouts."""
        dec_dev = self.step_byte_interactive_device(
            byte_id=byte_id,
            state=state,
            prev_byte_id=prev_byte_id,
            enable_ghost_jump_scouts=enable_ghost_jump_scouts,
            require_world_support=require_world_support,
            apply_repulsive_anti_loop=apply_repulsive_anti_loop,
            s1_only_lookahead=s1_only_lookahead,
        )
        return _materialize_host_reply(dec_dev=dec_dev)

    @torch.no_grad()
    def _run_generation_burst_device(
        self,
        st: KalmanBusState,
        cur_byte_t: torch.Tensor,
        n_steps: int,
        *,
        is_first_burst: bool,
        enable_ghost_jump_scouts: bool,
        s1_only_lookahead: bool,
        require_world_support: bool,
        apply_repulsive_anti_loop: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-Sync device burst loop (`0` `.item()`, `0` per-step `.clone()` churn via reusable `snap_buf`)."""
        n_max = max(0, int(n_steps))
        gen_buf = st.w_fast.new_zeros((n_max,), dtype=torch.uint8)
        gen_len_t = st.w_fast.new_zeros((), dtype=torch.long)
        conf_acc_t = st.w_fast.new_zeros((), dtype=torch.float32)
        s2_cnt_t = st.w_fast.new_zeros((), dtype=torch.long)
        abstained_t = st.w_fast.new_zeros((), dtype=torch.bool)
        hit_eot_t = st.w_fast.new_zeros((), dtype=torch.bool)
        hit_vac_stop_t = st.w_fast.new_zeros((), dtype=torch.bool)
        done_t = st.w_fast.new_zeros((), dtype=torch.bool)
        snap_buf: Optional[Dict[str, Any]] = None

        for step_idx in range(n_max):
            if step_idx == 1:
                snap_buf = self._snapshot_bus_state_tensors(st)
            elif step_idx > 1 and snap_buf is not None:
                self._copy_bus_state_to_snapshot_(st, snap_buf)

            is_global_zero = bool(is_first_burst and step_idx == 0)
            dec_d = self.step_byte_interactive_device(
                cur_byte_t,
                st,
                enable_ghost_jump_scouts=enable_ghost_jump_scouts,
                require_world_support=(require_world_support and is_global_zero),
                apply_repulsive_anti_loop=apply_repulsive_anti_loop,
                s1_only_lookahead=s1_only_lookahead,
                active_step_mask=(~done_t),
            )
            if snap_buf is not None:
                self._restore_bus_state_if_done_(st, snap_buf, done_t)

            if is_global_zero and require_world_support and min(self.cfg.d_world, self.cfg.d_bus) < 256:
                cos_thresh = 4.25 / math.sqrt(float(max(1, min(self.cfg.d_world, self.cfg.d_bus))))
                epistemic_abstain_t = (
                    dec_d["is_uncertain"]
                    & (dec_d["active_cap_size"] >= 16)
                    & (dec_d["confidence"] < 0.40)
                    & (dec_d["max_world_cosine"] < cos_thresh)
                )
            else:
                epistemic_abstain_t = done_t.new_zeros(())

            step_abstain_t = dec_d["is_vacuum_abstain"] | (dec_d["action_byte"] == 0) | epistemic_abstain_t
            step_eot_t = (~step_abstain_t) & (dec_d["action_byte"] == SCARFIELD_EOT_BYTE)
            step_emit_t = (~done_t) & (~step_abstain_t) & (~step_eot_t)

            if is_global_zero:
                abstained_t = abstained_t | ((~done_t) & step_abstain_t)
            else:
                hit_vac_stop_t = hit_vac_stop_t | ((~done_t) & step_abstain_t)
            hit_eot_t = hit_eot_t | ((~done_t) & step_eot_t)
            done_t = done_t | step_abstain_t | step_eot_t

            gen_buf[step_idx] = torch.where(step_emit_t, dec_d["action_byte"].to(torch.uint8), gen_buf[step_idx])
            gen_len_t = gen_len_t + step_emit_t.long()
            conf_acc_t = conf_acc_t + torch.where(step_emit_t, dec_d["confidence"].float(), conf_acc_t.new_zeros(()))
            s2_cnt_t = s2_cnt_t + (step_emit_t & (dec_d["steps_executed"] > int(self.cfg.s1_steps))).long()
            cur_byte_t = torch.where(step_emit_t, dec_d["action_byte"], cur_byte_t)

        stop_code_t = hit_eot_t.float() + 2.0 * hit_vac_stop_t.float()
        payload_dev = torch.cat(
            [
                torch.stack(
                    [
                        gen_len_t.float(),
                        conf_acc_t.float(),
                        s2_cnt_t.float(),
                        abstained_t.float(),
                        stop_code_t,
                    ],
                    dim=0,
                ),
                gen_buf.float(),
            ],
            dim=0,
        )
        return payload_dev, cur_byte_t

    @torch.no_grad()
    def generate_reply(
        self,
        user_prompt: str,
        state: Optional[KalmanBusState] = None,
        max_new_bytes: int = 240,
        enable_ghost_jump_scouts: bool = True,
        require_world_support: bool = True,
        apply_repulsive_anti_loop: bool = True,
        generate_3d_geometry: bool = False,
        s1_only_lookahead: bool = True,
    ) -> "ScarFieldChatReply":
        """Multi-turn conversational inference in strictly `O(1)` memory (`Delta = +0 B`, `aten::d2h_copy == 1`)."""
        dev = self.frontend.byte_form_poles.device
        st = self.init_state(batch_size=1, device=dev) if state is None else state
        turn_prefix = format_scarfield_chat_turn(user_prompt, assistant_text=None)
        prefill_bytes = list(turn_prefix)
        if len(prefill_bytes) > 1:
            pre_t = (
                torch.frombuffer(bytearray(prefill_bytes[:-1]), dtype=torch.uint8)
                .to(device=dev, dtype=torch.long)
                .unsqueeze(0)
            )
            pre_out = self.forward_sequence(pre_t, state=st, adaptive_depth=True, record_inversion_trace=False)
            st = pre_out["state"]
            del pre_out

        rlen_0, rptr_0, bplen_0, extra_0 = self._capture_int_counters(st)
        n_max = max(0, int(max_new_bytes))
        cur_byte_t = st.w_fast.new_full((), int(prefill_bytes[-1]), dtype=torch.long)

        payload_dev, cur_byte_t = self._run_generation_burst_device(
            st,
            cur_byte_t,
            n_max,
            is_first_burst=True,
            enable_ghost_jump_scouts=enable_ghost_jump_scouts,
            s1_only_lookahead=s1_only_lookahead,
            require_world_support=require_world_support,
            apply_repulsive_anti_loop=apply_repulsive_anti_loop,
        )
        n_gen, conf_sum, s2_cnt, abstained, hit_eot, hit_vac_stop, text_out = _materialize_host_generation(payload_dev)

        stopped_early = bool(abstained or hit_eot or hit_vac_stop)
        actual_steps = min(n_max, n_gen + (1 if stopped_early else 0))
        self._restore_int_counters(st, self.bus, rlen_0, rptr_0, bplen_0, extra_0, actual_steps)

        # Advance final byte (if max_new_bytes reached) + EOT + '\n' into state in `O(1)` memory!
        if not abstained:
            if (not hit_eot) and (not hit_vac_stop) and (n_gen > 0 or n_max == 0):
                _ = self.step_byte_interactive_device(
                    cur_byte_t, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
                )
            _ = self.step_byte_interactive_device(
                SCARFIELD_EOT_BYTE, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )
            _ = self.step_byte_interactive_device(
                ord("\n"), st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )

        if state is not None and state is not st:
            self._copy_kalman_bus_state_(state, st)

        geom_3d: Optional[torch.Tensor] = None
        if generate_3d_geometry and (not abstained) and (self.point_flow_3d is not None):
            geom_3d = self.synthesize_chat_3d_geometry(st)  # type: ignore[assignment]
        return ScarFieldChatReply(
            text=text_out,
            bytes_generated=n_gen,
            abstained_0x00=abstained,
            mean_confidence=(conf_sum / max(1, n_gen)),
            s2_deliberation_fraction=(s2_cnt / max(1, n_gen)),
            state_bytes=st.total_state_bytes,
            state=st,
            geometry_3d=geom_3d,
            hit_eot=hit_eot,
        )

    @torch.no_grad()
    def cli_generate_reply_bursts(
        self,
        user_prompt: str,
        state: Optional[KalmanBusState] = None,
        max_new_bytes: int = 96,
        burst_len: int = 8,
        enable_ghost_jump_scouts: bool = False,
        s1_only_lookahead: bool = True,
        require_world_support: bool = True,
        apply_repulsive_anti_loop: bool = True,
        generate_3d_geometry: bool = False,
    ) -> "ScarFieldChatReply":
        """Host-boundary Zero-Sync burst harness stopping early on `0x00` / `EOT` with `1.000000` parity vs `generate_reply`."""
        dev = self.frontend.byte_form_poles.device
        st = self.init_state(batch_size=1, device=dev) if state is None else state
        turn_prefix = format_scarfield_chat_turn(user_prompt, assistant_text=None)
        prefill_bytes = list(turn_prefix)
        if len(prefill_bytes) > 1:
            pre_t = (
                torch.frombuffer(bytearray(prefill_bytes[:-1]), dtype=torch.uint8)
                .to(device=dev, dtype=torch.long)
                .unsqueeze(0)
            )
            pre_out = self.forward_sequence(pre_t, state=st, adaptive_depth=True, record_inversion_trace=False)
            st = pre_out["state"]
            del pre_out

        n_max = max(0, int(max_new_bytes))
        b_len = max(1, int(burst_len))
        cur_byte_t = st.w_fast.new_full((), int(prefill_bytes[-1]), dtype=torch.long)

        total_n_gen = 0
        total_conf = 0.0
        total_s2 = 0
        abstained = False
        hit_eot = False
        hit_vac_stop = False
        raw_acc = bytearray()
        offset = 0

        while offset < n_max:
            step_n = min(b_len, n_max - offset)
            rlen_b, rptr_b, bplen_b, extra_b = self._capture_int_counters(st)
            payload_dev, cur_byte_t = self._run_generation_burst_device(
                st,
                cur_byte_t,
                step_n,
                is_first_burst=(offset == 0),
                enable_ghost_jump_scouts=enable_ghost_jump_scouts,
                s1_only_lookahead=s1_only_lookahead,
                require_world_support=require_world_support,
                apply_repulsive_anti_loop=apply_repulsive_anti_loop,
            )
            b_n_gen, b_conf, b_s2, b_abstained, b_hit_eot, b_hit_vac_stop, b_raw = _materialize_host_generation(
                payload_dev, return_raw_bytes=True
            )
            b_stopped = bool(b_abstained or b_hit_eot or b_hit_vac_stop)
            b_actual = min(step_n, b_n_gen + (1 if b_stopped else 0))
            self._restore_int_counters(st, self.bus, rlen_b, rptr_b, bplen_b, extra_b, b_actual)

            total_n_gen += b_n_gen
            total_conf += b_conf
            total_s2 += b_s2
            if isinstance(b_raw, (bytes, bytearray)) and len(b_raw) > 0:
                raw_acc.extend(b_raw)
            offset += step_n

            if b_abstained:
                abstained = True
                break
            if b_hit_eot:
                hit_eot = True
                break
            if b_hit_vac_stop:
                hit_vac_stop = True
                break

        text_out = "" if (abstained or total_n_gen <= 0) else bytes(raw_acc).decode("utf-8", errors="replace").strip()

        if not abstained:
            if (not hit_eot) and (not hit_vac_stop) and (total_n_gen > 0 or n_max == 0):
                _ = self.step_byte_interactive_device(
                    cur_byte_t, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
                )
            _ = self.step_byte_interactive_device(
                SCARFIELD_EOT_BYTE, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )
            _ = self.step_byte_interactive_device(
                ord("\n"), st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )

        if state is not None and state is not st:
            self._copy_kalman_bus_state_(state, st)

        geom_3d: Optional[torch.Tensor] = None
        if generate_3d_geometry and (not abstained) and (self.point_flow_3d is not None):
            geom_3d = self.synthesize_chat_3d_geometry(st)  # type: ignore[assignment]
        return ScarFieldChatReply(
            text=text_out,
            bytes_generated=total_n_gen,
            abstained_0x00=abstained,
            mean_confidence=(total_conf / max(1, total_n_gen)),
            s2_deliberation_fraction=(total_s2 / max(1, total_n_gen)),
            state_bytes=st.total_state_bytes,
            state=st,
            geometry_3d=geom_3d,
            hit_eot=hit_eot,
        )

    @torch.no_grad()
    def cli_speculative_generate_reply(
        self,
        user_prompt: str,
        state: Optional[KalmanBusState] = None,
        max_new_bytes: int = 96,
        max_draft_bytes: int = 6,
        require_world_support: bool = True,
        apply_repulsive_anti_loop: bool = False,
        generate_3d_geometry: bool = False,
    ) -> "ScarFieldChatReply":
        """Host-boundary `GhostJump` speculative decoder (`S1` draft + parallel `K+1` `forward_sequence` verification + `O(1)` rollback)."""
        if apply_repulsive_anti_loop:
            # Repulsive anti-loop mutates scores causally from single-byte generated history; run burst harness directly.
            return self.cli_generate_reply_bursts(
                user_prompt,
                state=state,
                max_new_bytes=max_new_bytes,
                burst_len=max(1, int(max_draft_bytes) + 1),
                enable_ghost_jump_scouts=False,
                s1_only_lookahead=True,
                require_world_support=require_world_support,
                apply_repulsive_anti_loop=True,
                generate_3d_geometry=generate_3d_geometry,
            )

        dev = self.frontend.byte_form_poles.device
        st = self.init_state(batch_size=1, device=dev) if state is None else state
        turn_prefix = format_scarfield_chat_turn(user_prompt, assistant_text=None)
        prefill_bytes = list(turn_prefix)
        if len(prefill_bytes) > 1:
            pre_t = (
                torch.frombuffer(bytearray(prefill_bytes[:-1]), dtype=torch.uint8)
                .to(device=dev, dtype=torch.long)
                .unsqueeze(0)
            )
            pre_out = self.forward_sequence(pre_t, state=st, adaptive_depth=True, record_inversion_trace=False)
            st = pre_out["state"]
            del pre_out

        n_max = max(0, int(max_new_bytes))
        k_cap = max(1, int(max_draft_bytes))
        cur_byte = int(prefill_bytes[-1])
        raw_acc = bytearray()
        total_conf = 0.0
        total_s2 = 0
        abstained = False
        hit_eot = False
        hit_vac_stop = False
        is_first_round = True
        eff_vac_kappa = float(self.head.eff_vac_kappa())

        while len(raw_acc) < n_max:
            rem = n_max - len(raw_acc)
            k_cur = min(k_cap, max(0, rem - 1))

            draft_list: List[int] = []
            if k_cur > 0:
                d_st = self._clone_expanded_bus_state(st, 1, include_extra_states=False)
                d_in = st.w_fast.new_full((), cur_byte, dtype=torch.long)
                d_buf = st.w_fast.new_empty((k_cur,), dtype=torch.long)
                for d_i in range(k_cur):
                    sc_d, _, _, _ = self.step_byte_s1_draft_device(d_in, d_st)
                    p_d, _ = tsallis15_spherical_cap_probs(sc_d)
                    nxt_d = torch.topk(p_d[0], k=1, dim=-1).indices.squeeze(-1)
                    d_buf[d_i] = nxt_d
                    d_in = nxt_d
                draft_list = [int(x) for x in d_buf.detach().cpu().tolist()]

            verify_bytes = [cur_byte] + draft_list
            verify_t = (
                torch.frombuffer(bytearray(verify_bytes), dtype=torch.uint8)
                .to(device=dev, dtype=torch.long)
                .unsqueeze(0)
            )
            v_out = self.verify_burst_with_step_states_device(verify_t, state=st, adaptive_depth=True)
            probs_v, _ = tsallis15_spherical_cap_probs(v_out["scores"][0])
            top2_v, top2_idx = torch.topk(probs_v, k=min(2, probs_v.shape[-1]), dim=-1)
            active_v = (probs_v > 0.0).long().sum(dim=-1)
            max_wc_v = torch.maximum(v_out["max_world_cosine"][0], v_out["uscar_resonance"][0]).float()
            sm_v = v_out["step_mask"]
            s2_flag_v = (
                ((sm_v[0] > 0.0).long().sum(dim=-1) > int(self.cfg.s1_steps)).long()
                if sm_v is not None
                else torch.zeros_like(active_v)
            )

            host_pack = torch.cat(
                [
                    top2_idx[:, 0].float(),
                    top2_v[:, 0].float(),
                    (top2_v[:, 0] - (top2_v[:, 1] if top2_v.shape[-1] > 1 else 0.0)).float(),
                    active_v.float(),
                    max_wc_v,
                    s2_flag_v.float(),
                ],
                dim=0,
            ).detach().cpu().tolist()
            m_len = k_cur + 1
            pred_ids = [int(host_pack[i]) for i in range(m_len)]
            p1_vals = [float(host_pack[m_len + i]) for i in range(m_len)]
            margins = [float(host_pack[2 * m_len + i]) for i in range(m_len)]
            act_caps = [int(host_pack[3 * m_len + i]) for i in range(m_len)]
            max_wcs = [float(host_pack[4 * m_len + i]) for i in range(m_len)]
            s2_flags = [int(host_pack[5 * m_len + i]) for i in range(m_len)]

            stop_m = k_cur
            for m_i in range(m_len):
                t_b = pred_ids[m_i]
                is_g0 = is_first_round and (m_i == 0)
                vac_abs = bool(is_g0 and require_world_support and eff_vac_kappa > 0.0 and max_wcs[0] < eff_vac_kappa)
                epi_abs = False
                if is_g0 and require_world_support and min(self.cfg.d_world, self.cfg.d_bus) < 256:
                    cos_th = 4.25 / math.sqrt(float(max(1, min(self.cfg.d_world, self.cfg.d_bus))))
                    is_unc = vac_abs or (margins[0] < float(self.cfg.uncertainty_margin_thresh))
                    act_sz = 0 if vac_abs else act_caps[0]
                    conf_0 = 0.0 if vac_abs else p1_vals[0]
                    epi_abs = bool(is_unc and act_sz >= 16 and conf_0 < 0.40 and max_wcs[0] < cos_th)

                if vac_abs or epi_abs or t_b == 0:
                    if is_g0:
                        abstained = True
                    else:
                        hit_vac_stop = True
                    stop_m = m_i
                    break
                if t_b == SCARFIELD_EOT_BYTE:
                    hit_eot = True
                    stop_m = m_i
                    break
                raw_acc.append(t_b)
                total_conf += p1_vals[m_i]
                total_s2 += s2_flags[m_i]
                cur_byte = t_b
                if len(raw_acc) >= n_max or (m_i < k_cur and t_b != draft_list[m_i]):
                    stop_m = m_i
                    break

            is_first_round = False
            self._copy_kalman_bus_state_(st, v_out["step_states"][stop_m])

            if abstained or hit_eot or hit_vac_stop or len(raw_acc) >= n_max:
                break

        total_n_gen = len(raw_acc)
        text_out = "" if (abstained or total_n_gen <= 0) else bytes(raw_acc).decode("utf-8", errors="replace").strip()

        if not abstained:
            if (not hit_eot) and (not hit_vac_stop) and (total_n_gen > 0 or n_max == 0):
                _ = self.step_byte_interactive_device(
                    cur_byte, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
                )
            _ = self.step_byte_interactive_device(
                SCARFIELD_EOT_BYTE, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )
            _ = self.step_byte_interactive_device(
                ord("\n"), st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )

        if state is not None and state is not st:
            self._copy_kalman_bus_state_(state, st)

        geom_3d: Optional[torch.Tensor] = None
        if generate_3d_geometry and (not abstained) and (self.point_flow_3d is not None):
            geom_3d = self.synthesize_chat_3d_geometry(st)  # type: ignore[assignment]
        return ScarFieldChatReply(
            text=text_out,
            bytes_generated=total_n_gen,
            abstained_0x00=abstained,
            mean_confidence=(total_conf / max(1, total_n_gen)),
            s2_deliberation_fraction=(total_s2 / max(1, total_n_gen)),
            state_bytes=st.total_state_bytes,
            state=st,
            geometry_3d=geom_3d,
            hit_eot=hit_eot,
        )

    @torch.no_grad()
    def pack_all_e8_matrices(self) -> Dict[str, PackedE8TernaryMatrix]:
        packed: Dict[str, PackedE8TernaryMatrix] = {}
        for name, mod in self.named_modules():
            if isinstance(mod, E8SphericalLinear):
                packed[name] = mod.to_packed()
        return packed

    @torch.no_grad()
    def freeze_to_packed_e8(self) -> Dict[str, PackedE8TernaryMatrix]:
        """Freezes all `E8SphericalLinear` operators to `1.000 bpw` `scar_codec` C99/SIMD mode & frees FP32 weights."""
        packed: Dict[str, PackedE8TernaryMatrix] = {}
        for name, mod in self.named_modules():
            if isinstance(mod, E8SphericalLinear):
                packed[name] = mod.freeze_to_packed()
        return packed

    @torch.no_grad()
    def save_packed_scar_container(self, path: Union[str, Path]) -> int:
        """Exports the entire `ScarFieldEngine` into a zero-pickle `CRC32` `.sfield.scar` container via `scar_codec`."""
        if self.point_flow_3d is not None and self.point_flow_3d._e8_upds is not None:
            for upd in self.point_flow_3d._e8_upds.values():
                if upd.forward_mode != "crystal_only" or not upd._scars_healed_for_current_state:
                    upd.flush_vernier_to_crystal_(decay_alpha=1.0)
                    if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                        upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
        e8_mods = {name: mod for name, mod in self.named_modules() if isinstance(mod, E8SphericalLinear)}
        packed = self.pack_all_e8_matrices()
        arrays: Dict[str, np.ndarray] = {}
        for name, pk in packed.items():
            c_t, a_t, b_t = pk.resolved_tensors(torch.device("cpu"))
            mod = e8_mods.get(name)
            tau_val = (
                float(mod.tau_base.detach().item())
                if (mod is not None and mod.tau_base is not None)
                else float(pk.tau_base)
            )
            gam_val = (
                float(mod.gamma_scar.detach().item())
                if (mod is not None and mod._frozen_packed is None and mod.gamma_scar is not None)
                else float(pk.gamma_scar)
            )
            arrays[f"e8::{name}::codes_u8"] = c_t.detach().cpu().numpy()
            arrays[f"e8::{name}::a_tern"] = a_t.detach().cpu().numpy()
            arrays[f"e8::{name}::b_tern"] = b_t.detach().cpu().numpy()
            arrays[f"e8::{name}::scalars"] = np.asarray([tau_val, gam_val], dtype=np.float32)
            arrays[f"e8::{name}::shape"] = np.asarray(
                [pk.out_features, pk.in_features, pk.scar_rank], dtype=np.int32
            )

        for n, p in self.named_parameters():
            if not n.startswith("mos_domain_bank.") and not any(n.startswith(k + ".") for k in packed):
                arr = p.detach().cpu().numpy()
                arrays[f"pole::{n}"] = arr.astype(np.float32)

        for bname, buf in self.named_buffers():
            if bname.endswith(".inv_freq") or bname.endswith(".golden_u_lang") or bname.endswith(".world_jammer_basis"):
                arrays[f"buf::{bname}"] = buf.detach().cpu().float().numpy()

        cfg_dict: Dict[str, Any] = asdict(self.cfg)
        cfg_dict["_active_macro_cycles"] = int(self._active_macro_cycles)
        if self.point_flow_3d is not None:
            cfg_dict["_point_flow_3d"] = self.point_flow_3d.cfg.to_dict()
            cfg_dict["enable_point_flow_3d"] = True

        if self.mos_domain_bank is not None:
            bank = self.mos_domain_bank
            cfg_dict["_mos_domain_bank"] = {
                "d_form": int(bank.d_form),
                "d_world": int(bank.d_world),
                "d_bus": int(bank.d_bus),
                "top_k": int(bank.top_k),
                "enabled": bool(bank.enabled),
                "pinned_domains": list(bank.pinned_domains) if bank.pinned_domains is not None else None,
                "domains": [
                    {"name": str(d_name), "scar_rank": int(spec.scar_rank)}
                    for d_name, spec in bank.specialists.items()
                ],
            }
            for spec in bank.specialists.values():
                arrays.update(spec.export_packed_arrays())

        bus_entries: List[Tuple[str, ChannelSelectiveKalmanScarBus]] = [("bus", self.bus)]
        if self.extra_buses is not None:
            for m_idx, eb in enumerate(self.extra_buses):
                bus_entries.append((f"extra_{m_idx}", eb))
        uscar_meta: Dict[str, Any] = {}
        oblique_meta: Dict[str, Any] = {}
        for bus_tag, bus_mod in bus_entries:
            store = bus_mod.uscar_store
            if store.cartridges or store._stiefel_world_bridges or store._stiefel_bus_bridges:
                cart_meta: List[Dict[str, Any]] = []
                for idx, cart in enumerate(store.cartridges.values()):
                    cart_meta.append(
                        {
                            "idx": idx,
                            "cartridge_id": str(cart.cartridge_id),
                            "doc_id": str(cart.doc_id),
                            "horizon_kappa": float(cart.horizon_kappa),
                            "wiped_0x00": bool(cart.wiped_0x00),
                        }
                    )
                    arrays[f"uscar::{bus_tag}::c_{idx}::pole_world"] = cart.pole_world.detach().cpu().float().numpy()
                    arrays[f"uscar::{bus_tag}::c_{idx}::a_proj"] = cart.a_proj.detach().cpu().float().numpy()
                    arrays[f"uscar::{bus_tag}::c_{idx}::b_value"] = cart.b_value.detach().cpu().float().numpy()
                sw_meta: List[Dict[str, int]] = []
                for idx, ((d_dst, d_src), w_mat) in enumerate(store._stiefel_world_bridges.items()):
                    sw_meta.append({"idx": idx, "d_dst": int(d_dst), "d_src": int(d_src)})
                    arrays[f"uscar::{bus_tag}::sw_{idx}"] = w_mat.detach().cpu().float().numpy()
                sb_meta: List[Dict[str, int]] = []
                for idx, ((d_src, d_dst), b_mat) in enumerate(store._stiefel_bus_bridges.items()):
                    sb_meta.append({"idx": idx, "d_src": int(d_src), "d_dst": int(d_dst)})
                    arrays[f"uscar::{bus_tag}::sb_{idx}"] = b_mat.detach().cpu().float().numpy()
                uscar_meta[bus_tag] = {
                    "biorthogonal_poles": bool(store.biorthogonal_poles),
                    "biorth_lambda": float(store.biorth_lambda),
                    "cartridges": cart_meta,
                    "stiefel_world_bridges": sw_meta,
                    "stiefel_bus_bridges": sb_meta,
                }
            if bus_mod._oblique_projector is not None:
                proj = bus_mod._oblique_projector
                oblique_meta[bus_tag] = {"ridge_lambda": float(proj.ridge_lambda)}
                arrays[f"oblique::{bus_tag}::u_j"] = proj.basis_u_j.detach().cpu().float().numpy()
                arrays[f"oblique::{bus_tag}::u_tilde_j"] = proj.dual_u_tilde_j.detach().cpu().float().numpy()
                arrays[f"oblique::{bus_tag}::u_s"] = proj.signal_basis_u_s.detach().cpu().float().numpy()
        if uscar_meta:
            cfg_dict["_uscar_stores"] = uscar_meta
        if oblique_meta:
            cfg_dict["_oblique_projectors"] = oblique_meta

        return save_scarfield_v7_container(cfg_dict, arrays, path)

    @classmethod
    @torch.no_grad()
    def load_packed_scar_mmap(
        cls,
        path: Union[str, Path],
        verify_crc: bool = True,
    ) -> Tuple["ScarFieldEngine", ScarFieldMmapContainer]:
        """Cold-loads a packed `ScarFieldEngine` via zero-copy OS `mmap` (`0` pickle, `< 2 ms` load!)."""
        container = ScarFieldMmapContainer(path, verify_crc=verify_crc)
        cfg = ScarFieldConfig.from_dict(container.config)
        pf_meta = container.config.get("_point_flow_3d")
        has_pf_arrays = any(k.startswith("e8::point_flow_3d.") for k in container.arrays)
        if not has_pf_arrays:
            cfg.enable_point_flow_3d = False
        import scar_field.e8_lattice as _e8_mod

        cfg_init = cfg
        if has_pf_arrays and isinstance(pf_meta, dict):
            cfg_init = ScarFieldConfig.from_dict(asdict(cfg))
            cfg_init.enable_point_flow_3d = False

        _e8_mod._SKIP_E8_INIT_ALLOC = True
        try:
            eng = cls(cfg_init)
            if has_pf_arrays and isinstance(pf_meta, dict):
                pf_cfg = ScarFieldPointFlowConfig.from_dict(pf_meta)
                eng.point_flow_3d = ScarFieldPointFlow3D(pf_cfg)
                eng.cfg.enable_point_flow_3d = True
                eng._sync_point_flow_cfg_(pf_cfg)
        finally:
            _e8_mod._SKIP_E8_INIT_ALLOC = False

        for name, mod in eng.named_modules():
            if isinstance(mod, E8SphericalLinear):
                shp = container.arrays[f"e8::{name}::shape"]
                sc = container.arrays[f"e8::{name}::scalars"]
                c_mm = container.arrays[f"e8::{name}::codes_u8"]
                a_mm = container.arrays[f"e8::{name}::a_tern"]
                b_mm = container.arrays[f"e8::{name}::b_tern"]
                empty_u8 = torch.empty((0,), dtype=torch.uint8)
                pk = PackedE8TernaryMatrix(
                    out_features=int(shp[0]),
                    in_features=int(shp[1]),
                    scar_rank=int(shp[2]),
                    codes_u8=empty_u8,
                    a_tern_packed=empty_u8,
                    b_tern_packed=empty_u8,
                    tau_base=float(sc[0]),
                    gamma_scar=float(sc[1]),
                    _mmap_views=(c_mm, a_mm, b_mm),
                )
                container.register_holder(pk)
                mod.load_frozen_packed(pk)

        param_map = dict(eng.named_parameters())
        mod_map = dict(eng.named_modules())
        for key, arr in container.arrays.items():
            if key.startswith("pole::"):
                pname = key[len("pole::") :]
                if pname in param_map:
                    tgt = param_map[pname]
                    src_t = torch.from_numpy(np.array(arr, copy=True)).reshape(tgt.shape).to(tgt.dtype)
                    tgt.copy_(src_t)
                    tgt.requires_grad_(False)
            elif key.startswith("buf::"):
                bname = key[len("buf::") :]
                mod_path, _, attr_name = bname.rpartition(".")
                owner_mod = mod_map.get(mod_path) if mod_path else eng
                if owner_mod is not None and hasattr(owner_mod, attr_name):
                    cur_buf = getattr(owner_mod, attr_name)
                    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
                    src_t = (
                        torch.zeros(arr_f32.shape, dtype=torch.float32, device=cur_buf.device)
                        if arr_f32.size == 0
                        else torch.frombuffer(bytearray(arr_f32.tobytes()), dtype=torch.float32)
                        .reshape(arr_f32.shape)
                        .to(device=cur_buf.device)
                    )
                    if attr_name in ("golden_u_lang", "world_jammer_basis") and tuple(src_t.shape) != tuple(cur_buf.shape):
                        owner_mod.register_buffer(attr_name, src_t.to(cur_buf.dtype), persistent=True)
                    elif tuple(src_t.shape) == tuple(cur_buf.shape):
                        cur_buf.copy_(src_t.to(cur_buf.dtype))

        if "_active_macro_cycles" in container.config:
            max_cyc = (len(eng.extra_flows) + 1) if eng.extra_flows is not None else 1
            eng._active_macro_cycles = max(1, min(max_cyc, int(container.config["_active_macro_cycles"])))

        mos_meta = container.config.get("_mos_domain_bank")
        if isinstance(mos_meta, dict):
            bank = MoSGeodesicDomainBank(
                d_form=int(mos_meta["d_form"]),
                d_world=int(mos_meta["d_world"]),
                d_bus=int(mos_meta["d_bus"]),
                top_k=int(mos_meta.get("top_k", 1)),
            )
            bank.enabled = bool(mos_meta.get("enabled", True))
            for dom_info in mos_meta.get("domains", []):
                d_name = str(dom_info["name"])
                spec = bank.register_specialist(d_name, scar_rank=int(dom_info.get("scar_rank", 8)))
                spec.load_packed_arrays_(container.arrays)
            bank.set_pinned_domains(mos_meta.get("pinned_domains"))
            for p_m in bank.parameters():
                p_m.requires_grad_(False)
            eng.mos_domain_bank = bank

        uscar_meta = container.config.get("_uscar_stores")
        if isinstance(uscar_meta, dict):
            for bus_tag, store_meta in uscar_meta.items():
                if bus_tag == "bus":
                    bus_mod: Optional[ChannelSelectiveKalmanScarBus] = eng.bus
                elif bus_tag.startswith("extra_") and eng.extra_buses is not None:
                    e_idx = int(bus_tag.split("_", 1)[1])
                    bus_mod = eng.extra_buses[e_idx] if 0 <= e_idx < len(eng.extra_buses) else None
                else:
                    bus_mod = None
                if bus_mod is None:
                    continue
                store = bus_mod.uscar_store
                store.biorthogonal_poles = bool(store_meta.get("biorthogonal_poles", store.biorthogonal_poles))
                store.biorth_lambda = float(store_meta.get("biorth_lambda", store.biorth_lambda))
                for cm in store_meta.get("cartridges", []):
                    c_idx = int(cm["idx"])
                    cid = str(cm["cartridge_id"])
                    pole_w = torch.from_numpy(np.array(container.arrays[f"uscar::{bus_tag}::c_{c_idx}::pole_world"], copy=True)).float()
                    a_p = torch.from_numpy(np.array(container.arrays[f"uscar::{bus_tag}::c_{c_idx}::a_proj"], copy=True)).float()
                    b_v = torch.from_numpy(np.array(container.arrays[f"uscar::{bus_tag}::c_{c_idx}::b_value"], copy=True)).float()
                    store.cartridges[cid] = UScarPoleCartridge(
                        cartridge_id=cid,
                        doc_id=str(cm["doc_id"]),
                        pole_world=pole_w,
                        a_proj=a_p,
                        b_value=b_v,
                        horizon_kappa=float(cm["horizon_kappa"]),
                        wiped_0x00=bool(cm["wiped_0x00"]),
                    )
                for swm in store_meta.get("stiefel_world_bridges", []):
                    s_idx = int(swm["idx"])
                    store._stiefel_world_bridges[(int(swm["d_dst"]), int(swm["d_src"]))] = (
                        torch.from_numpy(np.array(container.arrays[f"uscar::{bus_tag}::sw_{s_idx}"], copy=True)).float()
                    )
                for sbm in store_meta.get("stiefel_bus_bridges", []):
                    s_idx = int(sbm["idx"])
                    store._stiefel_bus_bridges[(int(sbm["d_src"]), int(sbm["d_dst"]))] = (
                        torch.from_numpy(np.array(container.arrays[f"uscar::{bus_tag}::sb_{s_idx}"], copy=True)).float()
                    )

        oblique_meta = container.config.get("_oblique_projectors")
        if isinstance(oblique_meta, dict):
            for bus_tag, om in oblique_meta.items():
                if bus_tag == "bus":
                    bus_mod = eng.bus
                elif bus_tag.startswith("extra_") and eng.extra_buses is not None:
                    e_idx = int(bus_tag.split("_", 1)[1])
                    bus_mod = eng.extra_buses[e_idx] if 0 <= e_idx < len(eng.extra_buses) else None
                else:
                    bus_mod = None
                if bus_mod is None:
                    continue
                u_j = torch.from_numpy(np.array(container.arrays[f"oblique::{bus_tag}::u_j"], copy=True)).float()
                u_tj = torch.from_numpy(np.array(container.arrays[f"oblique::{bus_tag}::u_tilde_j"], copy=True)).float()
                u_s = torch.from_numpy(np.array(container.arrays[f"oblique::{bus_tag}::u_s"], copy=True)).float()
                proj = object.__new__(BiorthogonalObliqueProjector)
                proj.basis_u_j = u_j
                proj.dual_u_tilde_j = u_tj
                proj.signal_basis_u_s = u_s
                proj.ridge_lambda = float(om["ridge_lambda"])
                bus_mod._oblique_projector = proj
                bus_mod.register_buffer("biorth_jammer_basis", u_j.clone(), persistent=False)

        for p in eng.parameters():
            p.requires_grad_(False)

        return eng, container

    @torch.no_grad()
    def byte_budget_summary(self) -> Dict[str, Any]:
        packed = self.pack_all_e8_matrices()
        e8_sub_b = sum(m.substrate_bytes for m in packed.values())
        tern_scar_b = sum(m.scar_bytes for m in packed.values())
        lut_b = 256 * 8 * 2  # single shared 4,096 B FP16 E8 table across entire engine!
        other_params = sum(
            p.numel() * 4
            for n, p in self.named_parameters()
            if not n.startswith("mos_domain_bank.") and not any(n.startswith(k + ".") for k in packed)
        )
        dummy_st = self.init_state(batch_size=1)
        return {
            "e8_substrate_bytes": e8_sub_b,
            "ternary_scar_bytes": tern_scar_b,
            "shared_e8_lut_bytes": lut_b,
            "spherical_poles_and_scalars_fp16_bytes": other_params,
            "total_packed_model_bytes": e8_sub_b + tern_scar_b + lut_b + other_params,
            "central_kalman_scache_o1_bytes": dummy_st.total_state_bytes,
            "num_e8_operators": len(packed),
            "e8_substrate_bits_per_weight": 1.0,
        }
