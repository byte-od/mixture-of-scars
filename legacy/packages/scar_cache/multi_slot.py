"""MultiSlotSCache: Tensorized Multi-Slot Strictly O(1) Associative Memory.

Implementa os 5 pilares para substituição de KV Cache em complexidade de espaço O(1)
em relação ao comprimento da sequência T (delta_bytes == 0; o preset padrão 8x32x32
ocupa 34 KB no L1, sem teto obrigatório de 34.8 KB):
1. Tensorização Multi-Slot (ex: 8 x 32 x 32) com PCGrad Local por Slot.
2. Regra Delta de Sobrescrita Exata (Widrow-Hoff Anti-Ghosting).
3. Roteamento Competitivo por Slot (Slot Attention / Ingestion).
4. Decaimento Temporal Heterogêneo Multi-Escala (γ diferenciado por slot).
5. Inferência Recorrente O(1) em < 5 µs e modo de acumulação sequencial.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple, Union
import math
import torch
import torch.nn as nn

from scar_cache.core import (
    _add_pow2_pair_f32,
    _bmm_k_multiband,
    _combine_pow2_terms_no_ftz,
    _elem_pow2_split_f32,
    _matmul_k_multiband,
    _router_logits_pow2,
    _safe_l2_normalize,
    _sum_pow2_no_ftz_raw,
    _tsallis15_spherical_cap_no_ftz,
    _unit_vec_pow2_f32,
)
from scar_cache.projections import (
    chunked_delta_rule_update,
    delta_rule_update,
    project_conflicting_gradients_per_slot,
)
from scar_codec.core import (
    _abs_amax_bits_and_pow2_torch,
    _ldexp_no_ftz_mps,
    _mps_safe_qr,
    _scale_no_ftz_mps,
)

_FLT32_MAX_F32 = float(torch.finfo(torch.float32).max)


@torch.no_grad()
def _slot_injection_fwd_chunk(
    x_c: torch.Tensor,
    rw_c: Optional[torch.Tensor],
    q_f32: Optional[torch.Tensor],
    w_eff: torch.Tensor,
    has_any_bool: torch.Tensor,
    w_all_fin: torch.Tensor,
    q_all_fin: Optional[torch.Tensor],
    exp_q: Optional[torch.Tensor],
    u_zm: Optional[torch.Tensor],
    u_ze: Optional[torch.Tensor],
    u_zok: Optional[torch.Tensor],
    m_s: float,
    e_s: int,
    K: int,
    D: int,
    pre_slotted: bool,
    has_z: bool,
    add_residual: bool,
    return_aux: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    cn = x_c.shape[0]
    x_all_fin, _, _, _, exp_x = _abs_amax_bits_and_pow2_torch(x_c, dim=-1, keepdim=True)
    xm, xe, x_ok_nz, _ = _elem_pow2_split_f32(x_c)

    if q_f32 is not None and not pre_slotted:
        scale_r = 1.0 / math.sqrt(D)
        sm, se, sok = _matmul_k_multiband(
            x_c, None, x_all_fin, q_f32.t(), scale_post=scale_r, b_ok=q_all_fin, n_bands_a=6, n_bands_b=6
        )
        scores_raw = torch.where(sok, _ldexp_no_ftz_mps(sm, se), torch.zeros_like(sm))
        scores_fin = torch.isfinite(scores_raw).all(dim=-1, keepdim=True) & x_all_fin & q_all_fin
        max_se = torch.where(sok, se, torch.full_like(se, -1000000)).amax(dim=-1, keepdim=True)
        scores_rel = torch.where(sok, _ldexp_no_ftz_mps(sm, (se - max_se).clamp(min=-150)), torch.zeros_like(sm))
        scores_hi = (scores_rel - scores_rel.amax(dim=-1, keepdim=True)) * 1.0e4
        scores = torch.where(
            x_all_fin & q_all_fin,
            torch.where(scores_fin, scores_raw, scores_hi),
            torch.zeros_like(scores_raw),
        )
        rw_f32 = _tsallis15_spherical_cap_no_ftz(scores, dim=-1)
    elif rw_c is not None:
        rw_f32 = rw_c
    else:
        rw_f32 = torch.full((cn, K), 1.0 / float(max(1, K)), device=x_c.device, dtype=torch.float32)

    slots_knd = x_c.unsqueeze(0).expand(K, cn, D) if not pre_slotted else x_c.transpose(0, 1)
    s_fin_raw_knd = (
        (x_all_fin.unsqueeze(0).expand(K, cn, 1) if not pre_slotted else x_all_fin.transpose(0, 1))
        & has_any_bool
    )
    raw_dm_knd, raw_de_knd, raw_dok_knd = _bmm_k_multiband(
        slots_knd,
        None,
        s_fin_raw_knd,
        w_eff,
        b_ok=w_all_fin,
        n_bands_a=6,
        n_bands_b=6,
    )
    raw_deltas_m = raw_dm_knd.transpose(0, 1)
    raw_deltas_e = raw_de_knd.transpose(0, 1)
    raw_deltas_ok = raw_dok_knd.transpose(0, 1)
    deltas_c = (
        torch.where(raw_deltas_ok, _ldexp_no_ftz_mps(raw_deltas_m, raw_deltas_e), torch.zeros_like(raw_deltas_m))
        if return_aux
        else None
    )
    if m_s != 0.0:
        dm_sc, d_er, d_ok_nz, _ = _elem_pow2_split_f32(raw_deltas_m * m_s)
        deltas_m = dm_sc
        deltas_e = raw_deltas_e + e_s + d_er
        deltas_ok = raw_deltas_ok & d_ok_nz
    else:
        deltas_m = torch.zeros_like(raw_deltas_m)
        deltas_e = torch.zeros_like(raw_deltas_e)
        deltas_ok = torch.zeros_like(raw_deltas_ok)

    if has_z:
        u_xm, u_xe, u_xok, _, _, _ = _unit_vec_pow2_f32(x_c, dim=-1)
        if not pre_slotted:
            cos_m, cos_e, cos_ok = _matmul_k_multiband(
                u_xm, u_xe, u_xok, u_zm.t(), b_exp=u_ze.t(), b_ok=u_zok.t(), n_bands_a=6, n_bands_b=6
            )
        else:
            cos_m, cos_e, cos_ok = _sum_pow2_no_ftz_raw(
                u_xm * u_zm.unsqueeze(0),
                dim=-1,
                exp_offset=u_xe + u_ze.unsqueeze(0),
                ok_mask=u_xok & u_zok.unsqueeze(0),
                n_bands=12,
                band_width=50,
            )
        aff_c = (
            torch.where(cos_ok & has_any_bool, _ldexp_no_ftz_mps(cos_m, cos_e), torch.zeros_like(cos_m))
            if return_aux
            else None
        )
        gt_m = torch.where(cos_ok & (cos_m > 0.0), cos_m, torch.zeros_like(cos_m))
        gt_e = cos_e
        gt_ok = cos_ok & (cos_m > 0.0)
    else:
        aff_c = (
            torch.zeros((cn, K), device=x_c.device, dtype=torch.float32)
            if return_aux
            else None
        )
        gt_m = torch.full((cn, K), 0.5, device=x_c.device, dtype=torch.float32)
        gt_e = torch.ones((cn, K), device=x_c.device, dtype=torch.int32)
        gt_ok = torch.ones((cn, K), device=x_c.device, dtype=torch.bool)

    rw_m, rw_e, rw_ok_nz, _ = _elem_pow2_split_f32(rw_f32)
    eff_m, eff_er, eff_ok_nz, _ = _elem_pow2_split_f32(rw_m * gt_m)
    eff_e = rw_e + gt_e + eff_er
    eff_ok = rw_ok_nz & gt_ok & eff_ok_nz

    w_m0, w_er, w_ok_nz, _ = _elem_pow2_split_f32(eff_m.unsqueeze(-1) * deltas_m)
    w_e0 = eff_e.unsqueeze(-1) + deltas_e + w_er
    w_ok0 = eff_ok.unsqueeze(-1) & deltas_ok & w_ok_nz

    if not pre_slotted:
        s_m, s_e, s_ok = _sum_pow2_no_ftz_raw(
            w_m0, dim=1, exp_offset=w_e0, ok_mask=w_ok0, n_bands=min(28, max(1, K)), band_width=50
        )
        inj_terms: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [(s_m, s_e, s_ok)]
        if add_residual:
            inj_terms.append((xm, xe, x_ok_nz & x_all_fin & has_any_bool))
            raw_sum = _combine_pow2_terms_no_ftz(inj_terms, x_c)
            inj_out_c = torch.where(has_any_bool, raw_sum.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), x_c)
        else:
            inj_out_c = _combine_pow2_terms_no_ftz(inj_terms, x_c)
    else:
        if add_residual:
            raw_sum = _combine_pow2_terms_no_ftz(
                [(w_m0, w_e0, w_ok0), (xm, xe, x_ok_nz & x_all_fin & has_any_bool)], x_c
            )
            inj_out_c = torch.where(has_any_bool, raw_sum.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), x_c)
        else:
            inj_out_c = torch.where(w_ok0, _ldexp_no_ftz_mps(w_m0, w_e0), torch.zeros_like(w_m0))

    return inj_out_c, deltas_c, aff_c


@torch.no_grad()
def _slot_injection_pow2(
    x_f32: torch.Tensor,
    rw_ext: Optional[torch.Tensor],
    slot_queries: Optional[torch.Tensor],
    w_eff: torch.Tensor,
    z_eff: Optional[torch.Tensor],
    has_any_bool: torch.Tensor,
    scale: float,
    pre_slotted: bool,
    use_gate: bool,
    add_residual: bool = False,
) -> torch.Tensor:
    """Post-backprop `@torch.no_grad()` `2^E`-scaled MultiSlot routing + slot einsum + cosine gate injection."""
    K, D, _ = w_eff.shape
    N = x_f32.shape[:-2].numel() if pre_slotted else x_f32.shape[:-1].numel()
    if N == 0 or K == 0 or D == 0:
        pass_through = (K == 0 and D > 0 and N > 0) and (add_residual is not False and add_residual != 0)
        return x_f32 if pass_through else torch.zeros_like(x_f32)

    has_sq = slot_queries is not None and not pre_slotted
    has_z = z_eff is not None and use_gate
    N_chunk = max(1, 262144 // max(1, K * D))
    is_chunked = N > N_chunk

    x_flat = x_f32.reshape(N, K, D) if pre_slotted else x_f32.reshape(N, D)
    rw_flat = rw_ext.reshape(N, K) if rw_ext is not None else None
    scale_f = float(scale)
    m_s, e_s = math.frexp(scale_f) if scale_f != 0.0 else (0.0, 0)
    w_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(w_eff, dim=None, keepdim=False)

    q_f32 = q_all_fin = exp_q = None
    if has_sq:
        q_f32 = slot_queries if slot_queries.dtype == torch.float32 else slot_queries.float()
        q_all_fin, _, _, _, exp_q = _abs_amax_bits_and_pow2_torch(q_f32, dim=None, keepdim=False)

    u_zm = u_ze = u_zok = None
    if has_z:
        z_f32 = z_eff if z_eff.dtype == torch.float32 else z_eff.float()
        u_zm, u_ze, u_zok, _, _, _ = _unit_vec_pow2_f32(z_f32, dim=-1)

    if not is_chunked:
        inj_out_flat, _, _ = _slot_injection_fwd_chunk(
            x_flat, rw_flat, q_f32, w_eff, has_any_bool, w_all_fin, q_all_fin, exp_q,
            u_zm, u_ze, u_zok, m_s, e_s, K, D, pre_slotted, has_z, add_residual, return_aux=False,
        )
        return inj_out_flat.reshape_as(x_f32)

    inj_out_flat = torch.empty_like(x_flat)
    for s in range(0, N, N_chunk):
        e = min(N, s + N_chunk)
        inj_c, _, _ = _slot_injection_fwd_chunk(
            x_flat.narrow(0, s, e - s),
            rw_flat.narrow(0, s, e - s) if rw_flat is not None else None,
            q_f32, w_eff, has_any_bool, w_all_fin, q_all_fin, exp_q,
            u_zm, u_ze, u_zok, m_s, e_s, K, D, pre_slotted, has_z, add_residual, return_aux=False,
        )
        inj_out_flat.narrow(0, s, e - s).copy_(inj_c)
    return inj_out_flat.reshape_as(x_f32)


@torch.no_grad()
def _multislot_modulate_pow2(
    x_f32: torch.Tensor,
    rw_ext: Optional[torch.Tensor],
    slot_queries: Optional[torch.Tensor],
    w_eff: torch.Tensor,
    z_eff: Optional[torch.Tensor],
    has_any_bool: torch.Tensor,
    scale: float,
    pre_slotted: bool,
    use_gate: bool,
    add_residual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused `@torch.no_grad()` `2^E`-scaled MultiSlot `modulate` computing `(x_guided, deltas, affinities)`."""
    K, D, M = w_eff.shape
    N = x_f32.shape[:-2].numel() if pre_slotted else x_f32.shape[:-1].numel()
    slots_prefix = x_f32.shape[:-1] if pre_slotted else (*x_f32.shape[:-1], K)
    aff_shape = x_f32.shape[:-1] if pre_slotted else (*x_f32.shape[:-1], K)
    if N == 0 or K == 0 or D == 0 or M == 0:
        pass_through = (K == 0 and D > 0 and N > 0) and (add_residual is not False and add_residual != 0)
        return (
            x_f32 if pass_through else torch.zeros_like(x_f32),
            torch.zeros((*slots_prefix, M), device=x_f32.device, dtype=torch.float32),
            torch.zeros(aff_shape, device=x_f32.device, dtype=torch.float32),
        )

    has_sq = slot_queries is not None and not pre_slotted
    has_z = z_eff is not None and use_gate
    N_chunk = max(1, 262144 // max(1, K * D))
    is_chunked = N > N_chunk

    x_flat = x_f32.reshape(N, K, D) if pre_slotted else x_f32.reshape(N, D)
    rw_flat = rw_ext.reshape(N, K) if rw_ext is not None else None
    scale_f = float(scale)
    m_s, e_s = math.frexp(scale_f) if scale_f != 0.0 else (0.0, 0)
    w_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(w_eff, dim=None, keepdim=False)

    q_f32 = q_all_fin = exp_q = None
    if has_sq:
        q_f32 = slot_queries if slot_queries.dtype == torch.float32 else slot_queries.float()
        q_all_fin, _, _, _, exp_q = _abs_amax_bits_and_pow2_torch(q_f32, dim=None, keepdim=False)

    u_zm = u_ze = u_zok = None
    if has_z:
        z_f32 = z_eff if z_eff.dtype == torch.float32 else z_eff.float()
        u_zm, u_ze, u_zok, _, _, _ = _unit_vec_pow2_f32(z_f32, dim=-1)

    if not is_chunked:
        inj_out_flat, deltas_flat, aff_flat = _slot_injection_fwd_chunk(
            x_flat, rw_flat, q_f32, w_eff, has_any_bool, w_all_fin, q_all_fin, exp_q,
            u_zm, u_ze, u_zok, m_s, e_s, K, D, pre_slotted, has_z, add_residual, return_aux=True,
        )
        return (
            inj_out_flat.reshape_as(x_f32),
            deltas_flat.reshape(*slots_prefix, M),
            aff_flat.reshape(aff_shape),
        )

    inj_out_flat = torch.empty_like(x_flat)
    deltas_flat = torch.empty((N, K, M), device=x_f32.device, dtype=torch.float32)
    aff_flat = torch.empty((N, K), device=x_f32.device, dtype=torch.float32)
    for s in range(0, N, N_chunk):
        e = min(N, s + N_chunk)
        inj_c, del_c, aff_c = _slot_injection_fwd_chunk(
            x_flat.narrow(0, s, e - s),
            rw_flat.narrow(0, s, e - s) if rw_flat is not None else None,
            q_f32, w_eff, has_any_bool, w_all_fin, q_all_fin, exp_q,
            u_zm, u_ze, u_zok, m_s, e_s, K, D, pre_slotted, has_z, add_residual, return_aux=True,
        )
        inj_out_flat.narrow(0, s, e - s).copy_(inj_c)
        deltas_flat.narrow(0, s, e - s).copy_(del_c)
        aff_flat.narrow(0, s, e - s).copy_(aff_c)
    return (
        inj_out_flat.reshape_as(x_f32),
        deltas_flat.reshape(*slots_prefix, M),
        aff_flat.reshape(aff_shape),
    )


@torch.no_grad()
def _householder_qr_reduced(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch Zero-Sync `2^E`-scaled reduced Householder QR (`0` `torch.linalg.*`, `0` `.item()`)."""
    return _mps_safe_qr(mat, mode="reduced")


class MultiSlotSCache(nn.Module):
    """Módulo Tensorial Multi-Slot de Memória Associativa de Gradiente O(1).

    Opera em espaço estritamente O(1) wrt T (delta_bytes == 0).
    Configuração Padrão (preset opcional L1 de 34 KB):
        num_slots = 8
        slot_dim = 32
        Memória total em float32 para o preset (8, 32):
            W_scar: [8, 32, 32] = 32 KB
            g_target: [8, 32] = 1 KB
            z_target: [8, 32] = 1 KB
            Total = 34 KB (34,816 B; outros (num_slots, slot_dim) também são O(1) wrt T)
    """

    def __init__(
        self,
        slot_dim: int = 32,
        num_slots: int = 8,
        scale: float = 0.20,
        resonance_beta: float = 0.25,
        base_decay: float = 0.995,
        use_delta_rule: bool = True,
        multi_scale_decay: bool = True,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.num_slots = int(num_slots)
        self.scale = float(scale)
        self.resonance_beta = float(resonance_beta)
        self.use_delta_rule = bool(use_delta_rule)

        # 1. Buffers Estritamente O(1) no L1 Cache
        self.register_buffer(
            "W_scar",
            torch.zeros(self.num_slots, self.slot_dim, self.slot_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "g_target",
            torch.zeros(self.num_slots, self.slot_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "z_target",
            torch.zeros(self.num_slots, self.slot_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "scars_count",
            torch.zeros(self.num_slots, dtype=torch.long),
        )

        # 2. Decaimento Temporal Heterogêneo Multi-Escala (Pilar 4)
        if multi_scale_decay:
            # Escalonamento geométrico de curto prazo (0.50) a quase permanente (0.9999)
            decays = torch.as_tensor(
                (
                    0.5000,  # Slot 0: Sintaxe imediata / últimos 3-5 tokens
                    0.7500,  # Slot 1: Frase curta
                    0.9000,  # Slot 2: Oração
                    0.9500,  # Slot 3: Parágrafo
                    0.9800,  # Slot 4: Seção
                    0.9950,  # Slot 5: Contexto local
                    0.9990,  # Slot 6: Contexto global
                    0.9999,  # Slot 7: Meta da conversa / Persona / System Prompt
                )[: self.num_slots],
                dtype=torch.float32,
            )
            # Se num_slots != 8, interpola logaritmicamente
            if self.num_slots != 8:
                decays = torch.exp(
                    torch.linspace(math.log(0.5), math.log(0.9999), self.num_slots)
                )
        else:
            decays = torch.full((self.num_slots,), float(base_decay), dtype=torch.float32)

        self.register_buffer("decay_rates", decays)

        # 3. Consultas de Roteamento Competitivo (Pilar 3)
        # Inicializadas por quadro harmônico ortonormal determinístico (0 Gaussianas, 0 sync)
        if self.slot_dim > 0:
            seed_r = 131071 + self.num_slots * 997 + self.slot_dim * 313
            phi_g = (1.0 + math.sqrt(5.0)) * 0.5
            c_i = torch.arange(self.slot_dim, dtype=torch.float32).unsqueeze(0)
            dn = float(max(2, self.slot_dim))
            chunks_r = []
            for k_blk in range((self.num_slots + self.slot_dim - 1) // self.slot_dim):
                r_cnt = min(self.slot_dim, self.num_slots - k_blk * self.slot_dim)
                s_k = seed_r * 31 + k_blk + 1
                r_i = torch.arange(r_cnt, dtype=torch.float32).unsqueeze(1)
                m_ch = float((s_k * 7 + 1) % max(3, self.slot_dim - 1)) + 0.3819660113 * float((s_k * 13 + 3) % 17 + 1)
                ang = (2.0 * math.pi / dn) * ((r_i + 0.5) * (c_i + 0.5) + m_ch * ((c_i + 0.5) ** 2) / dn)
                ph = ((r_i + 1.0) * phi_g + float(s_k) * 0.7548776662) * (2.0 * math.pi)
                w_r = torch.cos(ang + ph) + torch.sin(ang - ph)
                q_r, r_mat = _householder_qr_reduced(w_r.T)
                d_sgn = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
                chunks_r.append((q_r * d_sgn.unsqueeze(0)).T.contiguous())
            if chunks_r:
                router_init = _safe_l2_normalize(torch.cat(chunks_r, dim=0), dim=-1, eps=1e-8)
            else:
                router_init = torch.zeros((0, self.slot_dim), dtype=torch.float32)
        else:
            router_init = torch.zeros((self.num_slots, 0), dtype=torch.float32)
        self.register_buffer("slot_queries", router_init)

    @property
    def memory_bytes(self) -> int:
        """Retorna o consumo estrito de bytes na memória RAM."""
        w_bytes = self.W_scar.numel() * 4
        g_bytes = self.g_target.numel() * 4
        z_bytes = self.z_target.numel() * 4
        return int(w_bytes + g_bytes + z_bytes)

    def reset_scars(self) -> None:
        """Limpa todos os buffers tensoriais para reinício Tabula Rasa."""
        with torch.no_grad():
            self.W_scar.zero_()
            self.g_target.zero_()
            self.z_target.zero_()
            self.scars_count.zero_()

    @torch.no_grad()
    def _route_weights_f32(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_slots == 0:
            return torch.zeros((*x.shape[:-1], 0), device=x.device, dtype=torch.float32)
        if self.slot_dim == 0:
            return torch.full(
                (*x.shape[:-1], self.num_slots),
                1.0 / float(self.num_slots),
                device=x.device,
                dtype=torch.float32,
            )
        x_f32 = x if x.dtype == torch.float32 else x.float()
        q_f32 = self.slot_queries if self.slot_queries.dtype == torch.float32 else self.slot_queries.float()
        logits = _router_logits_pow2(x_f32, q_f32, 1.0 / math.sqrt(self.slot_dim))
        return _tsallis15_spherical_cap_no_ftz(logits, dim=-1)

    @torch.no_grad()
    def route_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Roteamento Competitivo por Slot (Pilar 3).

        Args:
            x: Tensor de entrada [..., slot_dim] (ex: [B, D] ou [B, T, D]).

        Returns:
            (routing_weights, projected_slots):
                routing_weights: Afinidade softmax [..., num_slots].
                projected_slots: Entrada replicada/projetada por slot [..., num_slots, slot_dim].
        """
        if self.num_slots == 0:
            weights = torch.zeros((*x.shape[:-1], 0), device=x.device, dtype=x.dtype)
            slots = torch.zeros((*x.shape[:-1], 0, self.slot_dim), device=x.device, dtype=x.dtype)
            return weights, slots
        # score_k = (x · q_k) / sqrt(D) com proteção 2^E anti-Inf-NaN no softmax
        weights = self._route_weights_f32(x).to(dtype=x.dtype)

        # Repete x para os slots: [..., K, D]
        if x.dim() == 2:
            slots = x.unsqueeze(1).repeat(1, self.num_slots, 1)
        elif x.dim() == 3:
            slots = x.unsqueeze(2).repeat(1, 1, self.num_slots, 1)
        else:
            slots = x.unsqueeze(-2).repeat(*([1] * (x.dim() - 1)), self.num_slots, 1)

        return weights, slots

    @torch.no_grad()
    def modulate(
        self,
        x: torch.Tensor,
        routing_weights: Optional[torch.Tensor] = None,
        pre_slotted: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Leitura e Modulação Recorrente O(1) em < 5 µs (Pilar 1 e 5).

        Args:
            x: Entrada [..., slot_dim] (1D–4D+) quando `pre_slotted=False`, ou
               [..., num_slots, slot_dim] quando `pre_slotted=True`.
            routing_weights: Pesos opcionais de despacho [..., num_slots].
            pre_slotted: Se True, trata `x` como já distribuído em slots
                         `[..., num_slots, slot_dim]` e preserva o eixo de slots na saída.

        Returns:
            (x_guided, deltas, affinities):
                x_guided: Saída modulada com Fast-Weights.
                deltas: Deltas injetados por slot.
                affinities: Similaridades de cosseno com centróides z_target.
        """
        has_any_bool = self.scars_count.sum() > 0

        if not pre_slotted:
            if x.dim() < 1 or x.shape[-1] != self.slot_dim:
                raise ValueError(
                    f"Esperado tensor [..., {self.slot_dim}] com dim >= 1, recebido shape {tuple(x.shape)}"
                )
            if self.num_slots == 0 or self.slot_dim == 0:
                return (
                    x.detach(),
                    torch.zeros((*x.shape[:-1], self.num_slots, self.slot_dim), device=x.device, dtype=x.dtype),
                    torch.zeros((*x.shape[:-1], self.num_slots), device=x.device, dtype=x.dtype),
                )
            if routing_weights is None:
                rw_ext: Optional[torch.Tensor] = None
                slot_queries_in: Optional[torch.Tensor] = self.slot_queries
            else:
                expected_rw_shape = (*x.shape[:-1], self.num_slots)
                if (
                    routing_weights.shape != expected_rw_shape
                    and routing_weights.dim() == 2
                    and x.dim() >= 3
                    and routing_weights.shape[0] == x.shape[0]
                    and routing_weights.shape[1] == self.num_slots
                ):
                    routing_weights = routing_weights.view(
                        x.shape[0], *([1] * (x.dim() - 2)), self.num_slots
                    ).expand(expected_rw_shape)
                rw_ext = routing_weights if routing_weights.dtype == torch.float32 else routing_weights.float()
                slot_queries_in = None
        else:
            if x.dim() < 2 or x.shape[-2:] != (self.num_slots, self.slot_dim):
                raise ValueError(
                    f"Esperado tensor pre-slotted [..., {self.num_slots}, {self.slot_dim}], recebido shape {tuple(x.shape)}"
                )
            if self.num_slots == 0 or self.slot_dim == 0:
                return (
                    x.detach(),
                    torch.zeros_like(x),
                    torch.zeros((*x.shape[:-2], self.num_slots), device=x.device, dtype=x.dtype),
                )
            if routing_weights is None:
                rw_ext = None
            else:
                expected_rw_shape = (*x.shape[:-2], self.num_slots)
                if (
                    routing_weights.shape != expected_rw_shape
                    and routing_weights.dim() == 2
                    and x.dim() >= 4
                    and routing_weights.shape[0] == x.shape[0]
                    and routing_weights.shape[1] == self.num_slots
                ):
                    routing_weights = routing_weights.view(
                        x.shape[0], *([1] * (x.dim() - 3)), self.num_slots
                    ).expand(expected_rw_shape)
                rw_ext = routing_weights if routing_weights.dtype == torch.float32 else routing_weights.float()
            slot_queries_in = None

        x_f32 = x if x.dtype == torch.float32 else x.float()
        w_eff = self.W_scar if self.W_scar.dtype == torch.float32 else self.W_scar.float()
        z_eff = self.z_target if self.z_target.dtype == torch.float32 else self.z_target.float()
        x_guided_f32, deltas_f32, affinities_f32 = _multislot_modulate_pow2(
            x_f32, rw_ext, slot_queries_in, w_eff, z_eff, has_any_bool, self.scale, pre_slotted, True, True
        )
        x_guided = x_guided_f32 if x.dtype == torch.float32 else x_guided_f32.to(dtype=x.dtype)
        deltas = deltas_f32 if x.dtype == torch.float32 else deltas_f32.to(dtype=x.dtype)
        affinities = affinities_f32 if x.dtype == torch.float32 else affinities_f32.to(dtype=x.dtype)

        return x_guided, deltas, affinities

    def record_gradient_scar(
        self,
        slots: torch.Tensor,
        grad_slots: torch.Tensor,
        surprise: Union[float, torch.Tensor] = 1.0,
        learning_rate: float = 1.0,
        orthogonal_projection: bool = True,
    ) -> None:
        """Gravação vetorizada de Cicatriz de Gradiente com PCGrad Local por Slot (Pilar 1 e 2).

        Args:
            slots: Ativações por slot [..., num_slots, slot_dim].
            grad_slots: Gradientes de vitória por slot [..., num_slots, slot_dim].
            surprise: Surpresa temporal escalar (Shannon + Bellman).
            learning_rate: Taxa de aprendizado para a regra delta.
            orthogonal_projection: Se True, aplica PCGrad local em cada slot.
        """
        if self.num_slots == 0 or slots.numel() == 0 or grad_slots.numel() == 0:
            return
        is_surp_tensor = isinstance(surprise, torch.Tensor)
        if not is_surp_tensor:
            surp_f = float(surprise)
            if not math.isfinite(surp_f) or surp_f <= 1e-6:
                return

        with torch.no_grad():
            s_in = slots.reshape(-1, self.num_slots, self.slot_dim)
            g_in = grad_slots.reshape(-1, self.num_slots, self.slot_dim)
            n_seq = s_in.shape[0]
            n_chunk = max(1, 32768 // max(1, self.num_slots * self.slot_dim))
            if n_seq > n_chunk:
                dev = self.W_scar.device
                s_all_fin = torch.ones((1, self.num_slots, 1), device=dev, dtype=torch.bool)
                g_all_fin = torch.ones((1, self.num_slots, 1), device=dev, dtype=torch.bool)
                for s in range(0, n_seq, n_chunk):
                    e = min(n_seq, s + n_chunk)
                    s_all_fin = s_all_fin & torch.isfinite(s_in.narrow(0, s, e - s)).all(dim=(0, 2), keepdim=True)
                    g_all_fin = g_all_fin & torch.isfinite(g_in.narrow(0, s, e - s)).all(dim=(0, 2), keepdim=True)
            else:
                s_all_fin = torch.isfinite(s_in).all(dim=(0, 2), keepdim=True)
                g_all_fin = torch.isfinite(g_in).all(dim=(0, 2), keepdim=True)
            sm, se, sok = _sum_pow2_no_ftz_raw(s_in, dim=0, ok_mask=s_all_fin.squeeze(0), n_bands=12, band_width=50)
            gm, ge, gok = _sum_pow2_no_ftz_raw(g_in, dim=0, ok_mask=g_all_fin.squeeze(0), n_bands=12, band_width=50)
            us_m, us_e, us_ok, _, _, _ = _unit_vec_pow2_f32(sm, dim=-1, exp_offset=se, ok_mask=sok)
            ug_m, ug_e, ug_ok, _, _, _ = _unit_vec_pow2_f32(gm, dim=-1, exp_offset=ge, ok_mask=gok)
            norm_s = torch.where(us_ok, _ldexp_no_ftz_mps(us_m, us_e), torch.zeros_like(us_m))
            norm_g = torch.where(ug_ok, _ldexp_no_ftz_mps(ug_m, ug_e), torch.zeros_like(ug_m))

            g_tgt_f32 = self.g_target if self.g_target.dtype == torch.float32 else self.g_target.float()
            z_tgt_f32 = self.z_target if self.z_target.dtype == torch.float32 else self.z_target.float()
            w_buf_f32 = self.W_scar if self.W_scar.dtype == torch.float32 else self.W_scar.float()

            # PCGrad Cirúrgico por Slot (Pilar 1)
            if orthogonal_projection:
                norm_g = project_conflicting_gradients_per_slot(norm_g, g_tgt_f32)

            # Fator de surpresa adaptativo vetorizado (0 Python loops, 0 .item(), NaN/Inf-proof)
            slot_fin = (s_all_fin & g_all_fin).view(self.num_slots)
            if is_surp_tensor:
                raw_surp = surprise.detach().to(device=self.W_scar.device, dtype=torch.float32).reshape(())
                is_fin_surp = torch.isfinite(raw_surp)
                surp_t = torch.where(is_fin_surp, raw_surp, torch.zeros_like(raw_surp))
                active_bool = (is_fin_surp & (surp_t > 1e-6)) & slot_fin
                active_surp = active_bool.to(dtype=torch.float32)
                surp_factor: Union[float, torch.Tensor] = surp_t.clamp(0.05, 5.0) / 2.5
                eta_base: Union[float, torch.Tensor] = 0.05 * surp_factor
                eta_rest: Union[float, torch.Tensor] = eta_base.clamp(max=0.10)
            else:
                active_bool = slot_fin
                active_surp = active_bool.to(dtype=torch.float32)
                surp_factor = min(max(float(surprise), 0.05), 5.0) / 2.5
                eta_base = 0.05 * surp_factor
                eta_rest = min(0.10, eta_base)
            inc_count = active_bool.to(dtype=torch.long)

            is_first_mask = self.scars_count == 0
            is_first_f = is_first_mask.to(dtype=torch.float32)
            eta_vec = (is_first_f + (1.0 - is_first_f) * eta_rest) * active_surp
            decay_vec = (1.0 - is_first_f) * self.decay_rates.to(dtype=torch.float32)
            eff_decay_vec = active_surp * decay_vec + (1.0 - active_surp)

            dW_hebb = torch.bmm(norm_g.unsqueeze(-1), norm_s.unsqueeze(1)) * eta_vec.view(-1, 1, 1)
            if self.use_delta_rule:
                dW_delta, _ = delta_rule_update(
                    w_buf_f32,
                    keys=norm_s,
                    values=norm_g,
                    learning_rate=learning_rate,
                )
                dW_delta = dW_delta * eta_vec.view(-1, 1, 1)
                dW = torch.where(is_first_mask.view(-1, 1, 1), dW_hebb, dW_delta)
            else:
                dW = dW_hebb

            w_cand = (w_buf_f32 * eff_decay_vec.view(-1, 1, 1) + dW).to(dtype=self.W_scar.dtype)
            g_cand = (g_tgt_f32 * eff_decay_vec.view(-1, 1) + norm_g * eta_vec.view(-1, 1)).to(
                dtype=self.g_target.dtype
            )
            z_cand = (z_tgt_f32 * eff_decay_vec.view(-1, 1) + norm_s * eta_vec.view(-1, 1)).to(
                dtype=self.z_target.dtype
            )
            self.W_scar.copy_(torch.where(active_bool.view(-1, 1, 1), w_cand, self.W_scar))
            self.g_target.copy_(torch.where(active_bool.view(-1, 1), g_cand, self.g_target))
            self.z_target.copy_(torch.where(active_bool.view(-1, 1), z_cand, self.z_target))
            self.scars_count.add_(inc_count)

    def write_key_value(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        slot_index: Optional[int] = None,
        learning_rate: float = 1.0,
    ) -> torch.Tensor:
        """Grava diretamente pares Chave-Valor via Regra Delta com Sobrescrita Exata (Pilar 2).

        Garante que fatos antigos sejam apagados sem alucinações ou fantasmas aditivos.

        Args:
            keys: Chaves de consulta [slot_dim] ou [num_slots, slot_dim].
            values: Valores esperados [slot_dim] ou [num_slots, slot_dim].
            slot_index: Se fornecido, grava apenas no slot especificado.
            learning_rate: 1.0 garante convergência imediata para o novo valor.

        Returns:
            O erro residual antes da sobrescrita.
        """
        with torch.no_grad():
            if self.num_slots == 0:
                if slot_index is not None:
                    return torch.zeros_like(values, device=self.W_scar.device, dtype=self.W_scar.dtype)
                return torch.zeros((0, self.slot_dim), device=self.W_scar.device, dtype=self.W_scar.dtype)
            keys_in = keys.float()
            values_in = values.float()
            lr_ok = math.isfinite(float(learning_rate))
            if slot_index is not None:
                k = int(slot_index)
                is_fin = (
                    (torch.isfinite(keys_in).all() & torch.isfinite(values_in).all())
                    if lr_ok
                    else torch.zeros((), dtype=torch.bool, device=self.W_scar.device)
                )
                k_safe = torch.where(is_fin, keys_in, torch.zeros_like(keys_in))
                v_safe = torch.where(is_fin, values_in, torch.zeros_like(values_in))
                keys_k = _safe_l2_normalize(k_safe, dim=-1)
                w_buf_k = self.W_scar[k] if self.W_scar.dtype == torch.float32 else self.W_scar[k].float()
                dec_k = self.decay_rates[k].to(dtype=torch.float32)
                w_dec = w_buf_k * dec_k
                dW, err = delta_rule_update(
                    w_dec,
                    keys=keys_k,
                    values=v_safe,
                    learning_rate=learning_rate if lr_ok else 0.0,
                )
                w_cand = w_dec + dW
                w_cand_typed = w_cand.to(dtype=self.W_scar.dtype)
                ok_commit = is_fin & torch.isfinite(w_cand_typed).all()
                self.W_scar[k].copy_(torch.where(ok_commit, w_cand_typed, self.W_scar[k]))
                self.scars_count[k].add_(ok_commit.to(dtype=torch.long))
                self.z_target[k].copy_(torch.where(ok_commit, keys_k.to(dtype=self.z_target.dtype), self.z_target[k]))
                return torch.where(ok_commit, err, torch.zeros_like(err)).to(dtype=self.W_scar.dtype)
            else:
                if keys_in.dim() == 1:
                    keys_in = keys_in.unsqueeze(0).repeat(self.num_slots, 1)
                if values_in.dim() == 1:
                    values_in = values_in.unsqueeze(0).repeat(self.num_slots, 1)

                if lr_ok:
                    slot_fin = torch.isfinite(keys_in).all(dim=-1) & torch.isfinite(values_in).all(dim=-1)
                else:
                    slot_fin = torch.zeros((self.num_slots,), dtype=torch.bool, device=self.W_scar.device)
                k_safe = torch.where(slot_fin.unsqueeze(-1), keys_in, torch.zeros_like(keys_in))
                v_safe = torch.where(slot_fin.unsqueeze(-1), values_in, torch.zeros_like(values_in))
                norm_k = _safe_l2_normalize(k_safe, dim=-1)
                decays = self.decay_rates.to(dtype=torch.float32).view(self.num_slots, 1, 1)
                w_buf = self.W_scar if self.W_scar.dtype == torch.float32 else self.W_scar.float()
                w_dec = w_buf * decays
                dW, err = delta_rule_update(
                    w_dec,
                    keys=norm_k,
                    values=v_safe,
                    learning_rate=learning_rate if lr_ok else 0.0,
                )
                w_cand = w_dec + dW
                w_cand_typed = w_cand.to(dtype=self.W_scar.dtype)
                ok_commit = slot_fin & torch.isfinite(w_cand_typed).all(dim=(-2, -1))
                self.W_scar.copy_(torch.where(ok_commit.view(-1, 1, 1), w_cand_typed, self.W_scar))
                self.scars_count.add_(ok_commit.to(dtype=torch.long))
                self.z_target.copy_(torch.where(ok_commit.unsqueeze(-1), norm_k.to(dtype=self.z_target.dtype), self.z_target))
                return torch.where(ok_commit.unsqueeze(-1), err, torch.zeros_like(err)).to(dtype=self.W_scar.dtype)

    def write_chunk_key_value(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        slot_index: Optional[int] = None,
        decay: Optional[Union[float, torch.Tensor]] = None,
        learning_rate: float = 1.0,
    ) -> torch.Tensor:
        """Atualização vetorizada em bloco de pares Chave-Valor via Chunked Delta Rule.

        Elimina 100% de laços for sequenciais token a token, executando a atualização do bloco
        em um único solver triangular batched acelerado em GPU/BLAS.

        Args:
            keys: Chaves de consulta do bloco [..., num_tokens, slot_dim].
            values: Valores alvo do bloco [..., num_tokens, slot_dim].
            slot_index: Slot específico para gravação (ou None para slots broadcast).
            decay: Fator de decaimento temporal por passo.
            learning_rate: Taxa de aprendizado da Regra Delta (padrão: 1.0).

        Returns:
            Erros residuais do bloco [..., num_tokens, slot_dim].
        """
        with torch.no_grad():
            T = keys.shape[-2]
            D = keys.shape[-1]
            if self.num_slots == 0 or len(self.W_scar) == 0:
                return torch.zeros((0, T, D), device=self.W_scar.device, dtype=self.W_scar.dtype)
            if keys.numel() == 0 or values.numel() == 0:
                if slot_index is not None:
                    k = int(slot_index)
                    if k < 0 or k >= self.num_slots:
                        raise IndexError(f"slot_index={k} fora do intervalo [0, {self.num_slots})")
                    return torch.zeros((T, D), device=self.W_scar.device, dtype=self.W_scar.dtype)
                return torch.zeros((self.num_slots, T, D), device=self.W_scar.device, dtype=self.W_scar.dtype)

            k_in = keys.float()
            v_in = values.float()
            lr_ok = math.isfinite(float(learning_rate))
            dec_ok = (
                torch.isfinite(decay).all()
                if isinstance(decay, torch.Tensor)
                else (True if decay is None else math.isfinite(float(decay)))
            )
            in_fin = (torch.isfinite(k_in).all() & torch.isfinite(v_in).all() & dec_ok) if lr_ok else torch.zeros((), dtype=torch.bool, device=self.W_scar.device)
            k_in = torch.where(in_fin, k_in, torch.zeros_like(k_in))
            v_in = torch.where(in_fin, v_in, torch.zeros_like(v_in))
            if k_in.dim() > 2:
                k_resh = k_in.reshape(-1, T, D)
                v_resh = v_in.reshape(-1, T, D)
                _, k_pos_fin, _, inv_k, ek = _abs_amax_bits_and_pow2_torch(k_resh, dim=(0, 2), keepdim=True)
                k_sc = torch.where(k_pos_fin, _scale_no_ftz_mps(k_resh, inv_k, ek), torch.zeros_like(k_resh))
                k_in = k_sc.mean(dim=0)

                _, v_pos_fin, _, inv_v, ev = _abs_amax_bits_and_pow2_torch(v_resh, dim=(0, 2), keepdim=True)
                v_sc = torch.where(v_pos_fin, _scale_no_ftz_mps(v_resh, inv_v, ev), torch.zeros_like(v_resh))
                v_mean_sc = v_sc.mean(dim=0)
                v_in = torch.where(
                    v_pos_fin.squeeze(0),
                    _ldexp_no_ftz_mps(v_mean_sc, ev.squeeze(0)).clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32),
                    torch.zeros_like(v_mean_sc),
                )
            k_in = _safe_l2_normalize(k_in, dim=-1)

            if slot_index is not None:
                k = int(slot_index)
                if k < 0 or k >= self.num_slots:
                    raise IndexError(f"slot_index={k} fora do intervalo [0, {self.num_slots})")
                dec: Union[float, torch.Tensor] = self.decay_rates[k].to(dtype=torch.float32) if decay is None else decay
                W_slot = self.W_scar[k] if self.W_scar.dtype == torch.float32 else self.W_scar[k].float()
                W_new, err = chunked_delta_rule_update(
                    W_slot, k_in, v_in, decay=dec, learning_rate=learning_rate if lr_ok else 0.0
                )
                w_cand_typed = W_new.to(dtype=self.W_scar.dtype)
                ok_commit = in_fin & torch.isfinite(w_cand_typed).all()
                self.W_scar[k].copy_(torch.where(ok_commit, w_cand_typed, self.W_scar[k]))
                self.scars_count[k].add_(ok_commit.to(dtype=torch.long) * T)
                return torch.where(ok_commit, err, torch.zeros_like(err)).to(dtype=self.W_scar.dtype)
            else:
                errs = []
                for k in range(self.num_slots):
                    dec_k: Union[float, torch.Tensor] = self.decay_rates[k].to(dtype=torch.float32) if decay is None else decay
                    W_slot_k = self.W_scar[k] if self.W_scar.dtype == torch.float32 else self.W_scar[k].float()
                    W_new_k, err_k = chunked_delta_rule_update(
                        W_slot_k, k_in, v_in, decay=dec_k, learning_rate=learning_rate if lr_ok else 0.0
                    )
                    w_cand_k = W_new_k.to(dtype=self.W_scar.dtype)
                    ok_k = in_fin & torch.isfinite(w_cand_k).all()
                    self.W_scar[k].copy_(torch.where(ok_k, w_cand_k, self.W_scar[k]))
                    self.scars_count[k].add_(ok_k.to(dtype=torch.long) * T)
                    errs.append(torch.where(ok_k, err_k, torch.zeros_like(err_k)).to(dtype=self.W_scar.dtype))
                return torch.stack(errs, dim=0)

    @torch.no_grad()
    def read(self, q: torch.Tensor) -> torch.Tensor:
        """Leitura associativa pura Multi-Head Linear Attention (sem gating amortecedor).

        Args:
            q: Vetor de consulta [..., slot_dim].

        Returns:
            Vetor recuperado da memória associativa [..., slot_dim].
        """
        if self.num_slots == 0 or self.slot_dim == 0:
            return torch.zeros_like(q)
        has_any_bool = self.scars_count.sum() > 0
        q_f32 = q if q.dtype == torch.float32 else q.float()
        w_eff = self.W_scar if self.W_scar.dtype == torch.float32 else self.W_scar.float()
        retrieved_f32 = _slot_injection_pow2(
            q_f32, None, self.slot_queries, w_eff, None, has_any_bool, 1.0, False, False
        )
        retrieved = retrieved_f32 if q.dtype == torch.float32 else retrieved_f32.to(dtype=q.dtype)
        return torch.where(has_any_bool, retrieved, torch.zeros_like(q))

    def read_key(
        self,
        key: torch.Tensor,
        slot_index: Optional[int] = None,
    ) -> torch.Tensor:
        """Alias de recuperação para consultas individuais."""
        with torch.no_grad():
            if self.num_slots == 0 or self.slot_dim == 0:
                return torch.zeros_like(key)
            if slot_index is not None:
                k_f32 = key if key.dtype == torch.float32 else key.float()
                norm_k_f32 = _safe_l2_normalize(k_f32, dim=-1)
                k_flat = norm_k_f32.reshape(-1, self.slot_dim)
                if k_flat.shape[0] == 0:
                    return torch.zeros_like(key)
                w_raw = self.W_scar[int(slot_index)]
                w_slot = w_raw if w_raw.dtype == torch.float32 else w_raw.float()
                k_fin = torch.isfinite(k_flat).all(dim=-1, keepdim=True)
                w_fin = torch.isfinite(w_slot).all()
                om, oe, ook = _matmul_k_multiband(
                    k_flat, None, k_fin, w_slot.t(), b_ok=w_fin, n_bands_a=6, n_bands_b=6
                )
                out_f32 = torch.where(ook, _ldexp_no_ftz_mps(om, oe), torch.zeros_like(om)).reshape(norm_k_f32.shape)
                return out_f32 if key.dtype == torch.float32 else out_f32.to(dtype=key.dtype)
            k_in = key.unsqueeze(0) if key.dim() == 1 else key
            norm_k = _safe_l2_normalize(k_in, dim=-1)
            out = self.read(norm_k)
            return out.squeeze(0) if key.dim() == 1 else out
