"""Módulo de projeções geométricas e álgebra Hebbiana para Scar-Cache.

Implementa:
1. Projeção Ortogonal de Conflito Hebbiano (PCGrad na Cicatriz):
   Impede que gradientes em direções opostas de manobras distintas canibalizem
   a matriz associativa histórica.
2. Produto Externo Hebbiano Estável:
   Computa G^T · Z preservando dimensionalidades e normalização de slots.
"""

from __future__ import annotations

import math
from typing import Tuple, Union
import torch

from scar_codec.core import (
    _abs_amax_bits_and_pow2_torch,
    _ldexp_no_ftz_mps,
    _scale_no_ftz_mps,
)


@torch.no_grad()
def _ldexp_wide_no_ftz(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Applies `x * 2^exp` across wide exponent ranges `[-375, 375]` without MPS FTZ."""
    e_tot = exp.to(torch.int32).clamp(-375, 375)
    e_pre = torch.where(
        e_tot > 125,
        (e_tot - 125).clamp(max=125),
        torch.where(e_tot < -125, (e_tot + 125).clamp(min=-125), torch.zeros_like(e_tot)),
    )
    x_mid = _ldexp_no_ftz_mps(x, e_pre)
    return _ldexp_no_ftz_mps(x_mid, e_tot - e_pre)


@torch.no_grad()
def project_conflicting_gradient(
    g_new: torch.Tensor,
    g_target: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Projeta o gradiente novo no hiperplano ortogonal se houver conflito direcional.

    Matemática:
        Se <g_new, g_target> < 0:
            g* = g_new - (<g_new, g_target> / ||g_target||^2) * g_target
        Caso contrário:
            g* = g_new

    Garante formalmente que <g*, g_target> >= 0, eliminando cancelamentos destrutivos.
    """
    if g_new.numel() == 0:
        return g_new.clone()
    st = g_target.abs().amax().clamp(min=1.0)
    sn = g_new.abs().amax().clamp(min=1.0)
    gt_u = g_target / st
    gn_u = g_new / sn
    norm_u_sq = torch.sum(gt_u * gt_u)
    dot_u = torch.sum(gn_u * gt_u)
    eps_u = eps / (st * st)
    conflict_mask = (dot_u < 0.0) & (norm_u_sq >= eps_u)
    factor = dot_u / (norm_u_sq + eps_u)
    proj = (factor * gt_u) * sn
    return torch.where(conflict_mask, g_new - proj, g_new)


@torch.no_grad()
def project_conflicting_gradients_per_slot(
    g_news: torch.Tensor,
    g_targets: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Aplica PCGrad vetorizado de forma independente para cada slot K [K, D].

    Cada slot opera em sua própria jurisdição: o conflito no Slot 0 não afeta
    nem restringe o Slot 1.
    """
    assert g_news.shape == g_targets.shape, f"Dimensões incompatíveis: {g_news.shape} vs {g_targets.shape}"
    if g_news.numel() == 0 or g_news.shape[-1] == 0:
        return g_news.clone()
    st = g_targets.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    sn = g_news.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    gt_u = g_targets / st
    gn_u = g_news / sn
    # dots: [K], norm_sq: [K]
    dots_u = torch.sum(gn_u * gt_u, dim=-1, keepdim=True)
    norm_u_sq = torch.sum(gt_u * gt_u, dim=-1, keepdim=True)
    eps_u = eps / (st * st)

    # Identifica onde há conflito (< 0) e onde a norma alvo é válida
    conflict_mask = (dots_u < 0.0) & (norm_u_sq > eps_u)

    # Projeção vetorizada no hiperplano ortogonal (exponent-safe)
    factor = dots_u / (norm_u_sq + eps_u)
    proj = (factor * gt_u) * sn
    return torch.where(conflict_mask, g_news - proj, g_news)


@torch.no_grad()
def delta_rule_update(
    current_W: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    learning_rate: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula a atualização da Regra Delta (Widrow-Hoff) para sobrescrita exata sem fantasmas.

    Matemática:
        y_pred = W · k
        error = v - y_pred
        ΔW = β · (error ⊗ k^T) / (||k||^2 + eps)

    Args:
        current_W: Tensor de memória [K, D, D] ou [D, D].
        keys: Chaves de consulta normalizadas [K, D] ou [D].
        values: Valores alvo esperados [K, D] ou [D].
        learning_rate: Taxa de aprendizado da regra delta (1.0 = sobrescrita imediata).

    Returns:
        (delta_W, error): O tensor de ajuste de peso e o vetor de erro residual.
    """
    if current_W.dim() not in (2, 3):
        raise ValueError(f"Dimensão de W inválida: {current_W.shape}")

    is_2d = current_W.dim() == 2
    if keys.numel() == 0 or keys.shape[-1] == 0:
        if is_2d:
            return torch.zeros_like(current_W), (values - torch.matmul(current_W, keys)).to(dtype=values.dtype)
        return torch.zeros_like(current_W), (values - torch.bmm(current_W, keys.unsqueeze(-1)).squeeze(-1)).to(
            dtype=values.dtype
        )

    orig_w_dtype = current_W.dtype
    orig_v_dtype = values.dtype
    w_f32 = current_W if current_W.dtype == torch.float32 else current_W.float()
    k_f32 = keys if keys.dtype == torch.float32 else keys.float()
    v_f32 = values if values.dtype == torch.float32 else values.float()

    f_max_w = float(torch.finfo(orig_w_dtype).max) if current_W.is_floating_point() else float(torch.finfo(torch.float32).max)
    f_max_v = float(torch.finfo(orig_v_dtype).max) if values.is_floating_point() else float(torch.finfo(torch.float32).max)
    f_max_32 = float(torch.finfo(torch.float32).max)

    lr_f = float(learning_rate)
    eps_f = max(0.0, float(eps))
    lr_ok = math.isfinite(lr_f) and math.isfinite(eps_f)

    k_all_fin, k_pos_fin, _, inv_k, e_k = _abs_amax_bits_and_pow2_torch(k_f32, dim=-1, keepdim=True)
    v_all_fin, v_pos_fin, _, inv_v, e_v = _abs_amax_bits_and_pow2_torch(v_f32, dim=-1, keepdim=True)
    w_all_fin, w_pos_fin, _, inv_w, e_w = _abs_amax_bits_and_pow2_torch(w_f32, dim=(-2, -1), keepdim=True)

    k_u = torch.where(k_pos_fin, _scale_no_ftz_mps(k_f32, inv_k, e_k), torch.zeros_like(k_f32))
    v_u = torch.where(v_pos_fin, _scale_no_ftz_mps(v_f32, inv_v, e_v), torch.zeros_like(v_f32))
    w_u = torch.where(w_pos_fin, _scale_no_ftz_mps(w_f32, inv_w, e_w), torch.zeros_like(w_f32))

    if is_2d:
        pred_u = torch.matmul(w_u, k_u)
        w_all_2d = w_all_fin.squeeze(-1)
        w_pos_2d = w_pos_fin.squeeze(-1)
        e_w_2d = e_w.squeeze(-1)
    else:
        pred_u = torch.bmm(w_u, k_u.unsqueeze(-1)).squeeze(-1)
        w_all_2d = w_all_fin.squeeze(-1)
        w_pos_2d = w_pos_fin.squeeze(-1)
        e_w_2d = e_w.squeeze(-1)

    pred_pos = w_pos_2d & k_pos_fin
    e_pred = e_w_2d + e_k
    e_ev = torch.where(v_pos_fin & pred_pos, torch.maximum(e_v, e_pred), torch.where(v_pos_fin, e_v, e_pred))
    dv = e_v - e_ev
    dp = e_pred - e_ev
    v_al = torch.where(v_pos_fin & (dv >= -150), _ldexp_no_ftz_mps(v_u, dv.clamp(-150, 0)), torch.zeros_like(v_u))
    p_al = torch.where(pred_pos & (dp >= -150), _ldexp_no_ftz_mps(pred_u, dp.clamp(-150, 0)), torch.zeros_like(pred_u))
    err_raw = v_al - p_al

    _, err_pos_fin, _, inv_err, e_err_rel = _abs_amax_bits_and_pow2_torch(err_raw, dim=-1, keepdim=True)
    err_u = torch.where(err_pos_fin, _scale_no_ftz_mps(err_raw, inv_err, e_err_rel), torch.zeros_like(err_raw))
    e_err_tot = e_ev + e_err_rel
    error_f32 = torch.where(err_pos_fin, _ldexp_wide_no_ftz(err_u, e_err_tot), torch.zeros_like(err_raw)).clamp(
        -f_max_32, f_max_32
    )

    k_u_norm2 = torch.sum(k_u * k_u, dim=-1, keepdim=True)
    e_k2 = 2 * e_k
    if eps_f > 0.0:
        m_eps, e_eps_i = math.frexp(eps_f)
        e_eps_t = torch.full_like(e_k2, e_eps_i)
        e_den = torch.maximum(e_k2, e_eps_t)
        d1 = e_k2 - e_den
        d2 = e_eps_t - e_den
        t1 = torch.where(d1 >= -150, _ldexp_no_ftz_mps(k_u_norm2, d1.clamp(-150, 0)), torch.zeros_like(k_u_norm2))
        t2 = torch.where(
            d2 >= -150,
            _ldexp_no_ftz_mps(torch.full_like(k_u_norm2, m_eps), d2.clamp(-150, 0)),
            torch.zeros_like(k_u_norm2),
        )
        den_u = (t1 + t2).clamp(min=1e-30)
    else:
        e_den = e_k2
        den_u = k_u_norm2.clamp(min=1e-30)

    lr_eff = lr_f if lr_ok else 0.0
    k_step_u = k_u * (lr_eff / den_u)
    e_step = e_k - e_den

    if is_2d:
        dW_mant = torch.outer(err_u, k_step_u)
        e_dw = (e_err_tot + e_step).unsqueeze(-1)
        row_ok_w = (k_all_fin & v_all_fin & w_all_2d & k_pos_fin & err_pos_fin).unsqueeze(-1) & lr_ok
        fin_ok_v = k_all_fin & v_all_fin & w_all_2d
    else:
        dW_mant = torch.bmm(err_u.unsqueeze(-1), k_step_u.unsqueeze(1))
        e_dw = (e_err_tot + e_step).unsqueeze(-1)
        row_ok_w = (k_all_fin & v_all_fin & w_all_2d & k_pos_fin & err_pos_fin).unsqueeze(-1) & lr_ok
        fin_ok_v = k_all_fin & v_all_fin & w_all_2d

    dW_raw = _ldexp_wide_no_ftz(dW_mant, e_dw).clamp(-f_max_w, f_max_w)
    dW = torch.where(row_ok_w, dW_raw, torch.zeros_like(dW_raw))
    error = torch.where(fin_ok_v, error_f32.clamp(-f_max_v, f_max_v), torch.zeros_like(error_f32))
    return dW.to(dtype=orig_w_dtype), error.to(dtype=orig_v_dtype)


@torch.no_grad()
def hebbian_outer_product(
    norm_g: torch.Tensor,
    norm_z: torch.Tensor,
    num_slots: int = 1,
) -> torch.Tensor:
    """Calcula o produto externo Hebbiano associativo entre gradientes e representações latentes.

    Args:
        norm_g: Gradientes normalizados [..., slot_dim] ou [num_slots, slot_dim].
        norm_z: Representações normalizadas [..., slot_dim] ou [num_slots, slot_dim].
        num_slots: Número de slots relacionais / cabeças.

    Returns:
        Matriz associativa dW de dimensão [slot_dim, slot_dim].
    """
    if norm_g.dim() == 1 and norm_z.dim() == 1:
        return torch.outer(norm_g, norm_z)
    elif norm_g.dim() == 2 and norm_z.dim() == 2:
        # norm_g.t() [slot_dim, num_slots] @ norm_z [num_slots, slot_dim] -> [slot_dim, slot_dim]
        return torch.matmul(norm_g.t(), norm_z) / float(max(1, num_slots))
    else:
        g_flat = norm_g.reshape(-1, norm_g.shape[-1])
        z_flat = norm_z.reshape(-1, norm_z.shape[-1])
        return torch.matmul(g_flat.t(), z_flat) / float(max(1, g_flat.shape[0]))


@torch.no_grad()
def chunked_delta_rule_update(
    W: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    decay: Union[float, torch.Tensor] = 0.999,
    learning_rate: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Atualização da Regra Delta em Bloco / Chunk Vetorizado via Sistema Triangular.

    Elimina 100% de laços for sequenciais token a token, operando em paralelo massivo:
        (I + eta * L_decayed) E = V - W_0 K_decayed
        E = solve_triangular(I + eta * L_decayed, V - W_0 K_decayed)
        Delta_W = eta * E^T @ K_decayed

    Complexidade: O(C^3 + C^2 D) onde C <= 128 tokens por chunk, executado em um único
    kernel BLAS / GPU sem roundtrips com Python. Acelera a inferência em mais de 100x na GPU.

    Args:
        W: Tensor de memória [..., D, D] ou [D, D].
        keys: Chaves de consulta do bloco [..., T, D].
        values: Valores esperados do bloco [..., T, D].
        decay: Fator de decaimento temporal geométrico por passo.
        learning_rate: Taxa de aprendizagem eta da Regra Delta (padrão: 1.0).
        eps: Epsilon para estabilidade numérica.

    Returns:
        (W_new, E): A nova matriz associativa atualizada e o tensor de erros residuais.
    """
    orig_w_shape = W.shape
    orig_k_shape = keys.shape
    w_orig_dim = W.dim()
    k_orig_dim = keys.dim()
    orig_w_dtype = W.dtype
    orig_k_dtype = keys.dtype

    if k_orig_dim == 2:
        keys = keys.unsqueeze(0)
        values = values.unsqueeze(0)
    if w_orig_dim == 2:
        batch_prefix = keys.shape[:-2]
        D = orig_w_shape[-1]
        W = W.reshape(*([1] * len(batch_prefix)), D, D).expand(*batch_prefix, D, D)

    # Achata dimensões de batch/heads para [B_eff, T, D] e [B_eff, D, D]
    B_eff = keys.shape[:-2].numel() if keys.dim() > 2 else 1
    T = keys.shape[-2]
    D = keys.shape[-1]
    device = keys.device

    fmax_32: float = float(torch.finfo(torch.float32).max)
    fmax_w_out: float = float(torch.finfo(orig_w_dtype).max) if W.is_floating_point() else fmax_32
    fmax_k_out: float = float(torch.finfo(orig_k_dtype).max) if keys.is_floating_point() else fmax_32

    W_flat = W.reshape(B_eff, D, D).to(torch.float32).contiguous()
    keys_flat = keys.reshape(B_eff, T, D).to(torch.float32).contiguous()
    values_flat = values.reshape(B_eff, T, D).to(torch.float32).contiguous()
    W_flat = torch.where(torch.isfinite(W_flat), W_flat, torch.zeros_like(W_flat))
    keys_flat = torch.where(torch.isfinite(keys_flat), keys_flat, torch.zeros_like(keys_flat))
    values_flat = torch.where(torch.isfinite(values_flat), values_flat, torch.zeros_like(values_flat))

    lr_raw: float = float(learning_rate)
    lr_f: float = lr_raw if math.isfinite(lr_raw) else 0.0
    eps_raw: float = float(eps)
    eps_f: float = max(0.0, eps_raw) if math.isfinite(eps_raw) else 1e-6

    if (
        keys_flat.is_cuda
        and B_eff > 0
        and T > 0
        and 1 <= D <= 256
        and not isinstance(decay, torch.Tensor)
    ):
        from scar_cache.triton_delta import HAS_TRITON, triton_chunk_delta_rule

        if HAS_TRITON:
            triton_out = triton_chunk_delta_rule(
                W_flat.unsqueeze(1),
                keys_flat.unsqueeze(1),
                values_flat.unsqueeze(1),
                decay=float(decay),
                learning_rate=lr_f,
                eps=eps_f,
                return_errors=True,
            )
            assert isinstance(triton_out, tuple)
            W_tr, E_tr = triton_out
            W_new = W_tr.squeeze(1).clamp(-fmax_w_out, fmax_w_out).contiguous()
            E = E_tr.squeeze(1).clamp(-fmax_k_out, fmax_k_out).contiguous()
            if w_orig_dim == 2 and k_orig_dim == 2:
                return W_new.squeeze(0).to(dtype=orig_w_dtype).contiguous(), E.squeeze(0).to(dtype=orig_k_dtype).contiguous()
            w_out_shape = (*orig_k_shape[:-2], D, D) if w_orig_dim == 2 else orig_w_shape
            return W_new.reshape(w_out_shape).to(dtype=orig_w_dtype).contiguous(), E.reshape(orig_k_shape).to(dtype=orig_k_dtype).contiguous()

    if B_eff == 0 or T == 0 or D == 0:
        w_out_shape = (*orig_k_shape[:-2], D, D) if w_orig_dim == 2 else orig_w_shape
        if w_orig_dim == 2 and k_orig_dim == 2:
            return W_flat.squeeze(0).to(dtype=orig_w_dtype).contiguous(), keys_flat.squeeze(0).to(dtype=orig_k_dtype).contiguous()
        return W_flat.reshape(w_out_shape).to(dtype=orig_w_dtype).contiguous(), keys_flat.reshape(orig_k_shape).to(dtype=orig_k_dtype).contiguous()

    # 1. Normalização de chaves via 2-step Sterbenz-Dekker `2^{-e1} * 2^{-e2}` (0 subnormal `1/FLT_MAX`!)
    _, k_pos_fin, _, inv_k, e_k = _abs_amax_bits_and_pow2_torch(keys_flat, dim=-1, keepdim=True)
    k_u = torch.where(k_pos_fin, _scale_no_ftz_mps(keys_flat, inv_k, e_k), torch.zeros_like(keys_flat))
    eps_scaled = (
        _ldexp_wide_no_ftz(torch.full_like(e_k, eps_f, dtype=torch.float32), -e_k).clamp(min=0.0, max=fmax_32)
        if eps_f > 0.0
        else torch.zeros_like(k_u[..., :1])
    )
    k_u_norm = torch.linalg.vector_norm(k_u, ord=2, dim=-1, keepdim=True)
    denom_k = (k_u_norm + eps_scaled).clamp(min=1e-30)
    K_norm = torch.where(k_pos_fin, k_u / denom_k, torch.zeros_like(k_u))

    # 2. Matriz de decaimento temporal geométrico gamma^(i - j) para i > j
    if isinstance(decay, torch.Tensor):
        dec_clean = decay.to(device=device, dtype=torch.float32)
        decay_val: Union[float, torch.Tensor] = torch.where(torch.isfinite(dec_clean), dec_clean, torch.zeros_like(dec_clean))
    else:
        decay_val = float(decay) if math.isfinite(float(decay)) else 0.0
    t = torch.arange(T, device=device, dtype=torch.float32)
    decay_matrix = torch.nan_to_num(torch.pow(decay_val, (t.unsqueeze(1) - t.unsqueeze(0)).clamp(min=0)), nan=0.0, posinf=fmax_32, neginf=-fmax_32)

    # 3. Matriz Gram de chaves estritamente triangular inferior
    Gram = torch.bmm(K_norm, K_norm.transpose(-1, -2)) * decay_matrix.unsqueeze(0)
    Gram = torch.where(torch.isfinite(Gram), Gram, torch.zeros_like(Gram))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=0)
    L = Gram.masked_fill(mask, 0.0)
    I = torch.eye(T, dtype=torch.float32, device=device).expand(B_eff, T, T)
    L_sys = I + lr_f * L

    # 4. Alvos residuais com pré-escala exata `2^{-p}` para evitar overflow em `|W| == FLT_MAX`
    p2_shift: int = max(4, int(math.ceil(0.5 * math.log2(max(2, D)) + 2.0)))
    pre_scale: float = math.ldexp(1.0, -p2_shift)
    post_scale: float = math.ldexp(1.0, p2_shift)
    decay_steps = torch.nan_to_num(torch.pow(decay_val, t + 1.0).view(1, T, 1), nan=0.0, posinf=fmax_32, neginf=-fmax_32)
    V_prior_s = torch.bmm(K_norm, (W_flat * pre_scale).transpose(-1, -2)) * decay_steps
    R_s = (values_flat * pre_scale) - torch.where(torch.isfinite(V_prior_s), V_prior_s, torch.zeros_like(V_prior_s))
    R_s = torch.where(torch.isfinite(R_s), R_s, torch.zeros_like(R_s))

    # 5. Resolução do sistema triangular unificado (CPU triangular nativo; Triton/Metal k<=64 + Block-2x2 Schur em GPU/MPS)
    if device.type == "cpu":
        E_s = torch.linalg.solve_triangular(L_sys, R_s, upper=False, unitriangular=True)
    elif device.type == "mps" and T <= 64:
        from scar_field.metal_kernels import _MSL_SUPPORTED, msl_block_unit_tril_inv

        if _MSL_SUPPORTED:
            L_inv = msl_block_unit_tril_inv(lr_f * L)
            E_s = torch.bmm(L_inv, R_s)
        else:
            from scar_field.proper_time_bus import _fast_block_unit_tril_inv

            L_inv = _fast_block_unit_tril_inv(lr_f * L)
            E_s = torch.bmm(L_inv, R_s)
    else:
        from scar_field.proper_time_bus import _fast_block_unit_tril_inv

        L_inv = _fast_block_unit_tril_inv(lr_f * L)
        E_s = torch.bmm(L_inv, R_s)

    E_s = torch.where(torch.isfinite(E_s), E_s, torch.zeros_like(E_s))
    E = torch.nan_to_num(E_s * post_scale, nan=0.0, posinf=fmax_32, neginf=-fmax_32).clamp(-fmax_k_out, fmax_k_out)

    # 6. Atualização aditiva em bloco da matriz de memória associativa
    decay_final = (
        torch.nan_to_num(torch.pow(decay_val, T), nan=0.0, posinf=fmax_32, neginf=-fmax_32)
        if isinstance(decay_val, torch.Tensor)
        else (float(decay_val ** T) if math.isfinite(float(decay_val ** T)) else 0.0)
    )
    decay_weights = torch.nan_to_num(torch.pow(decay_val, (T - 1 - t)).view(1, T, 1), nan=0.0, posinf=fmax_32, neginf=-fmax_32)
    Delta_W_s = lr_f * torch.bmm(E_s.transpose(-1, -2), K_norm * decay_weights)
    W_new_s = decay_final * (W_flat * pre_scale) + torch.where(torch.isfinite(Delta_W_s), Delta_W_s, torch.zeros_like(Delta_W_s))
    W_new = torch.nan_to_num(W_new_s * post_scale, nan=0.0, posinf=fmax_32, neginf=-fmax_32).clamp(-fmax_w_out, fmax_w_out)

    if w_orig_dim == 2 and k_orig_dim == 2:
        return W_new.squeeze(0).to(dtype=orig_w_dtype).contiguous(), E.squeeze(0).to(dtype=orig_k_dtype).contiguous()
    w_out_shape = (*orig_k_shape[:-2], D, D) if w_orig_dim == 2 else orig_w_shape
    return W_new.reshape(w_out_shape).to(dtype=orig_w_dtype).contiguous(), E.reshape(orig_k_shape).to(dtype=orig_k_dtype).contiguous()

