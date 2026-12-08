"""Golden-Slice Language-Invariant Conceptual Nullspace (`P_perp_lang` / `ProcrustesLanguageNullspace`).

Standalone HF-free, Zero-Sync, `@torch.no_grad()` Post-Backprop implementation:
  - Isolates syntactic / language-identity variance `U_lang` (`k_lang` directions) from
    within-concept parallel embeddings `[num_concepts, num_langs, D]` via `_mps_safe_svd`.
  - Applies `P_perp_lang(x) = x - (x @ U_lang) @ U_lang^T` in `O(D * k_lang)` natively on
    CPU, Apple Metal (MPS), and CUDA with zero host syncs (`.item()` / `.cpu()` = 0).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from scar_codec.core import _mps_safe_svd


# Domain-neutral parallel quads `(EN, PT, ES, FR)` for isolating pure language/syntax subspace `U_lang`
PARALLEL_CALIBRATION_QUADS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "Hello, good morning! Who are you and how can you help me today?",
        "Olá, bom dia! Quem é você e como pode me ajudar hoje?",
        "¡Hola, buenos días! ¿Quién eres y cómo puedes ayudarme hoy?",
        "Bonjour ! Qui êtes-vous et comment pouvez-vous m'aider aujourd'hui ?",
    ),
    (
        "What is the largest capital city in North and South America?",
        "Qual é a maior capital entre os países da América do Norte e do Sul?",
        "¿Cuál es la capital más grande de América del Norte y del Sur?",
        "Quelle est la plus grande capitale d'Amérique du Nord et du Sud ?",
    ),
    (
        "Explain how photosynthesis converts sunlight into chemical energy in plants.",
        "Explique como a fotossíntese converte luz solar em energia química nas plantas.",
        "Explica cómo la fotosíntesis convierte la luz solar en energía química en las plantas.",
        "Expliquez comment la photosynthèse convertit la lumière solaire en énergie chimique chez les plantes.",
    ),
    (
        "What is the square root of pi squared and why does that identity hold?",
        "Qual é a raiz quadrada de pi elevado ao quadrado e por que essa identidade vale?",
        "¿Cuál es la raíz cuadrada de pi al cuadrado y por qué se cumple esa identidad?",
        "Quelle est la racine carrée de pi au carré et pourquoi cette identité est-elle vraie ?",
    ),
    (
        "How does binary search achieve logarithmic time complexity on a sorted array?",
        "Como a busca binária atinge complexidade logarítmica em um vetor ordenado?",
        "¿Cómo logra la búsqueda binaria una complejidad logarítmica en un arreglo ordenado?",
        "Comment la recherche binaire atteint-elle une complexité logarithmique sur un tableau trié ?",
    ),
    (
        "Describe the main causes of the French Revolution in the late eighteenth century.",
        "Descreva as principais causas da Revolução Francesa no final do século XVIII.",
        "Describe las principales causas de la Revolución Francesa a finales del siglo XVIII.",
        "Décrivez les principales causes de la Révolution française à la fin du XVIIIe siècle.",
    ),
    (
        "Why does water expand when it freezes into ice at zero degrees Celsius?",
        "Por que a água se expande quando congela e vira gelo a zero grau Celsius?",
        "¿Por qué se expande el agua cuando se congela y forma hielo a cero grados Celsius?",
        "Pourquoi l'eau se dilate-t-elle lorsqu'elle gèle en glace à zéro degré Celsius ?",
    ),
    (
        "Explain the difference between TCP and UDP transport protocols on the internet.",
        "Explique a diferença entre os protocolos de transporte TCP e UDP na internet.",
        "Explica la diferencia entre los protocolos de transporte TCP e UDP en internet.",
        "Expliquez la différence entre les protocoles de transport TCP et UDP sur internet.",
    ),
    (
        "How do vaccines train the human immune system to recognize pathogens?",
        "Como as vacinas treinam o sistema imunológico humano para reconhecer patógenos?",
        "¿Cómo entrenan las vacunas al sistema inmunológico humano para reconocer patógenos?",
        "Comment les vaccins entraînent-ils le système immunitaire humain à reconnaître les agents pathogènes ?",
    ),
    (
        "What is Newton's second law of motion and how is force calculated from mass and acceleration?",
        "O que é a segunda lei de Newton e como a força é calculada pela massa e aceleração?",
        "¿Qué es la segunda ley de Newton y cómo se calcula la fuerza a partir de la masa y la aceleración?",
        "Qu'est-ce que la deuxième loi de Newton et comment calcule-t-on la force avec la masse et l'accélération ?",
    ),
    (
        "Explain how relational database indexes speed up SQL queries using B-trees.",
        "Explique como índices de bancos de dados relacionais aceleram consultas SQL usando árvores B.",
        "Explica cómo los índices de bases de datos relacionacionales aceleran consultas SQL mediante árboles B.",
        "Expliquez comment les index de bases de données relationnelles accélèrent les requêtes SQL avec des arbres B.",
    ),
    (
        "Why do seasons change throughout the year as the Earth orbits the Sun?",
        "Por que as estações do ano mudam ao longo do ano conforme a Terra orbita o Sol?",
        "¿Por qué cambian las estaciones a lo largo del año mientras la Tierra orbita alrededor del Sol?",
        "Pourquoi les saisons changent-elles au cours de l'année lorsque la Terre orbite autour du Soleil ?",
    ),
)


class ProcrustesLanguageNullspace(nn.Module):
    """Zero-Sync `@torch.no_grad()` Orthogonal Language-Subspace Projector (`P_perp_lang`)."""

    def __init__(
        self,
        hidden_dim: int,
        k_lang: int = 14,
        u_lang: Optional[torch.Tensor] = None,
        mu_query: Optional[torch.Tensor] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.k_lang = max(0, int(k_lang))
        dev = torch.device(device) if device is not None else (
            u_lang.device if u_lang is not None else torch.device("cpu")
        )

        if u_lang is not None:
            u_buf = u_lang.detach().float().to(dev).contiguous()
            if u_buf.ndim != 2 or u_buf.shape[0] != self.hidden_dim:
                raise ValueError(
                    f"Expected u_lang shape [{self.hidden_dim}, k], got {tuple(u_buf.shape)}"
                )
            self.k_lang = int(u_buf.shape[1])
        else:
            u_buf = torch.zeros((self.hidden_dim, self.k_lang), dtype=torch.float32, device=dev)

        if mu_query is not None:
            mu_buf = mu_query.detach().float().to(dev).contiguous().reshape(self.hidden_dim)
        else:
            mu_buf = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=dev)

        self.register_buffer("u_lang", u_buf)
        self.register_buffer("mu_query", mu_buf)

    @torch.no_grad()
    def calibrate_from_parallel_states(
        self,
        parallel_states_3d: torch.Tensor,
        k_lang: Optional[int] = None,
        center_query_mean: bool = True,
    ) -> torch.Tensor:
        """Calibrates `u_lang` from `[num_concepts, num_langs, D]` via `_mps_safe_svd` (0 host syncs)."""
        if parallel_states_3d.ndim != 3 or int(parallel_states_3d.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"Expected parallel_states_3d shape [C, L, {self.hidden_dim}], got {tuple(parallel_states_3d.shape)}"
            )
        states = parallel_states_3d.detach().float()
        dev = states.device
        k_req = self.k_lang if k_lang is None else max(0, int(k_lang))

        if center_query_mean:
            mu_q = states.mean(dim=(0, 1))
        else:
            mu_q = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=dev)

        residuals = (states - states.mean(dim=1, keepdim=True)).reshape(-1, self.hidden_dim)
        if residuals.shape[0] == 0 or self.hidden_dim == 0 or k_req == 0:
            u_eff = torch.zeros((self.hidden_dim, 0), dtype=torch.float32, device=dev)
        else:
            _, s_vals, vh = _mps_safe_svd(residuals, full_matrices=False)
            k_eff = min(k_req, int(vh.shape[0]), self.hidden_dim)
            if k_eff == 0:
                u_eff = torch.zeros((self.hidden_dim, 0), dtype=torch.float32, device=dev)
            else:
                s0 = s_vals[:1].clamp(min=0.0)
                active = (s_vals[:k_eff] > (s0 * 1e-6)) & (s0 > 0.0)
                u_eff = (vh[:k_eff, :].T * active.to(vh.dtype).unsqueeze(0)).contiguous()

        self.k_lang = int(u_eff.shape[1])
        self.register_buffer("u_lang", u_eff)
        self.register_buffer("mu_query", mu_q)
        return self.u_lang

    @torch.no_grad()
    def project_lang_free(self, x: torch.Tensor, subtract_mean: bool = False) -> torch.Tensor:
        """Applies `P_perp_lang(x) = x - (x @ U_lang) @ U_lang^T` natively on `x.device`."""
        if self.u_lang.shape[1] == 0:
            return x - self.mu_query.to(device=x.device, dtype=x.dtype) if subtract_mean else x
        orig_dtype = x.dtype
        xf = x if orig_dtype == torch.float32 else x.float()
        if subtract_mean:
            xf = xf - self.mu_query.to(device=xf.device, dtype=torch.float32)
        u = self.u_lang if self.u_lang.device == xf.device else self.u_lang.to(device=xf.device)
        out = xf - torch.matmul(torch.matmul(xf, u), u.T)
        return out if orig_dtype == torch.float32 else out.to(dtype=orig_dtype)


class GoldenSliceScarBank(nn.Module):
    """Device-resident `@torch.no_grad()` Golden-Slice Language-Invariant Nullspace Bank."""

    def __init__(
        self,
        hidden_dim: int,
        u_lang_mid: Optional[torch.Tensor] = None,
        mu_query_mid: Optional[torch.Tensor] = None,
        *,
        num_layers: Optional[int] = None,
        mid_layer_idx: Optional[int] = None,
        num_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        mu_hidden_mid: Optional[torch.Tensor] = None,
        u_preserved_mid: Optional[torch.Tensor] = None,
        mu_hidden_final: Optional[torch.Tensor] = None,
        u_preserved_final: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = num_layers
        self.mid_layer_idx = mid_layer_idx
        self.num_heads = num_heads
        self.head_dim = head_dim
        u_src = u_lang_mid if u_lang_mid is not None else u_preserved_mid
        if u_src is None:
            raise ValueError("Expected u_lang_mid (or u_preserved_mid) tensor")
        u_buf = u_src.detach().float().contiguous()
        if u_buf.ndim != 2 or int(u_buf.shape[0]) != self.hidden_dim:
            raise ValueError(
                f"Expected u_lang_mid shape [{self.hidden_dim}, k], got {tuple(u_buf.shape)}"
            )
        mu_src = mu_query_mid if mu_query_mid is not None else mu_hidden_mid
        if mu_src is not None:
            mu_buf = mu_src.detach().float().contiguous().reshape(self.hidden_dim)
        else:
            mu_buf = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=u_buf.device)
        self.register_buffer("u_lang_mid", u_buf)
        self.register_buffer("mu_query_mid", mu_buf)
        if u_preserved_mid is not None:
            self.register_buffer("u_preserved_mid", u_preserved_mid.detach().float().contiguous())
        if mu_hidden_mid is not None:
            self.register_buffer("mu_hidden_mid", mu_hidden_mid.detach().float().contiguous().reshape(self.hidden_dim))
        if u_preserved_final is not None:
            self.register_buffer("u_preserved_final", u_preserved_final.detach().float().contiguous())
        if mu_hidden_final is not None:
            self.register_buffer("mu_hidden_final", mu_hidden_final.detach().float().contiguous().reshape(self.hidden_dim))

    @property
    def k_lang(self) -> int:
        return int(self.u_lang_mid.shape[1])

    @classmethod
    @torch.no_grad()
    def calibrate_from_parallel_states(
        cls,
        parallel_states_3d: torch.Tensor,
        k_lang: int = 14,
    ) -> "GoldenSliceScarBank":
        proj = ProcrustesLanguageNullspace(
            hidden_dim=int(parallel_states_3d.shape[-1]),
            k_lang=int(k_lang),
            device=parallel_states_3d.device,
        )
        u_eff = proj.calibrate_from_parallel_states(parallel_states_3d, k_lang=k_lang)
        return cls(
            hidden_dim=int(parallel_states_3d.shape[-1]),
            u_lang_mid=u_eff,
            mu_query_mid=proj.mu_query,
        )

    @torch.no_grad()
    def project_lang_free(self, x: torch.Tensor) -> torch.Tensor:
        if self.u_lang_mid.shape[1] == 0:
            return x
        orig_dtype = x.dtype
        xf = x if orig_dtype == torch.float32 else x.float()
        u = self.u_lang_mid if self.u_lang_mid.device == xf.device else self.u_lang_mid.to(device=xf.device)
        out = xf - torch.matmul(torch.matmul(xf, u), u.T)
        return out if orig_dtype == torch.float32 else out.to(dtype=orig_dtype)


__all__ = [
    "PARALLEL_CALIBRATION_QUADS",
    "GoldenSliceScarBank",
    "ProcrustesLanguageNullspace",
]
