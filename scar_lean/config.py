"""Lean configuration dataclass and architectural invariant validation for `scar_lean`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class LeanScarConfig:
    """Compact configuration for the 8-stage `scar_lean` parallel prototype.

    Enforces hardware-aligned invariants across MPS, CUDA, and CPU:
      - `d_model`, `d_bus`, `d_key` divisible by 64 (`FWHT-64` & `E8` 8-block layout)
      - `d_bus` divisible by `num_heads`
      - `1 <= wy_chunk_size <= 64` and power of 2 (fused Metal/Triton `unit_tril_inv_k64`)
      - `1 <= cayley_rank <= 8` (single-kernel Metal/Triton `cayley_woodbury_step`)
      - `enable_proper_time_phase=False` by default (per M1 ablation `D1`)
    """

    d_model: int = 64
    d_bus: int = 64
    d_key: int = 64
    num_heads: int = 4
    num_cycles: int = 1
    scar_rank: int = 8
    num_experts: int = 4
    top_k_experts: int = 1
    wy_chunk_size: int = 16
    vocab_size: int = 256
    lr: float = 0.05
    pole_lr: float = 0.05
    scalar_lr: float = 0.02
    base_rank: int = 4
    expert_scar_rank: int = 4
    e8_scar_rank: int = 4
    s1_steps: int = 1
    s2_steps: int = 2
    s2_surprise_theta: float = 0.32
    scout_g0_theta: float = 0.0
    wave_lags: Tuple[int, ...] = (1, 2, 3)
    shock_write_theta: float = 0.14
    shock_closure_decay: float = 0.80
    vacuum_kappa: float = 0.18
    init_head_temp: float = 10.0
    enable_proper_time_phase: bool = False
    proper_time_theta_base: float = 1000.0
    recent_buf_cap: int = 16

    def __post_init__(self) -> None:
        if self.vocab_size != 256:
            raise ValueError(f"vocab_size must be 256 for raw UTF-8 byte stream, got {self.vocab_size}")
        if self.d_model < 64 or self.d_model % 64 != 0:
            raise ValueError(f"d_model must be >= 64 and divisible by 64, got {self.d_model}")
        if self.d_bus < 64 or self.d_bus % 64 != 0:
            raise ValueError(f"d_bus must be >= 64 and divisible by 64, got {self.d_bus}")
        if self.d_key < 64 or self.d_key % 64 != 0:
            raise ValueError(f"d_key must be >= 64 and divisible by 64, got {self.d_key}")
        if self.num_heads < 1 or self.d_bus % self.num_heads != 0:
            raise ValueError(
                f"num_heads must be >= 1 and divide d_bus ({self.d_bus}), got {self.num_heads}"
            )
        if self.num_cycles < 1:
            raise ValueError(f"num_cycles must be >= 1, got {self.num_cycles}")
        if self.wy_chunk_size < 1 or self.wy_chunk_size > 64 or (self.wy_chunk_size & (self.wy_chunk_size - 1)) != 0:
            raise ValueError(
                f"wy_chunk_size must be a power of 2 in [1, 64], got {self.wy_chunk_size}"
            )
        if self.num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {self.num_experts}")
        if self.top_k_experts < 1 or self.top_k_experts > self.num_experts:
            raise ValueError(
                f"top_k_experts must be in [1, num_experts={self.num_experts}], got {self.top_k_experts}"
            )
        if self.base_rank < 1:
            raise ValueError(f"base_rank must be >= 1, got {self.base_rank}")
        if self.expert_scar_rank < 1:
            raise ValueError(f"expert_scar_rank must be >= 1, got {self.expert_scar_rank}")
        if self.scar_rank < 1 or self.scar_rank > 8:
            raise ValueError(f"scar_rank must be in [1, 8], got {self.scar_rank}")
        k_act = min(self.top_k_experts, self.num_experts)
        total_cayley_rank = self.base_rank + k_act * self.expert_scar_rank
        if self.scar_rank != total_cayley_rank:
            if self.base_rank == 4 and self.expert_scar_rank == 4:
                if self.scar_rank < 1 + k_act:
                    raise ValueError(
                        f"scar_rank ({self.scar_rank}) is too small for 1 + top_k_experts ({1 + k_act})"
                    )
                self.expert_scar_rank = max(1, (self.scar_rank // 2) // k_act)
                self.base_rank = self.scar_rank - k_act * self.expert_scar_rank
                total_cayley_rank = self.base_rank + k_act * self.expert_scar_rank
            elif self.scar_rank == 8 and 1 <= total_cayley_rank <= 8:
                self.scar_rank = total_cayley_rank
            elif total_cayley_rank < 1 or total_cayley_rank > 8:
                raise ValueError(
                    f"Total Cayley rank (base_rank + top_k_experts * expert_scar_rank = {total_cayley_rank}) "
                    f"must be in [1, 8] for single-kernel MPS/CUDA execution"
                )
            else:
                raise ValueError(
                    f"scar_rank ({self.scar_rank}) must match base_rank + top_k_experts * expert_scar_rank "
                    f"({total_cayley_rank})"
                )
        if total_cayley_rank < 1 or total_cayley_rank > 8:
            raise ValueError(
                f"Total Cayley rank (base_rank + top_k_experts * expert_scar_rank = {total_cayley_rank}) "
                f"must be in [1, 8] for single-kernel MPS/CUDA execution"
            )
        if self.e8_scar_rank < 0 or (self.e8_scar_rank > 0 and self.e8_scar_rank % 4 != 0):
            raise ValueError(f"e8_scar_rank must be 0 or divisible by 4, got {self.e8_scar_rank}")
        if self.s1_steps < 1 or self.s2_steps < self.s1_steps:
            raise ValueError(f"Require 1 <= s1_steps <= s2_steps, got ({self.s1_steps}, {self.s2_steps})")
        if self.recent_buf_cap < 1:
            raise ValueError(f"recent_buf_cap must be >= 1, got {self.recent_buf_cap}")
