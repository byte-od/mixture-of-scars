"""
colab/qwen4_apex/scar_codec_bridge.py

Zero-dependency (stdlib-only) ctypes bridge to sovereign `libscar_{core,codec,qw4}`
(`native/build/libscar_{core,codec,qw4}.so` on Linux, `.dylib` on macOS).

Guarantees 100% Law-1 container integrity:
  - True read-only zero-copy `scar_mmap_open` + `memoryview_at` with active-view
    lifetime tracking (`WeakSet`, raises `BufferError` on close while views live)
    and `__del__` cleanup.
  - Full C11 `scar_sci2d_decode_from_buf(..., NULL, 0)` Law-1 + CRC32 validation on
    inner `SC2DSCAR v2` blobs inside `parse_sc2d_header` and `decode_sc2d`.
  - Fail-closed `scar_qw4_validate_raw_tensor_bytes` on raw reads and writes.
  - Zero-copy `bytearray` packing (no `dst.raw` double-copy) and CRC32 sealing.

Strictly isolated outside `native/`.
"""
from __future__ import annotations

import array
import ctypes
import math
import os
import shutil
import struct
import sys
import weakref
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# =============================================================================
# Canonical Constants (1:1 mirror of scar_math_2e_core.inc & scar_qw4_containers.h)
# =============================================================================

SCAR_SCI2D_CODEC_D4_VQ4            = 0
SCAR_SCI2D_CODEC_GOSSET_E8         = 1
SCAR_SCI2D_CODEC_INT4_BLK64        = 2
SCAR_SCI2D_CODEC_TWISTED_DUAL_E8   = 3
SCAR_SCI2D_CODEC_RACE4_TWISTED_E8  = 4
SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 = 5
SCAR_SCI2D_CODEC_JOINT_RACE4_E8    = 6
SCAR_SCI2D_CODEC_E8H_12B           = 7
SCAR_SCI2D_CODEC_HOLO4_E8H_14B     = 8
SCAR_SCI2D_CODEC_E8H_14B_PURE      = 9
SCAR_E8H10_MAX_ORBIT               = 1019
SCAR_E8H10_LUT_LEN                 = 1024
SCAR_E8H10_GOLDEN_CRC32            = 0x9EE80AEF

TWISTED_E8_CODEC_MODES = frozenset({
    SCAR_SCI2D_CODEC_TWISTED_DUAL_E8,
    SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,
    SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8,
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
})

E8H_CODEC_MODES = frozenset({
    SCAR_SCI2D_CODEC_E8H_12B,
    SCAR_SCI2D_CODEC_HOLO4_E8H_14B,
})

E8H10_CODEC_MODES = frozenset({
    SCAR_SCI2D_CODEC_E8H_14B_PURE,
})

# Active-Pareto Qw4 PoC codec modes enabled under default SCAR_ENABLE_V1=0
# (1:1 mirror of scar_core_qw4_codec_enabled in native/include/ai/poc/scar_qw4_math.inc).
QW4_ACTIVE_PARETO_CODEC_MODES = frozenset({
    SCAR_SCI2D_CODEC_GOSSET_E8,
    SCAR_SCI2D_CODEC_INT4_BLK64,
    SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8,
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    SCAR_SCI2D_CODEC_E8H_12B,
    SCAR_SCI2D_CODEC_E8H_14B_PURE,
})

# All GPU-decodable lattice codecs (Modes 3..9, retaining legacy V1 decode for Stage-2A when SCAR_ENABLE_V1=1)
GPU_LATTICE_CODEC_MODES = TWISTED_E8_CODEC_MODES | E8H_CODEC_MODES | E8H10_CODEC_MODES

# Stage-1 Active-Pareto GPU LDLQ-quantizable lattice codecs (V1-only Modes 3, 4, 8 pruned!)
STAGE1_GPU_LATTICE_CODEC_MODES = frozenset({
    SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8,
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    SCAR_SCI2D_CODEC_E8H_12B,
    SCAR_SCI2D_CODEC_E8H_14B_PURE,
})

# Exact canonical E8H / E8H10 shell boundary indices (1:1 mirror of scar_core_e8h_shell_edge_u32 in scar_math_2e_core.inc)
# Shell s in 0..7 has norm^2 = 2*(s+1) in 0.5-scaled coords and orbit indices [edges[s], min(edges[s+1], max_oi)).
SCAR_E8H_SHELL_EDGES = (1, 2, 10, 38, 102, 228, 452, 796, 1020)

# Exact 0.0-ULP algebraic bijection: loading coordinates in `inv_perm = (7, 4, 5, 2, 6, 1, 0, 3)` order
# makes unnormalized FWHT-8(x[inv_perm] * o[inv_perm])[h] == sum_k rm13_half[h, k] * x[k] * o[k] for h=0..7!
SCAR_E8H_FWHT8_INV_PERM = (7, 4, 5, 2, 6, 1, 0, 3)

# Real-weight W3-5 empirically calibrated 3-tier convex RWF linear MSE distortion D(m):
#   7 -> 9 = +8.68 dB/bpw | 9 -> 6 = +6.84 dB/bpw (strictly diminishing dD/dB; Mode 5 pruned at 4.41 dB/bpw!).
SCAR_RWF_DIST_MAP_W35 = {
    SCAR_SCI2D_CODEC_E8H_12B:        0.00871,
    SCAR_SCI2D_CODEC_E8H_14B_PURE:   0.00528,
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8: 0.00240,
}

ROT_SEL_CODEC_MODES = frozenset({
    SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    SCAR_SCI2D_CODEC_HOLO4_E8H_14B,
})

SCAR_SCI2D_SUBFLAG_RAW_BYPASS      = 0x0001
SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ   = 0x0002
SCAR_SCI2D_SUBFLAG_FP16_SCALES     = 0x0400
SCAR_SCI2D_SUBFLAG_E8_MULTISHELL   = 0x0800
SCAR_SCI2D_SUBFLAG_INT4_SCAR       = 0x1000
SCAR_SCI2D_SUBFLAG_FWHT_WIDE       = 0x2000
SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16  = 0x4000
SCAR_SCI2D_SUBFLAG_SCALE_TILE512   = 0x8000

GPU_LATTICE_ALLOWED_SUBFLAGS = (
    SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ
    | SCAR_SCI2D_SUBFLAG_FP16_SCALES
    | SCAR_SCI2D_SUBFLAG_FWHT_WIDE
    | SCAR_SCI2D_SUBFLAG_SCALE_TILE512
)

SCAR_SCI2D_HDR_BYTES               = 128
SCAR_FP16_MAX_F32                  = 65504.0
SCAR_FP16_ONE_BITS                 = 0x3C00
SCAR_FP16_MAX_LT2_BITS             = 0x3FFF
SCAR_FP16_TWO_BITS                 = 0x4000
SCAR_FP16_EXP_MASK                 = 0x7C00
SCAR_FP16_SIGN_MASK                = 0x8000
SCAR_FP16_ABS_MASK                 = 0x7FFF
SCAR_FP16_POS_MAX_BITS             = 0x7BFF
SCAR_FP16_NEG_MAX_BITS             = 0xFBFF
SCAR_SCI2D_IMP_MIN_POS_F32         = 1.0e-12
SCAR_FLT_MAX_F32                   = 3.402823466e38
SCAR_LOG2E_F32                     = 1.4426950408889634
SCAR_EXP2_HORNER_C1_F32            = 0.69314718
SCAR_EXP2_HORNER_C2_F32            = 0.24022651
SCAR_EXP2_HORNER_C3_F32            = 0.05550411
SCAR_EXP2_HORNER_C4_F32            = 0.00961813
SCAR_EXP2_HORNER_C5_F32            = 0.00133336
SCAR_EXP2_HORNER_C6_F32            = 0.00017071
SCAR_APEX_COL_IMP_ALPHA_F32        = 0.5   # LDLQ-paired Ruiz exponent (softer than RTN C11 default 0.75)
SCAR_QW4_MAX_PLE_SHARDS            = 4096
SCAR_QW4_MAX_EXPERTS               = 4096  # Mirror of scar_qw4_containers.h SCAR_QW4_MAX_EXPERTS
SCAR_MOE_MAX_TOPK                  = 8     # Mirror of scar_qw4_math.inc SCAR_MOE_MAX_TOPK

SCAR_TWISTED_E8_RHO1_F32           = 0.5625   # Exact dyadic 9/16
SCAR_TWISTED_E8_RHO2_F32           = 0.3125   # Exact dyadic 5/16

SCAR_QW4_FLAG_HAS_SCACHE_10        = 0x0001
SCAR_QW4_FLAG_HAS_ENGRAM_EXT       = 0x0002

SCAR_QW4_TKIND_SC2D_BLOB           = 1
SCAR_QW4_TKIND_LAYER_MOE_SLAB      = 2
SCAR_QW4_TKIND_RAW_FP16            = 3
SCAR_QW4_TKIND_RAW_FP32            = 4
SCAR_QW4_TKIND_RAW_I64             = 5

SCAR_MOE_PROJ_GATE_UP              = 0
SCAR_MOE_PROJ_DOWN                 = 1
SCAR_MOE_PROJ_SHARED_GATE          = 2
SCAR_MOE_PROJ_SHARED_UP            = 3
SCAR_MOE_PROJ_SHARED_DOWN          = 4

SCAR_QW4_ROOT_LAYER                = 0xFFFFFFFF

# Sub-IDs (exact match to enum ScarQw4SubId in scar_qw4_containers.h)
SCAR_QW4_SUB_EMBED_TOKENS          = 1
SCAR_QW4_SUB_FINAL_NORM            = 2
SCAR_QW4_SUB_LM_HEAD               = 3
SCAR_QW4_SUB_FINAL_HC_NORM         = 4
SCAR_QW4_SUB_FINAL_HC_DOWN         = 5
SCAR_QW4_SUB_FINAL_HC_UP           = 6

SCAR_QW4_SUB_INPUT_NORM            = 10
SCAR_QW4_SUB_POST_ATTN_NORM        = 11
SCAR_QW4_SUB_HC_ATTN_NORM          = 12
SCAR_QW4_SUB_HC_ATTN_DOWN          = 13
SCAR_QW4_SUB_HC_ATTN_UP            = 14
SCAR_QW4_SUB_HC_ATTN_INJECT        = 15
SCAR_QW4_SUB_HC_MLP_NORM           = 16
SCAR_QW4_SUB_HC_MLP_DOWN           = 17
SCAR_QW4_SUB_HC_MLP_UP             = 18
SCAR_QW4_SUB_HC_MLP_INJECT         = 19

SCAR_QW4_SUB_DN_IN_QKV             = 20
SCAR_QW4_SUB_DN_IN_Z               = 21
SCAR_QW4_SUB_DN_IN_A               = 22
SCAR_QW4_SUB_DN_IN_B               = 23
SCAR_QW4_SUB_DN_CONV1D             = 24
SCAR_QW4_SUB_DN_A_LOG              = 25
SCAR_QW4_SUB_DN_DT_BIAS            = 26
SCAR_QW4_SUB_DN_NORM               = 27
SCAR_QW4_SUB_DN_OUT_PROJ           = 28

SCAR_QW4_SUB_QSA_Q_PROJ            = 30
SCAR_QW4_SUB_QSA_K_PROJ            = 31
SCAR_QW4_SUB_QSA_V_PROJ            = 32
SCAR_QW4_SUB_QSA_O_PROJ            = 33
SCAR_QW4_SUB_QSA_Q_NORM            = 34
SCAR_QW4_SUB_QSA_K_NORM            = 35

SCAR_QW4_SUB_MOE_GATE              = 40
SCAR_QW4_SUB_MOE_SHARED_GATE       = 41
SCAR_QW4_SUB_MOE_SLAB              = 42

SCAR_QW4_SUB_PLE_KEY_PROJ          = 50
SCAR_QW4_SUB_PLE_VALUE_PROJ        = 51
SCAR_QW4_SUB_PLE_CONV1D            = 52
SCAR_QW4_SUB_PLE_NORM_KEY          = 53
SCAR_QW4_SUB_PLE_NORM_QUERY        = 54
SCAR_QW4_SUB_PLE_NORM_CONV         = 55
SCAR_QW4_SUB_PLE_MULTIPLIERS       = 56
SCAR_QW4_SUB_PLE_HEAD_OFFSETS      = 57
SCAR_QW4_SUB_PLE_HEAD_VOCABS       = 58

# Strictly the 6 Hyper-Connection projections eligible for HC-INT4 (1:1 mirror of scar_qw4_sub_is_hc_mat).
# NEVER includes HC_{ATTN,MLP}_INJECT (which all 3 native engines require as RAW_FP16)!
HC_ROOT_PROTECTED_RAW_SUBS = frozenset({
    SCAR_QW4_SUB_FINAL_HC_DOWN,
    SCAR_QW4_SUB_FINAL_HC_UP,
})

HC_L0_PROTECTED_RAW_SUBS = frozenset({
    SCAR_QW4_SUB_HC_ATTN_UP,
    SCAR_QW4_SUB_HC_MLP_UP,
})

HC_UP_SC2D_SUBS = frozenset({
    SCAR_QW4_SUB_FINAL_HC_UP,
    SCAR_QW4_SUB_HC_ATTN_UP,
    SCAR_QW4_SUB_HC_MLP_UP,
})

HC_DOWN_SC2D_SUBS = frozenset({
    SCAR_QW4_SUB_FINAL_HC_DOWN,
    SCAR_QW4_SUB_HC_ATTN_DOWN,
    SCAR_QW4_SUB_HC_MLP_DOWN,
})

HC_SC2D_SUBS = HC_DOWN_SC2D_SUBS | HC_UP_SC2D_SUBS

APEX_ALWAYS_RAW_FP16_SUBS = frozenset({
    SCAR_QW4_SUB_EMBED_TOKENS,
    SCAR_QW4_SUB_DN_IN_A,
    SCAR_QW4_SUB_DN_IN_B,
    SCAR_QW4_SUB_QSA_K_PROJ,
    SCAR_QW4_SUB_QSA_V_PROJ,
})


def should_promote_raw_f16(
    sub_id: int,
    lm_head_int4: bool = False,
    hc_int4: bool = False,
    layer_idx: int = SCAR_QW4_ROOT_LAYER,
) -> bool:
    """
    Single-source RAW_FP16 promotion policy mirroring scar_qw4_convert.c:qw4_should_promote_raw_f16
    plus W2-A HC-INT4 shielding (§32.8):
      - Always keeps EMBED_TOKENS (preserves Mac Metal `embed_host_pread` 0 B wired RAM!),
        DN_IN_{A,B}, and QSA_{K,V}_PROJ as RAW_FP16.
      - Promotes LM_HEAD to RAW_FP16 iff `not lm_head_int4`.
      - Under `hc_int4=True`: keeps Root `FINAL_HC_{DOWN,UP}` and Layer-0 `HC_{ATTN,MLP}_UP`
        shielded in RAW_FP16 (16 MiB total!) while quantizing `L0..39 HC_*_DOWN` (`hc_down`)
        and `L1..39 HC_*_UP` (`hc_up`, coupled-2 INT4_SCAR r=8 + sp=8).
    """
    if sub_id in APEX_ALWAYS_RAW_FP16_SUBS:
        return True
    if sub_id == SCAR_QW4_SUB_LM_HEAD:
        return not bool(lm_head_int4)
    if sub_id in HC_SC2D_SUBS:
        if not bool(hc_int4):
            return True
        if layer_idx == SCAR_QW4_ROOT_LAYER and sub_id in HC_ROOT_PROTECTED_RAW_SUBS:
            return True
        if layer_idx == 0 and sub_id in HC_L0_PROTECTED_RAW_SUBS:
            return True
        return False
    return False


APEX_DENSE_SC2D_SUBS = frozenset({
    SCAR_QW4_SUB_DN_IN_QKV,
    SCAR_QW4_SUB_DN_IN_Z,
    SCAR_QW4_SUB_DN_OUT_PROJ,
    SCAR_QW4_SUB_QSA_Q_PROJ,
    SCAR_QW4_SUB_QSA_O_PROJ,
    SCAR_QW4_SUB_PLE_KEY_PROJ,
    SCAR_QW4_SUB_PLE_VALUE_PROJ,
})

# Complete canonical C11 ABI codec name table (includes Mode 8 for Stage-2A legacy decode)
CODEC_NAME_TO_MODE = {
    "int4":           SCAR_SCI2D_CODEC_INT4_BLK64,
    "dual-e8":        SCAR_SCI2D_CODEC_TWISTED_DUAL_E8,
    "race4-e8":       SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,
    "triple-e8":      SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8,
    "joint-race4-e8": SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    "e8h-12b":        SCAR_SCI2D_CODEC_E8H_12B,
    "holo4-e8h":      SCAR_SCI2D_CODEC_HOLO4_E8H_14B,
    "e8h-14b-pure":   SCAR_SCI2D_CODEC_E8H_14B_PURE,
}

# Stage-1 quantizable single-codec expert targets (excludes Mode 8 so `--codecs holo4-e8h` fails fast at CLI!)
APEX_EXPERT_CODEC_NAMES = frozenset(
    {"int4"} | {name for name, m in CODEC_NAME_TO_MODE.items() if m in STAGE1_GPU_LATTICE_CODEC_MODES}
)

DISTILL_ANCHORS_FILE = "layer_anchors_fp16.pt"
FINAL_HEAD_TSALLIS15_FILE = "final_head_tsallis15.pt"

# Uniform3+SignMask exact IEEE-754 Givens constants (1:1 mirror of scar_math_2e_core.inc)
TWISTED_E8_STAGE_PARAMS = (
    (
        (0.855906268, 0.517130990, 0x5),
        (0.543760483, 0.839240453, 0x3),
        (0.953926651, 0.300039906, 0x6),
        (0.677646437, 0.735387861, 0x9),
    ),
    (
        (0.610421688, 0.792076614, 0x3),
        (0.908799682, 0.417232714, 0x6),
        (0.422934597, 0.906160210, 0x9),
        (0.821746409, 0.569853349, 0x5),
    ),
    (
        (0.930928393, 0.365201762, 0x6),
        (0.743845130, 0.668352020, 0x9),
        (0.832341274, 0.554263479, 0x5),
        (0.478998303, 0.877815827, 0x3),
    ),
)

BytesLike = Union[bytes, bytearray, memoryview]


def validate_moe_slab_structure(
    codec: "ScarCodecLib",
    slab_buf: BytesLike,
    l_idx: int,
    num_experts: int,
) -> Tuple["ScarMoeSlabHeaderV1", List["ScarMoeExpertEntry"], Dict[Tuple[int, int], BytesLike]]:
    """
    Single-source structural Law-1 validator for `LayerMoESlab`:
      - Delegates 100% of structural Law-1 validation directly to C11 `scar_qw4_validate_moe_slab`
        (magic, bounds, reserved, top_k <= min(8, E), entry bijection, 64B alignment, non-overlapping spans).
      - Adds only the external `num_experts` match check and builds `(sh, entries_meta, blob_map)`.
    """
    hdr_sz = ctypes.sizeof(ScarMoeSlabHeaderV1)
    ent_sz = ctypes.sizeof(ScarMoeExpertEntry)
    blen = _buf_nbytes(slab_buf)
    if not (1 <= num_experts <= SCAR_QW4_MAX_EXPERTS):
        raise ValueError(f"Layer {l_idx}: LayerMoESlab num_experts={num_experts} out of [1, {SCAR_QW4_MAX_EXPERTS}]")
    if blen is None or blen < hdr_sz or blen > 0x7FFFFFFF:
        raise ValueError(f"Layer {l_idx}: LayerMoESlab invalid byte_len ({blen}B)")
    addr, keep = _as_c_ptr(slab_buf)
    sh = ScarMoeSlabHeaderV1()
    try:
        rc = codec.lib.scar_qw4_validate_moe_slab(addr, blen, ctypes.byref(sh))
    finally:
        _release_keep(keep)
    if rc != 0:
        raise ValueError(f"Layer {l_idx}: scar_qw4_validate_moe_slab FAILED (rc={rc}, blen={blen}B)")
    if int(sh.num_experts) != num_experts:
        raise ValueError(
            f"Layer {l_idx}: LayerMoESlab num_experts mismatch (got={sh.num_experts}, expected={num_experts})"
        )
    ent_off = int(sh.entries_offset)
    n_ent = int(sh.num_entries)
    entries_meta: List[ScarMoeExpertEntry] = []
    blob_map: Dict[Tuple[int, int], BytesLike] = {}
    for i in range(n_ent):
        em = ScarMoeExpertEntry.from_buffer_copy(slab_buf[ent_off + i * ent_sz:ent_off + (i + 1) * ent_sz])
        key = (int(em.expert_id), int(em.proj_kind))
        entries_meta.append(em)
        blob_map[key] = slab_buf[int(em.rel_offset):int(em.rel_offset) + int(em.byte_len)]
    return sh, entries_meta, blob_map


def assert_forged_qw4_rejected(
    codec: "ScarCodecLib",
    mut_buf: bytearray,
    tmp_dir: str,
    tag: str,
    also_check_outer_valid: bool = True,
    extra_check_fn: Optional[Any] = None,
) -> None:
    """Shared self-test helper: forges outer SCARQW41 CRCs and proves fail-closed inner rejection."""
    _forge_qw4_outer_crcs(mut_buf)
    bp = os.path.join(tmp_dir, f"forged_{tag}.qw4.scar")
    with open(bp, "wb") as bf:
        bf.write(mut_buf)
    exc_types = ValueError if also_check_outer_valid else (ValueError, RuntimeError)
    if also_check_outer_valid:
        with Qw4MmapViewCtx(codec, bp, verify_crc=True):
            pass
    rej = False
    try:
        codec.verify_qw4_file(bp, verify_crc=True)
    except exc_types:
        rej = True
    assert rej, f"verify_qw4_file failed to reject forged-outer-CRC case '{tag}'!"
    if extra_check_fn is not None:
        ext_rej = False
        try:
            extra_check_fn(bp)
        except exc_types:
            ext_rej = True
        assert ext_rej, f"extra_check_fn failed to reject forged-outer-CRC case '{tag}'!"


def validate_moe_slab_hdr_shapes(
    hdr_map: Dict[Tuple[int, int], Dict[str, Any]],
    l_idx: int,
    d_model: int,
    num_experts: int,
    has_shared_opt: Optional[int] = None,
) -> int:
    """
    Single-source Law-1 inner `SC2DSCAR v2` shape invariant validator for `LayerMoESlab`:
      - Requires ALL routed experts `0..num_experts-1` (`GATE_UP` + `DOWN`) to be present;
      - Enforces uniform `moe_inter > 0` across every routed expert (mirrors C11 `scar_qw4_validate_routed_expert_proj_dims`);
      - Enforces complete shared triple `(0 or 3)` matching `has_shared_opt` and exact `d_model`/`shared_inter` shapes;
      - Rejects any unexpected extra `(expert_id, proj_kind)` entries fail-closed.
    Returns the verified uniform `moe_inter`.
    """
    if num_experts <= 0 or d_model <= 0:
        raise ValueError(f"Layer {l_idx}: invalid LayerMoESlab geometry (E={num_experts}, D={d_model})")
    moe_inter: Optional[int] = None
    for e_id in range(num_experts):
        h_gu = hdr_map.get((e_id, SCAR_MOE_PROJ_GATE_UP))
        h_dn = hdr_map.get((e_id, SCAR_MOE_PROJ_DOWN))
        if h_gu is None or h_dn is None:
            raise ValueError(f"Layer {l_idx} expert {e_id}: missing routed expert pair in LayerMoESlab — fail-closed!")
        inter_e = int(h_dn["cols"])
        if int(h_gu["cols"]) != d_model or int(h_dn["rows"]) != d_model or inter_e <= 0 or int(h_gu["rows"]) != 2 * inter_e:
            raise ValueError(
                f"Layer {l_idx} expert {e_id}: inconsistent inner SC2D shapes "
                f"gu={h_gu['rows']}x{h_gu['cols']} dn={h_dn['rows']}x{h_dn['cols']} (D={d_model})"
            )
        if moe_inter is None:
            moe_inter = inter_e
        elif inter_e != moe_inter:
            raise ValueError(
                f"Layer {l_idx} expert {e_id}: non-uniform moe_inter={inter_e} != {moe_inter} — fail-closed!"
            )
    assert moe_inter is not None

    h_sg = hdr_map.get((num_experts, SCAR_MOE_PROJ_SHARED_GATE))
    h_su = hdr_map.get((num_experts, SCAR_MOE_PROJ_SHARED_UP))
    h_sd = hdr_map.get((num_experts, SCAR_MOE_PROJ_SHARED_DOWN))
    n_sh = int(h_sg is not None) + int(h_su is not None) + int(h_sd is not None)
    if n_sh not in (0, 3):
        raise ValueError(f"Layer {l_idx}: partial shared_expert entries ({n_sh}/3) in LayerMoESlab — fail-closed!")
    if has_shared_opt is not None and bool(has_shared_opt) != (n_sh == 3):
        raise ValueError(
            f"Layer {l_idx}: LayerMoESlab has_shared={has_shared_opt} disagrees with shared entries={n_sh} — fail-closed!"
        )
    if h_sg is not None and h_su is not None and h_sd is not None:
        sh_inter = int(h_sg["rows"])
        if (
            sh_inter <= 0
            or int(h_sg["cols"]) != d_model
            or int(h_su["rows"]) != sh_inter
            or int(h_su["cols"]) != d_model
            or int(h_sd["rows"]) != d_model
            or int(h_sd["cols"]) != sh_inter
        ):
            raise ValueError(
                f"Layer {l_idx}: inconsistent shared_expert inner SC2D shapes "
                f"sg={h_sg['rows']}x{h_sg['cols']} su={h_su['rows']}x{h_su['cols']} "
                f"sd={h_sd['rows']}x{h_sd['cols']} (D={d_model})"
            )

    expected_entries = 2 * num_experts + n_sh
    if len(hdr_map) != expected_entries:
        raise ValueError(
            f"Layer {l_idx}: unexpected LayerMoESlab entry count {len(hdr_map)} != {expected_entries} — fail-closed!"
        )
    return moe_inter


def _forge_qw4_outer_crcs(buf: bytearray) -> None:
    """Test-only helper: recompute every outer descriptor `tensor_crc32`, `payload_crc32`, and `hdr_crc32`."""
    hdr = ScarQw4HeaderV1.from_buffer(buf, 0)
    desc_sz = ctypes.sizeof(ScarQw4TensorDescV1)
    for di in range(int(hdr.num_descriptors)):
        td = ScarQw4TensorDescV1.from_buffer(buf, int(hdr.desc_offset) + di * desc_sz)
        off_b = int(td.byte_offset)
        len_b = int(td.byte_len)
        td.tensor_crc32 = zlib.crc32(buf[off_b:off_b + len_b]) & 0xFFFFFFFF
        del td
    hdr.payload_crc32 = zlib.crc32(buf[64:]) & 0xFFFFFFFF
    hdr.hdr_crc32 = zlib.crc32(buf[:ScarQw4HeaderV1.hdr_crc32.offset]) & 0xFFFFFFFF
    del hdr


def scar_qw4_make_tensor_id(layer_idx: int, sub_id: int) -> int:
    if sub_id <= 0 or sub_id > 0xFFFF:
        raise ValueError(f"Invalid sub_id={sub_id}")
    if layer_idx == SCAR_QW4_ROOT_LAYER:
        return (0xFFFF << 16) | sub_id
    if layer_idx < 0 or layer_idx >= 0xFFFE:
        raise ValueError(f"Invalid layer_idx={layer_idx}")
    return ((layer_idx + 1) << 16) | sub_id


def scar_sci2d_code_stride(codec_mode: int) -> int:
    strides = {
        SCAR_SCI2D_CODEC_D4_VQ4: 16,
        SCAR_SCI2D_CODEC_GOSSET_E8: 8,
        SCAR_SCI2D_CODEC_INT4_BLK64: 32,
        SCAR_SCI2D_CODEC_TWISTED_DUAL_E8: 16,
        SCAR_SCI2D_CODEC_RACE4_TWISTED_E8: 16,
        SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8: 24,
        SCAR_SCI2D_CODEC_JOINT_RACE4_E8: 16,
        SCAR_SCI2D_CODEC_E8H_12B: 12,
        SCAR_SCI2D_CODEC_HOLO4_E8H_14B: 12,
        SCAR_SCI2D_CODEC_E8H_14B_PURE: 12,
    }
    if codec_mode not in strides:
        raise ValueError(f"Unknown codec_mode={codec_mode}")
    return strides[codec_mode]


def scar_sci2d_has_aux_u16(codec_mode: int, subflags2d: int) -> bool:
    if codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8 and (subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0:
        return True
    if codec_mode in E8H10_CODEC_MODES:
        return True
    return codec_mode in ROT_SEL_CODEC_MODES


def scar_sci2d_build_subflags(
    cols: int,
    codec_mode: int,
    use_tile512: bool = False,
    use_fwht_wide: bool = True,
) -> int:
    """
    Single-source SC2DSCAR v2 subflag builder shared by bridge, GPU core, Stage-1, and Stage-2A:
      - Always sets `BILATERAL_DEQ | FP16_SCALES`.
      - Sets `FWHT_WIDE` iff `use_fwht_wide` and `scar_sci2d_fwht_wide_width(cols) > 0`.
      - Sets `SCALE_TILE512` iff `use_tile512`, `codec_mode != INT4_BLK64`, and `cols >= 512 and cols % 512 == 0`.
    """
    sf = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES
    if use_fwht_wide and scar_sci2d_fwht_wide_width(cols) > 0:
        sf |= SCAR_SCI2D_SUBFLAG_FWHT_WIDE
    if use_tile512 and codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 and cols >= 512 and (cols & 511) == 0:
        sf |= SCAR_SCI2D_SUBFLAG_SCALE_TILE512
    return sf


def scar_sci2d_scale_count(rows: int, cols: int, subflags2d: int) -> int:
    """
    Single-source exact block-scale element count mirroring C11 `SCAR_SCI2D_SUBFLAG_SCALE_TILE512`:
      - Enforces exact per-row geometry `cols >= 512 and (cols & 511) == 0` and `FP16_SCALES` under `SCALE_TILE512`
        (scales NEVER span across rows; calling with `rows=1` returns exact per-row `scale_cols`).
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"scar_sci2d_scale_count invalid shape ({rows}x{cols})")
    bpr = (cols + 63) // 64
    if (subflags2d & SCAR_SCI2D_SUBFLAG_SCALE_TILE512) != 0:
        if (cols < 512) or ((cols & 511) != 0) or ((subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) == 0):
            raise ValueError(
                f"SCALE_TILE512 requires cols>=512, cols%512==0 and FP16_SCALES (got rows={rows}, cols={cols}, sf=0x{subflags2d:x})"
            )
        return rows * (bpr // 8)
    return rows * bpr


def scar_sci2d_precomputed_byte_len(rows: int, cols: int, codec_mode: int, subflags2d: int) -> int:
    """
    Single-source exact byte length of a precomputed `SC2DSCAR v2` blob (r=0, sp=0, bilateral deq),
    mirroring `scar_sci2d_pack_precomputed_to_buf` (`scar_scientific_2d.c:1998-2040`) byte-for-byte.
    Shared by `compute_slot_rwf_plan` and `estimate_targets_disk_gib`.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"scar_sci2d_precomputed_byte_len invalid shape ({rows}x{cols})")
    bpr = (cols + 63) // 64
    nb = rows * bpr
    c_stride = scar_sci2d_code_stride(codec_mode)
    has_aux = scar_sci2d_has_aux_u16(codec_mode, subflags2d)
    n_scales = scar_sci2d_scale_count(rows, cols, subflags2d)
    sc_elem = 2 if (subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) else 4
    off = SCAR_SCI2D_HDR_BYTES
    off += align64((rows + cols) * 4)
    raw_codes = nb * c_stride
    codes_sec = (align64(raw_codes) + nb * 2) if has_aux else raw_codes
    off += align64(codes_sec)
    off += align64(n_scales * sc_elem)
    return off


def scar_e8h_hamming84_mask(h4: int) -> int:
    return (
        (0x1E if (h4 & 1) else 0)
        ^ (0x2D if (h4 & 2) else 0)
        ^ (0x4B if (h4 & 4) else 0)
        ^ (0x87 if (h4 & 8) else 0)
    )


def scar_e8h_decode_orbit_pack(pk: int, is_10b: bool = False) -> Tuple[float, ...]:
    """
    Single-source Construction-A E8H / E8H10 orbit pack decoder (1:1 mirror of
    `scar_core_e8h_decode_octad_f32` / `scar_core_e8h10_decode_pack_octad_f32`):
      - `pk == 0xFFFF` is ALWAYS exact 0x00 vacuum `(0.0,)*8`.
      - 2-bit digit mapping: `(1, -3, 5, -7)` for E8H10 (`is_10b=True`) vs `(1, -3, 5, 0)` for E8H (`is_10b=False`),
        multiplied by exact `0.5`!
    """
    pk_u16 = int(pk) & 0xFFFF
    if pk_u16 == 0xFFFF:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    d2s = (1.0, -3.0, 5.0, -7.0) if is_10b else (1.0, -3.0, 5.0, 0.0)
    return tuple(0.5 * d2s[(pk_u16 >> (k * 2)) & 3] for k in range(8))


def scar_e8h_rm13_signs() -> Tuple[Tuple[float, ...], ...]:
    """Single-source 16x8 RM(1,3) Hamming(8,4) sign rows (+1.0 / -1.0) derived from `scar_e8h_hamming84_mask`."""
    rows: List[Tuple[float, ...]] = []
    for h4 in range(16):
        hm = scar_e8h_hamming84_mask(h4)
        rows.append(tuple(-1.0 if ((hm >> k) & 1) else 1.0 for k in range(8)))
    return tuple(rows)


def scar_sci2d_fwht_wide_width(cols: int) -> int:
    if cols > 0 and (cols % 1024) == 0:
        return 1024
    if cols > 0 and (cols % 512) == 0:
        return 512
    return 0


def align64(n: int) -> int:
    return (n + 63) & ~63


def scar_rademacher0_signs(width: int) -> List[float]:
    """Exact mirror of scar_core_rademacher0_sign(0..width-1) (used by SC2DSCAR v2 when FWHT_WIDE)."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    out: List[float] = []
    for idx in range(width):
        x = (idx * 0xD1B54A32D192ED03) & mask64
        x = (x + 0x9E3779B97F4A7C15) & mask64
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
        h = (x ^ (x >> 31)) & mask64
        out.append(-1.0 if (h & 1) else 1.0)
    return out


def _py_fwht64(vals: Sequence[float]) -> List[float]:
    """Stdlib orthonormal FWHT-64 helper (used exclusively by run_bridge_self_test for 64-col parity)."""
    row = [float(x) for x in vals]
    h = 1
    while h < 64:
        for i in range(0, 64, h * 2):
            for j in range(i, i + h):
                a, b = row[j], row[j + h]
                row[j] = a + b
                row[j + h] = a - b
        h *= 2
    return [x * 0.125 for x in row]


def free_disk_gib(path: Optional[str] = None) -> float:
    if path is None:
        target = "/content" if os.path.isdir("/content") else "."
    else:
        p = Path(path).resolve()
        while not p.exists() and p != p.parent:
            p = p.parent
        target = str(p) if p.exists() else "."
    return shutil.disk_usage(target).free / (1024 ** 3)


def purge_hf_xet_cache(tag: str = "Colab") -> float:
    """Purge ~10-16 GiB HF Xet transfer cache immediately after download (safe while hub snapshot stays!)."""
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    xet_dir = os.environ.get("HF_XET_CACHE") or os.path.join(hf_home, "xet")
    if xet_dir and os.path.isdir(xet_dir):
        print(f"[{tag}] Purging HF Xet cache at {xet_dir} ...")
        shutil.rmtree(xet_dir, ignore_errors=True)
    return free_disk_gib()


def purge_hf_hub_cache(tag: str = "Colab") -> float:
    """
    Free ~106-120 GiB HuggingFace hub + Xet caches cleanly to prevent Colab disk ENOSPC.
    Checks HF_HUB_CACHE / HUGGINGFACE_HUB_CACHE / HF_XET_CACHE / HF_HOME in canonical priority order.
    """
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    hub_dir = (
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or os.path.join(hf_home, "hub")
    )
    if hub_dir and os.path.isdir(hub_dir):
        print(f"[{tag}] Purging HF hub cache at {hub_dir} to free disk space...")
        shutil.rmtree(hub_dir, ignore_errors=True)
    free_gb = purge_hf_xet_cache(tag=tag)
    print(f"[{tag}] Free disk after cache purge: {free_gb:.1f} GiB")
    return free_gb


def verify_drive_mount(drive_dir: str, tag: str = "Colab") -> bool:
    """
    Fail-fast check that `/content/drive` is genuinely mounted when targeting Google Drive.
    Returns True if `drive_dir` resides on Colab DriveFS (`/content/drive/...`), False otherwise.
    """
    if not drive_dir:
        return False
    real_d = os.path.realpath(drive_dir)
    abs_d = os.path.abspath(drive_dir)
    is_drive_fuse = (
        real_d == "/content/drive" or real_d.startswith("/content/drive/")
        or abs_d == "/content/drive" or abs_d.startswith("/content/drive/")
    )
    if is_drive_fuse and not os.path.ismount("/content/drive"):
        raise RuntimeError(
            f"[{tag}] Google Drive target '{drive_dir}' requested, but /content/drive is NOT mounted! "
            "Run `from google.colab import drive; drive.mount('/content/drive')` first."
        )
    return is_drive_fuse


def backup_files_to_drive(paths: Sequence[str], drive_dir: str, tag: str = "Colab") -> None:
    """
    Back up files/directories to Google Drive (or local POSIX destination):
      - Fails fast if `/content/drive/...` (including via symlinks) is requested while Drive is NOT mounted.
      - Checks destination `drive_dir` free quota via `shutil.disk_usage` and local staging space on DriveFS.
      - Guards against symlink/bind-mount self-copy via `os.path.samefile`.
      - Writes directly + calls `os.fsync` on DriveFS FUSE (avoids double-uploading/trashing `.tmp_copy`);
        uses atomic `tmp -> os.replace` on local POSIX filesystems.
    """
    if not drive_dir:
        return
    is_drive_fuse = verify_drive_mount(drive_dir, tag=tag)
    os.makedirs(drive_dir, exist_ok=True)
    items: List[Tuple[str, str, int]] = []
    for src_p in paths:
        if os.path.isdir(src_p):
            sub_dst = os.path.join(drive_dir, os.path.basename(os.path.abspath(src_p)))
            os.makedirs(sub_dst, exist_ok=True)
            for fn in sorted(os.listdir(src_p)):
                fp = os.path.join(src_p, fn)
                dp = os.path.join(sub_dst, fn)
                if os.path.isfile(fp) and not (os.path.exists(dp) and os.path.samefile(fp, dp)):
                    items.append((fp, dp, os.path.getsize(fp)))
        elif os.path.isfile(src_p):
            dp = os.path.join(drive_dir, os.path.basename(os.path.abspath(src_p)))
            if not (os.path.exists(dp) and os.path.samefile(src_p, dp)):
                items.append((src_p, dp, os.path.getsize(src_p)))

    if not items:
        print(f"[{tag}] Google Drive backup: all target files already in place at {drive_dir}.")
        return

    total_gb = sum(sz for _, _, sz in items) / (1024 ** 3)
    dst_free_gb = free_disk_gib(drive_dir)
    if dst_free_gb < total_gb + 1.0:
        raise RuntimeError(
            f"[{tag}] Insufficient free space on backup target '{drive_dir}': "
            f"{dst_free_gb:.2f} GiB free < {total_gb + 1.0:.2f} GiB needed ({len(items)} files)!"
        )
    if is_drive_fuse:
        local_free_gb = free_disk_gib()
        if local_free_gb < total_gb + 2.0:
            print(
                f"[{tag}] WARNING: local disk {local_free_gb:.1f} GiB is tight for DriveFS staging buffer "
                f"({total_gb:.2f} GiB across {len(items)} files)!"
            )
    copied = 0
    for src_p, dst_p, sz in items:
        print(f"[{tag}] Backing up {os.path.basename(src_p)} ({sz / (1024 ** 3):.2f} GiB) -> {dst_p} ...")
        if is_drive_fuse:
            shutil.copy2(src_p, dst_p)
            try:
                fd = os.open(dst_p, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
            copied += 1
        else:
            tmp_dst = dst_p + ".tmp_copy"
            try:
                shutil.copy2(src_p, tmp_dst)
                os.replace(tmp_dst, dst_p)
                copied += 1
            except BaseException:
                if os.path.exists(tmp_dst):
                    try:
                        os.remove(tmp_dst)
                    except OSError:
                        pass
                raise
    print(f"[{tag}] Google Drive backup COMPLETE ({total_gb:.2f} GiB across {copied} files)!")
    if is_drive_fuse and copied > 0:
        print(f"[{tag}] IMPORTANT: Run `from google.colab import drive; drive.flush_and_unmount()` before disconnecting Colab so DriveFS finishes background uploads!")


# =============================================================================
# Exact ctypes ABI Structs (asserted sizes against C11 LP64 headers)
# =============================================================================

class ScarMmapView(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("byte_len", ctypes.c_size_t),
        ("fd", ctypes.c_int),
        ("writable", ctypes.c_int),
    ]


class ScarContainerHeaderV6(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("version", ctypes.c_uint32),
        ("codec_mode", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("orig_numel", ctypes.c_uint32),
        ("num_spikes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("global_scale_2e", ctypes.c_float),
        ("codes_offset", ctypes.c_uint32),
        ("max_rel_err", ctypes.c_float),
        ("scales_offset", ctypes.c_uint32),
        ("masks_offset", ctypes.c_uint32),
        ("spikes_offset", ctypes.c_uint32),
        ("payload_crc32", ctypes.c_uint32),
        ("hdr_crc32", ctypes.c_uint32),
    ]


class ScarV6Scar2DHeader(ctypes.Structure):
    _fields_ = [
        ("magic2d", ctypes.c_char * 8),
        ("version2d", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("scar_rank", ctypes.c_uint32),
        ("gamma_scar", ctypes.c_float),
        ("deq_offset", ctypes.c_uint32),
        ("ta_offset", ctypes.c_uint32),
        ("tb_offset", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 6),
    ]


class ScarSci2DPrecomputedSpec(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("codec_mode", ctypes.c_uint32),
        ("subflags2d", ctypes.c_uint32),
        ("scar_rank", ctypes.c_uint32),
        ("row_m_f16", ctypes.c_void_p),
        ("row_exp2", ctypes.c_void_p),
        ("col_m_f16", ctypes.c_void_p),
        ("col_exp2", ctypes.c_void_p),
        ("codes_u8", ctypes.c_void_p),
        ("e8_shells_u16", ctypes.c_void_p),
        ("block_scales", ctypes.c_void_p),
        ("gamma_ranks", ctypes.c_void_p),
        ("ta_slab", ctypes.c_void_p),
        ("tb_slab", ctypes.c_void_p),
        ("num_col_spikes", ctypes.c_uint32),
        ("col_spike_ids", ctypes.c_void_p),
        ("col_spike_vals_f16", ctypes.c_void_p),
    ]


class ScarSci2DExtConfig(ctypes.Structure):
    _fields_ = [
        ("codec_mode", ctypes.c_uint32),
        ("use_fp16_scales", ctypes.c_uint32),
        ("use_e8_multishell", ctypes.c_uint32),
        ("use_fwht_wide", ctypes.c_uint32),
        ("scar_rank", ctypes.c_uint32),
        ("use_int4_scar", ctypes.c_uint32),
        ("num_col_spikes", ctypes.c_uint32),
        ("col_importance_opt", ctypes.c_void_p),
        ("col_imp_alpha", ctypes.c_float),
        ("coupled_scar_passes", ctypes.c_uint32),
    ]


class ScarQw4HeaderV1(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("d_model", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("moe_top_k", ctypes.c_uint32),
        ("num_descriptors", ctypes.c_uint32),
        ("desc_offset", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("payload_crc32", ctypes.c_uint32),
        ("hdr_crc32", ctypes.c_uint32),
    ]


class ScarQw4TensorDescV1(ctypes.Structure):
    _fields_ = [
        ("tensor_id", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("sub_id", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("aux0", ctypes.c_uint32),
        ("tensor_crc32", ctypes.c_uint32),
        ("byte_offset", ctypes.c_uint64),
        ("byte_len", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class ScarMoeSlabHeaderV1(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("num_entries", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("has_shared", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("entries_offset", ctypes.c_uint32),
        ("slab_bytes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 8),
    ]


class ScarMoeExpertEntry(ctypes.Structure):
    _fields_ = [
        ("expert_id", ctypes.c_uint32),
        ("proj_kind", ctypes.c_uint32),
        ("rel_offset", ctypes.c_uint32),
        ("byte_len", ctypes.c_uint32),
    ]


class ScarMoeSlabEntryInput(ctypes.Structure):
    _fields_ = [
        ("expert_id", ctypes.c_uint32),
        ("proj_kind", ctypes.c_uint32),
        ("blob", ctypes.c_void_p),
        ("byte_len", ctypes.c_uint32),
    ]


class ScarQw4View(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("byte_len", ctypes.c_size_t),
        ("hdr", ScarQw4HeaderV1),
        ("descs_ptr", ctypes.c_void_p),
    ]


class ScarQw4StreamWriter(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("tmp_path", ctypes.c_char * 1024),
        ("dst_path", ctypes.c_char * 1024),
        ("hdr", ScarQw4HeaderV1),
        ("descs", ctypes.c_void_p),
        ("desc_cap", ctypes.c_uint32),
        ("desc_count", ctypes.c_uint32),
        ("cur_offset", ctypes.c_uint64),
        ("running_payload_crc", ctypes.c_uint32),
    ]


assert ctypes.sizeof(ScarContainerHeaderV6) == 64
assert ctypes.sizeof(ScarV6Scar2DHeader) == 64
assert ctypes.sizeof(ScarQw4HeaderV1) == 64
assert ctypes.sizeof(ScarQw4TensorDescV1) == 64
assert ctypes.sizeof(ScarMoeSlabHeaderV1) == 64
assert ctypes.sizeof(ScarMoeExpertEntry) == 16
if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert ctypes.sizeof(ScarMmapView) == 24
    assert ctypes.sizeof(ScarSci2DPrecomputedSpec) == 128
    assert ctypes.sizeof(ScarSci2DExtConfig) == 48
    assert ctypes.sizeof(ScarMoeSlabEntryInput) == 24
    assert ctypes.sizeof(ScarQw4View) == 88
    assert ctypes.sizeof(ScarQw4StreamWriter) == 2152


# =============================================================================
# Qwen4 Tensor Classifier (1:1 mirror of scar_qw4_convert.c:qw4_classify_tensor)
# =============================================================================

_ROOT_TENSOR_MAP: Dict[str, Tuple[str, int]] = {
    "embed_tokens.weight": ("SC2D", SCAR_QW4_SUB_EMBED_TOKENS),
    "norm.weight": ("RAW_F32", SCAR_QW4_SUB_FINAL_NORM),
    "lm_head.weight": ("SC2D", SCAR_QW4_SUB_LM_HEAD),
    "hyper_connection_mixer.hc_norm.weight": ("RAW_F32", SCAR_QW4_SUB_FINAL_HC_NORM),
    "hyper_connection_mixer.input_mix_weight_down.weight": ("SC2D", SCAR_QW4_SUB_FINAL_HC_DOWN),
    "hyper_connection_mixer.input_mix_weight_up.weight": ("SC2D", SCAR_QW4_SUB_FINAL_HC_UP),
}

_LAYER_TENSOR_MAP: Dict[str, Tuple[str, int]] = {
    "input_layernorm.weight": ("RAW_F32", SCAR_QW4_SUB_INPUT_NORM),
    "post_attention_layernorm.weight": ("RAW_F32", SCAR_QW4_SUB_POST_ATTN_NORM),
    "hc_attn.norm.weight": ("RAW_F32", SCAR_QW4_SUB_HC_ATTN_NORM),
    "attn_hc.norm.weight": ("RAW_F32", SCAR_QW4_SUB_HC_ATTN_NORM),
    "attn_hyper_connection.hc_norm.weight": ("RAW_F32", SCAR_QW4_SUB_HC_ATTN_NORM),
    "hc_attn.down.weight": ("SC2D", SCAR_QW4_SUB_HC_ATTN_DOWN),
    "attn_hc.down.weight": ("SC2D", SCAR_QW4_SUB_HC_ATTN_DOWN),
    "attn_hyper_connection.input_mix_weight_down.weight": ("SC2D", SCAR_QW4_SUB_HC_ATTN_DOWN),
    "hc_attn.up.weight": ("SC2D", SCAR_QW4_SUB_HC_ATTN_UP),
    "attn_hc.up.weight": ("SC2D", SCAR_QW4_SUB_HC_ATTN_UP),
    "attn_hyper_connection.input_mix_weight_up.weight": ("SC2D", SCAR_QW4_SUB_HC_ATTN_UP),
    "hc_attn.inject.weight": ("RAW_F16", SCAR_QW4_SUB_HC_ATTN_INJECT),
    "attn_hc.inject.weight": ("RAW_F16", SCAR_QW4_SUB_HC_ATTN_INJECT),
    "attn_hyper_connection.block_inject_weight.weight": ("RAW_F16", SCAR_QW4_SUB_HC_ATTN_INJECT),
    "hc_mlp.norm.weight": ("RAW_F32", SCAR_QW4_SUB_HC_MLP_NORM),
    "mlp_hc.norm.weight": ("RAW_F32", SCAR_QW4_SUB_HC_MLP_NORM),
    "mlp_hyper_connection.hc_norm.weight": ("RAW_F32", SCAR_QW4_SUB_HC_MLP_NORM),
    "hc_mlp.down.weight": ("SC2D", SCAR_QW4_SUB_HC_MLP_DOWN),
    "mlp_hc.down.weight": ("SC2D", SCAR_QW4_SUB_HC_MLP_DOWN),
    "mlp_hyper_connection.input_mix_weight_down.weight": ("SC2D", SCAR_QW4_SUB_HC_MLP_DOWN),
    "hc_mlp.up.weight": ("SC2D", SCAR_QW4_SUB_HC_MLP_UP),
    "mlp_hc.up.weight": ("SC2D", SCAR_QW4_SUB_HC_MLP_UP),
    "mlp_hyper_connection.input_mix_weight_up.weight": ("SC2D", SCAR_QW4_SUB_HC_MLP_UP),
    "hc_mlp.inject.weight": ("RAW_F16", SCAR_QW4_SUB_HC_MLP_INJECT),
    "mlp_hc.inject.weight": ("RAW_F16", SCAR_QW4_SUB_HC_MLP_INJECT),
    "mlp_hyper_connection.block_inject_weight.weight": ("RAW_F16", SCAR_QW4_SUB_HC_MLP_INJECT),
    "linear_attn.in_proj_qkv.weight": ("SC2D", SCAR_QW4_SUB_DN_IN_QKV),
    "linear_attn.in_proj_z.weight": ("SC2D", SCAR_QW4_SUB_DN_IN_Z),
    "linear_attn.in_proj_a.weight": ("SC2D", SCAR_QW4_SUB_DN_IN_A),
    "linear_attn.in_proj_b.weight": ("SC2D", SCAR_QW4_SUB_DN_IN_B),
    "linear_attn.conv1d.weight": ("RAW_F16", SCAR_QW4_SUB_DN_CONV1D),
    "linear_attn.A_log": ("RAW_F32", SCAR_QW4_SUB_DN_A_LOG),
    "linear_attn.dt_bias": ("RAW_F32", SCAR_QW4_SUB_DN_DT_BIAS),
    "linear_attn.norm.weight": ("RAW_F32", SCAR_QW4_SUB_DN_NORM),
    "linear_attn.out_proj.weight": ("SC2D", SCAR_QW4_SUB_DN_OUT_PROJ),
    "self_attn.q_proj.weight": ("SC2D", SCAR_QW4_SUB_QSA_Q_PROJ),
    "self_attn.k_proj.weight": ("SC2D", SCAR_QW4_SUB_QSA_K_PROJ),
    "self_attn.v_proj.weight": ("SC2D", SCAR_QW4_SUB_QSA_V_PROJ),
    "self_attn.o_proj.weight": ("SC2D", SCAR_QW4_SUB_QSA_O_PROJ),
    "self_attn.q_norm.weight": ("RAW_F32", SCAR_QW4_SUB_QSA_Q_NORM),
    "self_attn.k_norm.weight": ("RAW_F32", SCAR_QW4_SUB_QSA_K_NORM),
    "mlp.gate.weight": ("RAW_F16", SCAR_QW4_SUB_MOE_GATE),
    "mlp.shared_expert_gate.weight": ("RAW_F16", SCAR_QW4_SUB_MOE_SHARED_GATE),
    "mlp.experts.gate_up_proj": ("MOE_3D_GATE_UP", SCAR_QW4_SUB_MOE_SLAB),
    "mlp.experts.gate_up_proj.weight": ("MOE_3D_GATE_UP", SCAR_QW4_SUB_MOE_SLAB),
    "mlp.experts.down_proj": ("MOE_3D_DOWN", SCAR_QW4_SUB_MOE_SLAB),
    "mlp.experts.down_proj.weight": ("MOE_3D_DOWN", SCAR_QW4_SUB_MOE_SLAB),
    "mlp.shared_expert.gate_proj.weight": ("MOE_SHARED_GATE", SCAR_QW4_SUB_MOE_SLAB),
    "mlp.shared_expert.up_proj.weight": ("MOE_SHARED_UP", SCAR_QW4_SUB_MOE_SLAB),
    "mlp.shared_expert.down_proj.weight": ("MOE_SHARED_DOWN", SCAR_QW4_SUB_MOE_SLAB),
}


def classify_qwen4_tensor(raw_name: str, num_layers: int) -> Tuple[str, int, int, int]:
    """
    Classify a safetensors weight name identically to scar_qw4_convert.c.
    Returns (action, layer_idx, sub_id, aux_idx).
    Raises ValueError on FP8 .weight_scale_inv (fail-closed).
    """
    if raw_name.endswith(".weight_scale_inv"):
        raise ValueError(f"Unsupported FP8 scale tensor (fail-closed): {raw_name}")
    if (
        raw_name.startswith("visual.")
        or raw_name.startswith("model.visual.")
        or raw_name.startswith("mtp.")
        or ".indexer." in raw_name
    ):
        return ("DROP", SCAR_QW4_ROOT_LAYER, 0, 0)

    p = raw_name
    if p.startswith("model.language_model."):
        p = p[len("model.language_model."):]
    elif p.startswith("model."):
        p = p[len("model."):]

    if p in _ROOT_TENSOR_MAP:
        act, sub_id = _ROOT_TENSOR_MAP[p]
        return (act, SCAR_QW4_ROOT_LAYER, sub_id, 0)

    if not p.startswith("layers."):
        return ("UNKNOWN", SCAR_QW4_ROOT_LAYER, 0, 0)

    rem = p[len("layers."):]
    dot = rem.find(".")
    if dot <= 0 or not rem[:dot].isdigit():
        return ("UNKNOWN", SCAR_QW4_ROOT_LAYER, 0, 0)
    layer_idx = int(rem[:dot])
    if layer_idx < 0 or layer_idx >= num_layers:
        return ("UNKNOWN", SCAR_QW4_ROOT_LAYER, 0, 0)
    rest = rem[dot + 1:]

    if rest in _LAYER_TENSOR_MAP:
        act, sub_id = _LAYER_TENSOR_MAP[rest]
        return (act, layer_idx, sub_id, 0)

    if rest.startswith("mlp.experts."):
        erem = rest[len("mlp.experts."):]
        edot = erem.find(".")
        if edot > 0 and erem[:edot].isdigit():
            eid = int(erem[:edot])
            erest = erem[edot + 1:]
            if erest == "gate_up_proj.weight":
                return ("MOE_2D_GATE_UP", layer_idx, SCAR_QW4_SUB_MOE_SLAB, eid)
            if erest == "down_proj.weight":
                return ("MOE_2D_DOWN", layer_idx, SCAR_QW4_SUB_MOE_SLAB, eid)

    if rest.startswith("ple.") or rest.startswith("engram."):
        pr = rest[4:] if rest.startswith("ple.") else rest[7:]
        ple_map = {
            "key_proj.weight": ("SC2D", SCAR_QW4_SUB_PLE_KEY_PROJ),
            "value_proj.weight": ("SC2D", SCAR_QW4_SUB_PLE_VALUE_PROJ),
            "conv1d.weight": ("RAW_F16", SCAR_QW4_SUB_PLE_CONV1D),
            "short_conv.weight": ("RAW_F16", SCAR_QW4_SUB_PLE_CONV1D),
            "norm_key.weight": ("RAW_F32", SCAR_QW4_SUB_PLE_NORM_KEY),
            "norm_query.weight": ("RAW_F32", SCAR_QW4_SUB_PLE_NORM_QUERY),
            "norm_conv.weight": ("RAW_F32", SCAR_QW4_SUB_PLE_NORM_CONV),
        }
        if pr in ple_map:
            act, sub_id = ple_map[pr]
            return (act, layer_idx, sub_id, 0)
        pe = pr[len("ple_embedding."):] if pr.startswith("ple_embedding.") else pr
        if pe.startswith("ngram_embedding.shard_") and pe.endswith(".weight"):
            sid_s = pe[len("ngram_embedding.shard_"):-len(".weight")]
            if sid_s.isdigit() and int(sid_s) < SCAR_QW4_MAX_PLE_SHARDS:
                return ("PLE_SHARD", layer_idx, 0, int(sid_s))
        if pe == "ngram_embedding.weight":
            return ("PLE_SHARD", layer_idx, 0, 0)
        if pe in ("layer_multipliers", "multipliers"):
            return ("RAW_I64", layer_idx, SCAR_QW4_SUB_PLE_MULTIPLIERS, 0)
        if pe in ("ngram_heads_offsets", "head_offsets"):
            return ("RAW_I64", layer_idx, SCAR_QW4_SUB_PLE_HEAD_OFFSETS, 0)
        if pe in ("ngram_heads_vocab_sizes", "head_vocab_sizes"):
            return ("RAW_I64", layer_idx, SCAR_QW4_SUB_PLE_HEAD_VOCABS, 0)

    return ("UNKNOWN", layer_idx, 0, 0)


# =============================================================================
# Zero-Copy ctypes Pointer & Finite FP16 Serialization Helpers (stdlib-safe)
# =============================================================================

def float_to_f16_finite_u16(val: float) -> int:
    """Finite IEEE-754 float -> uint16 FP16 bits (clamps >65504, NaN/Inf/-0.0 -> +0.0)."""
    if not math.isfinite(val) or val == 0.0:
        return 0
    if val > SCAR_FP16_MAX_F32:
        val = SCAR_FP16_MAX_F32
    elif val < -SCAR_FP16_MAX_F32:
        val = -SCAR_FP16_MAX_F32
    h = struct.unpack("<H", struct.pack("<e", val))[0]
    if (h & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK:
        return SCAR_FP16_POS_MAX_BITS if val >= 0.0 else SCAR_FP16_NEG_MAX_BITS
    if (h & SCAR_FP16_ABS_MASK) == 0:
        return 0
    return h


def f32_seq_to_le16_finite_bytes(vals: Sequence[float]) -> bytes:
    out = array.array("H", (float_to_f16_finite_u16(float(v)) for v in vals))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_py_get_buffer = ctypes.pythonapi.PyObject_GetBuffer
_py_get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
_py_get_buffer.restype = ctypes.c_int

_py_release_buffer = ctypes.pythonapi.PyBuffer_Release
_py_release_buffer.argtypes = [ctypes.POINTER(_PyBuffer)]
_py_release_buffer.restype = None


class _PinnedPyBuf:
    """Zero-copy buffer protocol pin (shutdown-safe cached release & byref callables)."""

    __slots__ = ("_pb", "_pinned", "_release", "_byref", "addr")

    def __init__(self, obj: Any):
        self._pb = _PyBuffer()
        self._pinned = False
        self._release = _py_release_buffer
        self._byref = ctypes.byref
        rc = _py_get_buffer(obj, self._byref(self._pb), 0)
        if rc != 0:
            raise BufferError(f"PyObject_GetBuffer failed for {type(obj)}")
        self._pinned = True
        self.addr = int(self._pb.buf or 0)

    def release(self) -> None:
        if self._pinned:
            self._pinned = False
            rel = self._release
            byref_fn = self._byref
            if rel is not None and byref_fn is not None:
                rel(byref_fn(self._pb))

    def __del__(self) -> None:
        self.release()


def _release_keep(keep: Any) -> None:
    """Deterministically release any `_PinnedPyBuf` export before raising so caller `memoryview.release()` never hits BufferError."""
    if isinstance(keep, tuple) and len(keep) == 2 and isinstance(keep[1], _PinnedPyBuf):
        keep[1].release()


def _buf_nbytes(obj: Any) -> Optional[int]:
    """Return exact byte size for Python buffer-like objects (None for raw int address or None)."""
    if obj is None or isinstance(obj, int):
        return None
    if isinstance(obj, memoryview):
        return obj.nbytes
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, array.array):
        return obj.buffer_info()[1] * obj.itemsize
    if hasattr(obj, "numel") and hasattr(obj, "element_size"):
        return int(obj.numel() * obj.element_size())
    if hasattr(obj, "nbytes"):
        return int(obj.nbytes)
    if isinstance(obj, ctypes.Array):
        return ctypes.sizeof(obj)
    return None


def _as_c_ptr(obj: Any) -> Tuple[int, Any]:
    """Zero-copy (address, keepalive_ref) for bytes/bytearray/memoryview/ctypes/array/numpy/torch/int_ptr."""
    if obj is None:
        return (0, None)
    if isinstance(obj, int):
        return (obj, None)
    if isinstance(obj, ctypes.Array):
        return (ctypes.addressof(obj), obj)
    if isinstance(obj, bytes):
        cp = ctypes.c_char_p(obj)
        return (ctypes.cast(cp, ctypes.c_void_p).value or 0, (obj, cp))
    if isinstance(obj, bytearray):
        if len(obj) == 0:
            return (0, obj)
        arr = (ctypes.c_char * len(obj)).from_buffer(obj)
        return (ctypes.addressof(arr), (obj, arr))
    if isinstance(obj, memoryview):
        if obj.nbytes == 0:
            return (0, obj)
        if obj.c_contiguous:
            pin = _PinnedPyBuf(obj)
            return (pin.addr, (obj, pin))
        b = obj.tobytes()
        cp = ctypes.c_char_p(b)
        return (ctypes.cast(cp, ctypes.c_void_p).value or 0, (b, cp))
    if isinstance(obj, array.array):
        addr, _ = obj.buffer_info()
        return (addr, obj)
    if hasattr(obj, "data_ptr") and hasattr(obj, "is_contiguous"):
        t = obj.detach().cpu().contiguous()
        return (int(t.data_ptr()), t)
    if hasattr(obj, "ctypes") and hasattr(obj, "flags"):
        arr = obj if obj.flags["C_CONTIGUOUS"] else obj.copy(order="C")
        return (int(arr.ctypes.data), arr)
    raise TypeError(f"Unsupported buffer type for ctypes bridge: {type(obj)}")


# =============================================================================
# libscar_{core,codec,qw4} Bridge
# =============================================================================

class _ModularLibProxy:
    """Routes each ctypes symbol to its exact owning shared library (macOS two-level namespace + Linux ELF safe)."""

    def __init__(self, core_lib: ctypes.CDLL, codec_lib: ctypes.CDLL, qw4_lib: ctypes.CDLL):
        self._libs = (qw4_lib, codec_lib, core_lib)
        self._cache: Dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        for h in self._libs:
            try:
                fn = h[name]
            except AttributeError:
                continue
            self._cache[name] = fn
            return fn
        raise AttributeError(f"Symbol '{name}' not found in libscar_{{qw4,codec,core}}")


class ScarCodecLib:
    def __init__(self, lib_path: Optional[str] = None):
        ext = "dylib" if sys.platform == "darwin" else "so"
        alt_ext = "so" if ext == "dylib" else "dylib"

        candidate_dirs: List[Path] = []
        if lib_path is None:
            _self_resolved = Path(__file__).resolve()
            _cwd_resolved = Path.cwd().resolve()
            _search_roots = list(_self_resolved.parents) + [_cwd_resolved, *_cwd_resolved.parents]
            _fallback_root = _self_resolved.parents[min(2, len(_self_resolved.parents) - 1)]
            repo_root = next(
                (p for p in _search_roots if (p / "native" / "Makefile").is_file()),
                _fallback_root,
            )
            candidate_dirs.append(repo_root / "native" / "build")
        else:
            p = Path(lib_path)
            if p.is_dir():
                candidate_dirs.append(p)
            elif p.is_file():
                candidate_dirs.append(p.parent)
                resolved_parent = p.resolve().parent
                if resolved_parent != p.parent:
                    candidate_dirs.append(resolved_parent)
            else:
                raise FileNotFoundError(
                    f"Scar native shared library path not found: {lib_path}. "
                    "Build via `make -C native CC=gcc build/libscar_qw4.so`."
                )

        p_core = p_codec = p_qw4 = None
        for d in candidate_dirs:
            for e in (ext, alt_ext):
                c0 = d / f"libscar_core.{e}"
                c1 = d / f"libscar_codec.{e}"
                c2 = d / f"libscar_qw4.{e}"
                if c0.is_file() and c1.is_file() and c2.is_file():
                    p_core, p_codec, p_qw4 = c0, c1, c2
                    break
            if p_core is not None:
                break

        if p_core is not None and p_codec is not None and p_qw4 is not None:
            # Topological load order (core -> codec -> qw4) with absolute paths for glibc dlopen($ORIGIN)
            ap_core  = os.path.abspath(str(p_core))
            ap_codec = os.path.abspath(str(p_codec))
            ap_qw4   = os.path.abspath(str(p_qw4))
            self._core_lib  = ctypes.CDLL(ap_core)
            self._codec_lib = ctypes.CDLL(ap_codec)
            self._qw4_lib   = ctypes.CDLL(ap_qw4)
            self.lib_path   = ap_qw4
            lib: Any = _ModularLibProxy(self._core_lib, self._codec_lib, self._qw4_lib)
        else:
            raise FileNotFoundError(
                "Modular native libraries (libscar_core, libscar_codec, libscar_qw4) not found in "
                f"{candidate_dirs[0]}. Build them first via `make -C native CC=gcc build/libscar_qw4.so`."
            )
        self.lib = lib

        # Core/Codec/Qw4 single-source runtime queries & tables (Frente D Python<->C11 DRY!)
        lib.scar_runtime_v1_enabled.argtypes = []
        lib.scar_runtime_v1_enabled.restype = ctypes.c_int

        lib.scar_get_canonical_e8_lut.argtypes = []
        lib.scar_get_canonical_e8_lut.restype = ctypes.POINTER(ctypes.c_float)

        lib.scar_sci_build_default_signs64.argtypes = [ctypes.c_void_p]
        lib.scar_sci_build_default_signs64.restype = None

        lib.scar_qw4_validate_moe_slab.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ScarMoeSlabHeaderV1)]
        lib.scar_qw4_validate_moe_slab.restype = ctypes.c_int

        self._v1_enabled: bool = bool(lib.scar_runtime_v1_enabled())

        # scar_mmap_open / scar_mmap_close (true read-only MAP_PRIVATE zero-copy!)
        lib.scar_mmap_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ScarMmapView)]
        lib.scar_mmap_open.restype = ctypes.c_int
        lib.scar_mmap_close.argtypes = [ctypes.POINTER(ScarMmapView)]
        lib.scar_mmap_close.restype = None

        # scar_fwht_wide_inplace_f32
        lib.scar_fwht_wide_inplace_f32.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.scar_fwht_wide_inplace_f32.restype = ctypes.c_int

        # scar_sci2d_*
        lib.scar_sci2d_pack_precomputed_to_buf.argtypes = [
            ctypes.POINTER(ScarSci2DPrecomputedSpec), ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.scar_sci2d_pack_precomputed_to_buf.restype = ctypes.c_size_t

        lib.scar_sci2d_default_ext_config.argtypes = [
            ctypes.POINTER(ScarSci2DExtConfig), ctypes.c_uint32,
        ]
        lib.scar_sci2d_default_ext_config.restype = None

        lib.scar_sci2d_encode_extended_to_buf.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ScarSci2DExtConfig), ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.scar_sci2d_encode_extended_to_buf.restype = ctypes.c_size_t

        lib.scar_sci2d_decode_from_buf.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.scar_sci2d_decode_from_buf.restype = ctypes.c_size_t

        # scar_qw4_*
        lib.scar_qw4_pack_moe_slab_to_buf.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ScarMoeSlabEntryInput), ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.scar_qw4_pack_moe_slab_to_buf.restype = ctypes.c_size_t

        lib.scar_qw4_validate_raw_tensor_bytes.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.scar_qw4_validate_raw_tensor_bytes.restype = ctypes.c_int

        lib.scar_qw4_view_bind.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ScarQw4View),
        ]
        lib.scar_qw4_view_bind.restype = ctypes.c_int

        lib.scar_qw4_view_get_desc.argtypes = [
            ctypes.POINTER(ScarQw4View), ctypes.c_uint32, ctypes.POINTER(ScarQw4TensorDescV1),
        ]
        lib.scar_qw4_view_get_desc.restype = ctypes.c_int

        lib.scar_qw4_writer_begin.argtypes = [
            ctypes.POINTER(ScarQw4StreamWriter), ctypes.c_char_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.scar_qw4_writer_begin.restype = ctypes.c_int

        lib.scar_qw4_writer_append_tensor.argtypes = [
            ctypes.POINTER(ScarQw4StreamWriter),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint64,
        ]
        lib.scar_qw4_writer_append_tensor.restype = ctypes.c_int

        lib.scar_qw4_writer_commit.argtypes = [ctypes.POINTER(ScarQw4StreamWriter)]
        lib.scar_qw4_writer_commit.restype = ctypes.c_int

        lib.scar_qw4_writer_abort.argtypes = [ctypes.POINTER(ScarQw4StreamWriter)]
        lib.scar_qw4_writer_abort.restype = None

        lib.scar_get_canonical_e8h_orbits_u16.argtypes = []
        lib.scar_get_canonical_e8h_orbits_u16.restype = ctypes.POINTER(ctypes.c_uint16)

        lib.scar_get_canonical_e8h10_orbits_u16.argtypes = []
        lib.scar_get_canonical_e8h10_orbits_u16.restype = ctypes.POINTER(ctypes.c_uint16)

    def extract_canonical_e8h_orbits_u16(self) -> List[int]:
        """Pull the exact single-source 256-entry Construction-A E8H orbit table from libscar_codec (0=0xFFFF vacuum)."""
        ptr = self.lib.scar_get_canonical_e8h_orbits_u16()
        return [int(ptr[i]) for i in range(256)]

    def extract_canonical_e8h10_orbits_u16(self) -> List[int]:
        """Pull the exact single-source 1024-entry S8-isotropic E8H-10b orbit table & verify golden ABI CRC32."""
        ptr = self.lib.scar_get_canonical_e8h10_orbits_u16()
        out = [int(ptr[i]) for i in range(SCAR_E8H10_LUT_LEN)]
        crc = zlib.crc32(struct.pack(f"<{SCAR_E8H10_LUT_LEN}H", *out)) & 0xFFFFFFFF
        if crc != SCAR_E8H10_GOLDEN_CRC32:
            raise RuntimeError(
                f"Canonical E8H-10b orbit LUT CRC32 mismatch: got 0x{crc:08X}, expected 0x{SCAR_E8H10_GOLDEN_CRC32:08X}"
            )
        return out

    def validate_raw_tensor_bytes(self, data: Any, rows: int, cols: int, kind: int, nbytes: Optional[int] = None) -> None:
        """Fail-closed C11 Law-1 raw-tensor IEEE-754 finiteness + byte-length check (DRY via `_buf_nbytes`)."""
        actual = _buf_nbytes(data)
        if nbytes is not None:
            blen = int(nbytes)
            if blen < 0 or (actual is not None and blen > actual):
                raise ValueError(f"validate_raw_tensor_bytes nbytes={blen} out of bounds for buffer size {actual}")
        elif actual is not None:
            blen = actual
        else:
            raise TypeError(f"Cannot infer byte length for {type(data)}; pass explicit nbytes")
        addr, keep = _as_c_ptr(data)
        try:
            rc = self.lib.scar_qw4_validate_raw_tensor_bytes(addr, blen, rows, cols, kind)
        finally:
            _release_keep(keep)
        if rc != 0:
            raise ValueError(f"scar_qw4_validate_raw_tensor_bytes FAILED (kind={kind}, {rows}x{cols}, bytes={blen})")

    def runtime_v1_enabled(self) -> bool:
        """Return live C11 SCAR_ENABLE_V1 flag from libscar_core (`scar_runtime_v1_enabled`)."""
        return self._v1_enabled

    def is_qw4_codec_enabled(self, codec_mode: int) -> bool:
        """1:1 mirror of `scar_core_qw4_codec_enabled` (`native/include/ai/poc/scar_qw4_math.inc`)."""
        if codec_mode in QW4_ACTIVE_PARETO_CODEC_MODES:
            return True
        if self._v1_enabled and (0 <= int(codec_mode) <= 9):
            return True
        return False

    def assert_qw4_codec_enabled(self, codec_mode: int, ctx: str = "SCARQW41") -> None:
        if not self.is_qw4_codec_enabled(int(codec_mode)):
            raise ValueError(
                f"{ctx}: codec_mode={codec_mode} is disabled under SCAR_ENABLE_V1=0 "
                f"(active Pareto modes: {sorted(QW4_ACTIVE_PARETO_CODEC_MODES)}) — fail-closed!"
            )

    def extract_default_signs64(self) -> List[float]:
        """Pull exact 64-element default Rademacher signs directly from libscar_codec (`scar_sci_build_default_signs64`)."""
        buf = (ctypes.c_float * 64)()
        self.lib.scar_sci_build_default_signs64(ctypes.byref(buf))
        return [float(buf[i]) for i in range(64)]

    def extract_canonical_e8_lut(self) -> List[List[float]]:
        """
        Query the EXACT 241 x 8 Gosset E8 LUT (0x00 vacuum + 240 roots, ||u||^2 = 8)
        directly from libscar_core (`scar_get_canonical_e8_lut`).
        """
        ptr = self.lib.scar_get_canonical_e8_lut()
        if not ptr:
            raise RuntimeError("scar_get_canonical_e8_lut returned NULL")
        lut: List[List[float]] = []
        for c in range(241):
            row = [float(ptr[c * 8 + k]) for k in range(8)]
            norm2 = sum(x * x for x in row)
            if c == 0:
                assert norm2 == 0.0, f"E8 vacuum row 0 non-zero: {norm2}"
            else:
                assert abs(norm2 - 8.0) < 1e-5, f"E8 root {c} norm2={norm2} != 8.0"
            lut.append(row)
        return lut

    def fwht_wide_inplace(self, vals: Sequence[float], width: int) -> List[float]:
        if len(vals) != width:
            raise ValueError(f"fwht_wide_inplace expected len(vals)=={width}, got {len(vals)}")
        arr = (ctypes.c_float * width)(*vals)
        rc = self.lib.scar_fwht_wide_inplace_f32(ctypes.byref(arr), width)
        if rc != 0:
            raise RuntimeError(f"scar_fwht_wide_inplace_f32 failed (width={width}, rc={rc})")
        return [float(arr[i]) for i in range(width)]

    def pack_precomputed_sc2d(
        self,
        rows: int,
        cols: int,
        codec_mode: int,
        subflags2d: int,
        row_m_f16: Any,
        row_exp2: Any,
        col_m_f16: Any,
        col_exp2: Any,
        codes_u8: Any,
        block_scales: Any,
        e8_shells_u16: Any = None,
        scar_rank: int = 0,
        gamma_ranks: Any = None,
        ta_slab: Any = None,
        tb_slab: Any = None,
        num_col_spikes: int = 0,
        col_spike_ids: Any = None,
        col_spike_vals_f16: Any = None,
    ) -> bytearray:
        """Pack precomputed SC2DSCAR v2 directly into a single bytearray (zero dst.raw double-copy!)."""
        if rows <= 0 or cols <= 0:
            raise ValueError(f"pack_precomputed_sc2d invalid shape ({rows}x{cols})")
        bpr = (cols + 63) // 64
        nb = rows * bpr
        c_stride = scar_sci2d_code_stride(codec_mode)
        sc_elem = 2 if (subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) else 4
        if codec_mode in E8H10_CODEC_MODES:
            if ((subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) == 0) or scar_sci2d_fwht_wide_width(cols) == 0:
                raise ValueError(
                    f"pack_precomputed_sc2d E8H_14B_PURE requires FWHT_WIDE and cols%512==0 (got cols={cols}, subflags=0x{subflags2d:x})"
                )
        n_scales = scar_sci2d_scale_count(rows, cols, subflags2d)
        checks = [
            ("row_m_f16", row_m_f16, rows * 2),
            ("row_exp2", row_exp2, rows * 2),
            ("col_m_f16", col_m_f16, cols * 2),
            ("col_exp2", col_exp2, cols * 2),
            ("codes_u8", codes_u8, nb * c_stride),
            ("block_scales", block_scales, n_scales * sc_elem),
        ]
        has_aux = scar_sci2d_has_aux_u16(codec_mode, subflags2d)
        if has_aux and e8_shells_u16 is None:
            raise ValueError(f"pack_precomputed_sc2d codec_mode={codec_mode} requires e8_shells_u16")
        if (not has_aux) and e8_shells_u16 is not None:
            raise ValueError(f"pack_precomputed_sc2d codec_mode={codec_mode} forbids e8_shells_u16")
        if e8_shells_u16 is not None:
            checks.append(("e8_shells_u16", e8_shells_u16, nb * 2))
        if scar_rank > 0:
            has_i4_scar = (subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0
            if has_i4_scar:
                ta_blks = scar_rank * ((cols + 63) // 64)
                tb_blks = scar_rank * ((rows + 63) // 64)
                ta_min = align64(ta_blks * 32) + ta_blks * 2
                tb_min = align64(tb_blks * 32) + tb_blks * 2
            else:
                ta_min = scar_rank * ((cols + 3) // 4)
                tb_min = rows * ((scar_rank + 3) // 4)
            checks.extend([
                ("gamma_ranks", gamma_ranks, scar_rank * 4),
                ("ta_slab", ta_slab, ta_min),
                ("tb_slab", tb_slab, tb_min),
            ])
        if num_col_spikes > 0:
            checks.extend([
                ("col_spike_ids", col_spike_ids, num_col_spikes * 4),
                ("col_spike_vals_f16", col_spike_vals_f16, num_col_spikes * rows * 2),
            ])
        for fname, fobj, min_b in checks:
            if fobj is None:
                raise ValueError(f"pack_precomputed_sc2d missing required buffer '{fname}'")
            got_b = _buf_nbytes(fobj)
            if got_b is not None and got_b < min_b:
                raise ValueError(f"pack_precomputed_sc2d buffer '{fname}' too small: {got_b}B < {min_b}B")

        ptrs: List[Any] = []
        try:
            def p(obj: Any) -> int:
                addr, keep = _as_c_ptr(obj)
                ptrs.append(keep)
                return addr

            spec = ScarSci2DPrecomputedSpec(
                rows=rows, cols=cols, codec_mode=codec_mode, subflags2d=subflags2d, scar_rank=scar_rank,
                row_m_f16=p(row_m_f16), row_exp2=p(row_exp2), col_m_f16=p(col_m_f16), col_exp2=p(col_exp2),
                codes_u8=p(codes_u8), e8_shells_u16=p(e8_shells_u16), block_scales=p(block_scales),
                gamma_ranks=p(gamma_ranks), ta_slab=p(ta_slab), tb_slab=p(tb_slab),
                num_col_spikes=num_col_spikes, col_spike_ids=p(col_spike_ids), col_spike_vals_f16=p(col_spike_vals_f16),
            )
            need = self.lib.scar_sci2d_pack_precomputed_to_buf(ctypes.byref(spec), None, 0)
            if need == 0:
                raise RuntimeError(
                    f"scar_sci2d_pack_precomputed_to_buf size query failed "
                    f"(rows={rows}, cols={cols}, codec={codec_mode}, subflags=0x{subflags2d:x})"
                )
            dst = bytearray(need)
            dst_arr = (ctypes.c_char * need).from_buffer(dst)
            written = self.lib.scar_sci2d_pack_precomputed_to_buf(ctypes.byref(spec), ctypes.addressof(dst_arr), need)
            del dst_arr
        finally:
            for kp in ptrs:
                _release_keep(kp)
        if written != need:
            raise RuntimeError(
                f"scar_sci2d_pack_precomputed_to_buf failed Law-1 self-validation "
                f"(written={written}, need={need}, codec={codec_mode})"
            )
        return dst

    def patch_sc2d_col_deq(
        self,
        blob_mv: Any,
        col_m_f16: Any,
        col_exp2: Any,
    ) -> bytearray:
        """
        Single-source DRY helper: atomically replace ONLY `(col_m_f16, col_exp2)` in a Law-1-validated
        `SC2DSCAR v2` blob (`BILATERAL_DEQ`, non-`RAW_BYPASS`, no CSR row spikes), recompute
        `payload_crc32` ([56:60]) + `hdr_crc32` ([60:64]), and re-verify Law-1 + CRC32 fail-closed!
        """
        hdr = self.parse_sc2d_header(blob_mv, verify_law1=True)
        sf = int(hdr["subflags2d"])
        rows = int(hdr["rows"])
        cols = int(hdr["cols"])
        deq_off = int(hdr["deq_offset"])
        if (sf & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0:
            raise ValueError("patch_sc2d_col_deq: RAW_BYPASS blob has no bilateral deq table")
        if (sf & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) == 0 or deq_off < 64:
            raise ValueError("patch_sc2d_col_deq: BILATERAL_DEQ required")
        if int(hdr["num_spikes"]) > 0 and (sf & SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16) == 0:
            raise ValueError("patch_sc2d_col_deq: CSR row spikes overwrite post-deq; col_deq scaling is not exact")
        cm_b = bytes(col_m_f16)
        ce_b = bytes(col_exp2)
        if len(cm_b) != cols * 2 or len(ce_b) != cols * 2:
            raise ValueError(f"patch_sc2d_col_deq: expected {cols*2}B each, got {len(cm_b)}B / {len(ce_b)}B")
        buf = bytearray(blob_mv)
        col_m_off = deq_off + rows * 4
        col_e_off = col_m_off + cols * 2
        if col_e_off + cols * 2 > len(buf):
            raise ValueError(f"patch_sc2d_col_deq: col_deq span [{col_m_off}..{col_e_off + cols*2}) > blob {len(buf)}B")
        buf[col_m_off:col_e_off] = cm_b
        buf[col_e_off:col_e_off + cols * 2] = ce_b
        payload_crc = zlib.crc32(memoryview(buf)[64:]) & 0xFFFFFFFF
        struct.pack_into("<I", buf, 56, payload_crc)
        hdr_crc = zlib.crc32(memoryview(buf)[:60]) & 0xFFFFFFFF
        struct.pack_into("<I", buf, 60, hdr_crc)
        self.parse_sc2d_header(buf, verify_law1=True)
        return buf

    def encode_extended_sc2d(
        self,
        mat_f32: Any,
        rows: int,
        cols: int,
        codec_mode: int,
        use_fp16_scales: int = 1,
        use_e8_multishell: int = 0,
        use_fwht_wide: int = 1,
        scar_rank: int = 0,
        use_int4_scar: int = 0,
        num_col_spikes: int = 0,
        col_importance_opt: Any = None,
        col_imp_alpha: float = SCAR_APEX_COL_IMP_ALPHA_F32,
        coupled_scar_passes: int = 1,
    ) -> bytearray:
        """Encode extended SC2DSCAR v2 directly into a single bytearray (zero dst.raw copy!)."""
        if rows <= 0 or cols <= 0:
            raise ValueError(f"encode_extended_sc2d invalid shape ({rows}x{cols})")
        src_b = _buf_nbytes(mat_f32)
        if src_b is not None and src_b < rows * cols * 4:
            raise ValueError(f"encode_extended_sc2d mat_f32 too small: {src_b}B < {rows * cols * 4}B")
        imp_b = _buf_nbytes(col_importance_opt)
        if imp_b is not None and imp_b < cols * 4:
            raise ValueError(f"encode_extended_sc2d col_importance_opt too small: {imp_b}B < {cols * 4}B")
        keep_src = None
        keep_imp = None
        try:
            src_addr, keep_src = _as_c_ptr(mat_f32)
            imp_addr, keep_imp = _as_c_ptr(col_importance_opt)
            cfg = ScarSci2DExtConfig()
            self.lib.scar_sci2d_default_ext_config(ctypes.byref(cfg), codec_mode)
            cfg.use_fp16_scales = use_fp16_scales
            cfg.use_e8_multishell = use_e8_multishell
            cfg.use_fwht_wide = use_fwht_wide if scar_sci2d_fwht_wide_width(cols) > 0 else 0
            cfg.scar_rank = scar_rank
            cfg.use_int4_scar = use_int4_scar
            cfg.num_col_spikes = num_col_spikes
            cfg.col_importance_opt = imp_addr
            cfg.col_imp_alpha = float(col_imp_alpha) if imp_addr != 0 else 0.0
            cfg.coupled_scar_passes = coupled_scar_passes

            need = self.lib.scar_sci2d_encode_extended_to_buf(
                src_addr, rows, cols, ctypes.byref(cfg), None, 0
            )
            if need == 0:
                raise RuntimeError(f"scar_sci2d_encode_extended_to_buf size query failed (rows={rows}, cols={cols}, codec={codec_mode})")
            dst = bytearray(need)
            dst_arr = (ctypes.c_char * need).from_buffer(dst)
            written = self.lib.scar_sci2d_encode_extended_to_buf(
                src_addr, rows, cols, ctypes.byref(cfg), ctypes.addressof(dst_arr), need
            )
            del dst_arr
        finally:
            _release_keep(keep_src)
            _release_keep(keep_imp)
        if written == 0:
            raise RuntimeError(f"scar_sci2d_encode_extended_to_buf failed (rows={rows}, cols={cols}, codec={codec_mode})")
        if written < need:
            del dst[written:]
        return dst

    def encode_qw4_role_sc2d(
        self,
        mat_f32: Any,
        rows: int,
        cols: int,
        role: str,
        col_importance_opt: Any = None,
        col_imp_alpha: float = SCAR_APEX_COL_IMP_ALPHA_F32,
        shared_scar_r8: bool = False,
    ) -> bytearray:
        """
        Single-source role-based C11 SC2D encoder mirroring `scar_qw4_convert.c:qw4_make_sc2d_cfg_ex` 1:1.
        Supported roles: `"dense"`, `"hc_up"`, `"hc_down"`, `"shared_expert"`, `"lm_head"`, `"expert_int4"`.
          - `"dense"`, `"hc_up"` (L1..39 cols=256 without FWHT_WIDE, §32.8 W2-A), and `"shared_expert"`
            when `shared_scar_r8=True` (§32.8 item 6) use `coupled-2 INT4_SCAR r=8 + sp=8` (guarded on
            `rows >= 64 and cols >= 64` for `r=8`, `cols >= 64 and rows >= 32` for `sp=8`).
        """
        if role in ("dense", "hc_up") or (role == "shared_expert" and shared_scar_r8):
            rank = 8 if (rows >= 64 and cols >= 64) else 0
            n_sp = 8 if (cols >= 64 and rows >= 32) else 0
        elif role == "shared_expert":
            rank = 0
            n_sp = 4 if (cols >= 64 and rows >= 32) else 0
        elif role == "hc_down":
            rank = 0
            n_sp = 8 if (cols >= 64 and rows >= 32) else 0
        elif role in ("lm_head", "expert_int4"):
            rank = 0
            n_sp = 0
        else:
            raise ValueError(f"Unknown Qw4 SC2D role={role!r} (expected dense/hc_up/hc_down/shared_expert/lm_head/expert_int4)")
        return self.encode_extended_sc2d(
            mat_f32, rows, cols,
            codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64,
            use_fp16_scales=1,
            use_fwht_wide=1,  # automatically cleared by encode_extended_sc2d when cols < 512 (e.g. hc_up cols=256)
            scar_rank=rank,
            use_int4_scar=1 if rank > 0 else 0,
            num_col_spikes=n_sp,
            col_importance_opt=col_importance_opt,
            col_imp_alpha=col_imp_alpha,
            coupled_scar_passes=2 if rank > 0 else 1,
        )

    def decode_sc2d(self, blob: BytesLike) -> Tuple[array.array, int, int]:
        """Law-1 pre-allocation size query via scar_sci2d_decode_from_buf(..., None, 0) before allocating."""
        blen = _buf_nbytes(blob)
        if blen is None or blen < SCAR_SCI2D_HDR_BYTES:
            raise ValueError("SC2DSCAR blob < 128 bytes")
        src_addr, keep_src = _as_c_ptr(blob)
        try:
            orows = ctypes.c_uint32(0)
            ocols = ctypes.c_uint32(0)
            numel = self.lib.scar_sci2d_decode_from_buf(
                src_addr, blen, None, None, 0, ctypes.byref(orows), ctypes.byref(ocols),
            )
            if numel == 0:
                raise RuntimeError("scar_sci2d_decode_from_buf Law-1 pre-validation failed (numel=0)")
            out = array.array("f", [0.0]) * numel
            out_addr, _ = out.buffer_info()
            got = self.lib.scar_sci2d_decode_from_buf(
                src_addr, blen, None, out_addr, numel, ctypes.byref(orows), ctypes.byref(ocols),
            )
        finally:
            _release_keep(keep_src)
        if got != numel:
            raise RuntimeError(f"scar_sci2d_decode_from_buf failed (got={got}, exp={numel})")
        return out, int(orows.value), int(ocols.value)

    def pack_moe_slab(
        self,
        num_experts: int,
        has_shared: int,
        top_k: int,
        entries: Sequence[Tuple[int, int, BytesLike]],
        d_model: Optional[int] = None,
        verify_inner: bool = True,
    ) -> bytearray:
        """
        Pack LayerMoESlab directly into a single bytearray (zero dst.raw copy!).
        When `verify_inner=True` (default), enforces C11 Law-1 + CRC32 validation on EVERY inner
        `SC2DSCAR v2` entry and uniform routed/shared shape invariants BEFORE sealing!
        """
        if num_experts <= 0:
            raise ValueError(f"pack_moe_slab requires num_experts > 0, got {num_experts}")
        n = len(entries)
        arr = (ScarMoeSlabEntryInput * n)()
        keepalive: List[Any] = []
        hdr_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        try:
            for i, (eid, pkind, blob) in enumerate(entries):
                blen = _buf_nbytes(blob)
                if blen is None or blen <= 0 or blen >= (1 << 32):
                    raise ValueError(f"pack_moe_slab invalid blob byte_len={blen} for expert={eid}, proj={pkind}")
                if verify_inner:
                    key = (int(eid), int(pkind))
                    if key in hdr_map:
                        raise ValueError(f"pack_moe_slab duplicate entry key={key} — fail-closed!")
                    h_ent = self.parse_sc2d_header(blob, verify_law1=True)
                    self.assert_qw4_codec_enabled(h_ent["codec_mode"], f"pack_moe_slab(e={eid},p={pkind})")
                    hdr_map[key] = h_ent
                addr, keep = _as_c_ptr(blob)
                keepalive.append(keep)
                arr[i].expert_id = eid
                arr[i].proj_kind = pkind
                arr[i].blob = addr
                arr[i].byte_len = blen
            if verify_inner:
                d_chk = int(d_model) if d_model is not None else int(hdr_map.get((0, SCAR_MOE_PROJ_DOWN), {}).get("rows", 0))
                validate_moe_slab_hdr_shapes(hdr_map, -1, d_chk, num_experts, has_shared_opt=has_shared)
            need = self.lib.scar_qw4_pack_moe_slab_to_buf(
                num_experts, has_shared, top_k, arr, n, None, 0
            )
            if need == 0:
                raise RuntimeError(f"scar_qw4_pack_moe_slab_to_buf size query failed (E={num_experts}, n={n})")
            dst = bytearray(need)
            dst_arr = (ctypes.c_char * need).from_buffer(dst)
            written = self.lib.scar_qw4_pack_moe_slab_to_buf(
                num_experts, has_shared, top_k, arr, n, ctypes.addressof(dst_arr), need
            )
            del dst_arr
        finally:
            for kp in keepalive:
                _release_keep(kp)
        if written != need:
            raise RuntimeError(f"scar_qw4_pack_moe_slab_to_buf failed (written={written}, need={need})")
        return dst

    def validate_moe_slab_inner_blobs(
        self,
        slab_buf: BytesLike,
        l_idx: int,
        d_model: int,
        num_experts: int,
        executor: Optional[ThreadPoolExecutor] = None,
    ) -> Dict[Tuple[int, int], Dict[str, Any]]:
        """
        Single-source C11 Law-1 + CRC32 + shape validator for ALL inner `SC2DSCAR v2` blobs inside a `LayerMoESlab`.
        Validates header bounds, entry spans, duplicate keys, every routed/shared inner `SC2DSCAR v2` CRC32 & Law-1,
        mandatory `0..E-1` routed pairs, uniform `moe_inter`, and shared triple shapes.
        """
        sh, _, blob_map = validate_moe_slab_structure(self, slab_buf, l_idx, num_experts)

        futs: Dict[Tuple[int, int], Any] = {}
        try:
            if executor is not None:
                futs = {key: executor.submit(self.parse_sc2d_header, b_mv, True) for key, b_mv in blob_map.items()}
                hdr_map = {key: fut.result() for key, fut in futs.items()}
                futs.clear()
            else:
                hdr_map = {key: self.parse_sc2d_header(b_mv, True) for key, b_mv in blob_map.items()}
            for key, h_ent in hdr_map.items():
                self.assert_qw4_codec_enabled(h_ent["codec_mode"], f"Layer {l_idx} LayerMoESlab{key}")
            validate_moe_slab_hdr_shapes(hdr_map, l_idx, d_model, num_experts, has_shared_opt=int(sh.has_shared))
            return hdr_map
        finally:
            for fut in futs.values():
                if not fut.cancel():
                    try:
                        fut.result()
                    except Exception:
                        pass
            futs.clear()
            blob_map.clear()

    def parse_sc2d_header(self, blob: BytesLike, verify_law1: bool = True) -> Dict[str, Any]:
        """
        Parse and C11 Law-1-validate an SC2DSCAR v2 blob (runs full C11 `scar_sci2d_decode_from_buf(..., None, 0)`
        which invokes `scar_block_view_v6_bind(..., verify_crc=1)`, checking CRCs, span bounds, codec-specific
        invariants (Twisted-E8 `codes <= 240` & active-rot rules; E8H `oi==0 => h4==0 & rot==0`;
        E8H-10b `oi <= 1019`, `oi==0 => h4==0`, & mandatory `FWHT_WIDE`), valid FP16 deq scales/exps,
        and exact block counts!).
        """
        blen = _buf_nbytes(blob)
        if blen is None or blen < SCAR_SCI2D_HDR_BYTES:
            raise ValueError("SC2DSCAR blob < 128B")
        if bytes(blob[:8]) != b"SCARv6\x00\x00" or bytes(blob[64:72]) != b"SC2DSCAR":
            raise ValueError("Not a valid SC2DSCAR v2 blob (magic mismatch)")
        if verify_law1:
            src_addr, keep_src = _as_c_ptr(blob)
            try:
                orows = ctypes.c_uint32(0)
                ocols = ctypes.c_uint32(0)
                numel = self.lib.scar_sci2d_decode_from_buf(
                    src_addr, blen, None, None, 0, ctypes.byref(orows), ctypes.byref(ocols),
                )
            finally:
                _release_keep(keep_src)
            if numel == 0:
                raise ValueError("SC2DSCAR v2 blob FAILED C11 Law-1 + CRC32 validation!")
        h1 = ScarContainerHeaderV6.from_buffer_copy(blob[:64])
        h2 = ScarV6Scar2DHeader.from_buffer_copy(blob[64:SCAR_SCI2D_HDR_BYTES])
        if int(h1.version) != 6 or int(h2.version2d) != 2:
            raise ValueError(f"Unsupported SC2DSCAR version ({h1.version}/{h2.version2d})")
        subflags = int(h2.reserved[0])
        bpr = (int(h2.cols) + 63) >> 6
        c_stride = scar_sci2d_code_stride(int(h1.codec_mode))
        code_bytes = int(h1.num_blocks) * c_stride
        has_aux = scar_sci2d_has_aux_u16(int(h1.codec_mode), subflags)
        shells_off = int(h1.codes_offset) + align64(code_bytes) if has_aux else 0
        sc_cnt = scar_sci2d_scale_count(int(h2.rows), int(h2.cols), subflags)
        return {
            "rows": int(h2.rows),
            "cols": int(h2.cols),
            "bpr": bpr,
            "num_blocks": int(h1.num_blocks),
            "scales_count": sc_cnt,
            "codec_mode": int(h1.codec_mode),
            "subflags2d": subflags,
            "scar_rank": int(h2.scar_rank),
            "num_spikes": int(h1.num_spikes),
            "deq_offset": int(h2.deq_offset),
            "codes_offset": int(h1.codes_offset),
            "code_stride": c_stride,
            "shells_offset": shells_off,
            "scales_offset": int(h1.scales_offset),
        }

    def verify_qw4_file(self, path: str, verify_crc: bool = True, verify_inner: bool = True) -> Dict[str, Any]:
        """
        End-to-end read-only zero-copy Law-1 + CRC32 verification:
          - Outer `SCARQW41` header/payload/descriptor CRC32 & span checks via `scar_mmap_open` + `scar_qw4_view_bind`.
          - When `verify_inner=True` (default): parallel C11 validation of EVERY `RAW_*` tensor, EVERY dense
            `SC2D_BLOB` (CRC32 + Law-1 + exact rows/cols), fail-closed rejection of non-canonical `LAYER_MOE_SLAB`
            descriptors, and EVERY inner routed/shared `SC2DSCAR v2` blob + shape invariant inside every `LayerMoESlab`!
        """
        with Qw4MmapViewCtx(self, path, verify_crc=verify_crc) as mv:
            h = mv.hdr
            D = int(h.d_model)
            L = int(h.num_layers)
            E = int(h.num_experts)
            if verify_inner:
                descs = mv.get_descs()
                workers = max(2, min(8, os.cpu_count() or 4))

                def _check_sc2d_desc(buf_mv: memoryview, r_exp: int, c_exp: int, l_i: int, s_i: int) -> None:
                    sh2 = self.parse_sc2d_header(buf_mv, verify_law1=True)
                    self.assert_qw4_codec_enabled(sh2["codec_mode"], f"SC2D_BLOB(layer={l_i},sub={s_i})")
                    if sh2["rows"] != r_exp or sh2["cols"] != c_exp:
                        raise ValueError(
                            f"SC2D_BLOB shape mismatch (layer={l_i}, sub={s_i}, expected={r_exp}x{c_exp}, "
                            f"got={sh2['rows']}x{sh2['cols']})"
                        )

                mvs: List[memoryview] = []
                futs: List[Any] = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    try:
                        for td in descs:
                            l_i = int(td.layer_idx)
                            s_i = int(td.sub_id)
                            k_i = int(td.kind)
                            r_i = int(td.rows)
                            c_i = int(td.cols)
                            td_mv = mv.memoryview_at(int(td.byte_offset), int(td.byte_len))
                            mvs.append(td_mv)
                            if k_i in (SCAR_QW4_TKIND_RAW_FP16, SCAR_QW4_TKIND_RAW_FP32, SCAR_QW4_TKIND_RAW_I64):
                                futs.append(pool.submit(self.validate_raw_tensor_bytes, td_mv, r_i, c_i, k_i))
                            elif k_i == SCAR_QW4_TKIND_SC2D_BLOB:
                                futs.append(pool.submit(_check_sc2d_desc, td_mv, r_i, c_i, l_i, s_i))
                            elif k_i == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                                if s_i != SCAR_QW4_SUB_MOE_SLAB or l_i == SCAR_QW4_ROOT_LAYER or l_i >= L:
                                    raise ValueError(
                                        f"Non-canonical LAYER_MOE_SLAB descriptor (layer={l_i}, sub_id={s_i}) — fail-closed!"
                                    )
                                self.validate_moe_slab_inner_blobs(td_mv, l_i, D, E, executor=pool)
                            else:
                                raise ValueError(f"Unsupported QW4 descriptor kind={k_i} (layer={l_i}, sub={s_i})")
                        for fut in futs:
                            fut.result()
                        futs.clear()
                    finally:
                        for fut in futs:
                            if not fut.cancel():
                                try:
                                    fut.result()
                                except Exception:
                                    pass
                        futs.clear()
                        for m in mvs:
                            m.release()
                        mvs.clear()
            return {
                "path": path,
                "total_bytes": int(h.total_bytes),
                "flags": int(h.flags),
                "d_model": D,
                "num_layers": L,
                "vocab_size": int(h.vocab_size),
                "num_experts": E,
                "moe_top_k": int(h.moe_top_k),
                "num_descriptors": int(h.num_descriptors),
            }


class _MmapOwner:
    """
    Refcounted PROT_READ mmap owner: guarantees `scar_mmap_close` NEVER unmaps while any
    exported `memoryview` is still alive (even across exception unwinding or GC!), preventing SIGSEGV!
    """
    __slots__ = ("_close_fn", "_byref", "mm", "closed")

    def __init__(self, close_fn: Any, mm: ScarMmapView):
        self._close_fn = close_fn
        self._byref = ctypes.byref
        self.mm = mm
        self.closed = False

    def unmap(self) -> None:
        if not self.closed:
            self.closed = True
            fn = self._close_fn
            byref_fn = self._byref
            if fn is not None and byref_fn is not None:
                fn(byref_fn(self.mm))

    def __del__(self) -> None:
        self.unmap()


class _TrackedMmapSlice:
    """Acyclic weakref-tracked slice guard (`memoryview -> arr -> _TrackedMmapSlice -> _MmapOwner`)."""
    __slots__ = ("_owner", "__weakref__")

    def __init__(self, owner: _MmapOwner):
        self._owner = owner


class Qw4MmapViewCtx:
    """
    Single-source read-only zero-copy SCARQW41 mmap context manager backed directly by
    `scar_mmap_open(path, 0, &mm)`:
      - True PROT_READ mapping with deterministic unmap when all views are released.
      - Strict `BufferError` on normal `close()` if any exported `memoryview` still lives.
      - Zero-SIGSEGV refcounted defer on exception unwinding / `__del__`: drops context ref
        without force-unmapping live pointers so `_MmapOwner.__del__` unmaps only after the
        last surviving `memoryview` dies!
    """

    def __init__(self, codec: ScarCodecLib, path: str, verify_crc: bool = True):
        self.codec = codec
        self.path = path
        self.verify_crc = verify_crc
        self._owner: Optional[_MmapOwner] = None
        self._qv = ScarQw4View()
        self._open = False
        self._live_views: "weakref.WeakSet[_TrackedMmapSlice]" = weakref.WeakSet()

    def __enter__(self) -> "Qw4MmapViewCtx":
        if not os.path.isfile(self.path) or os.path.getsize(self.path) < 64:
            raise ValueError(f"SCARQW41 file missing or < 64B: {self.path}")
        mm = ScarMmapView(None, 0, -1, 0)
        rc = self.codec.lib.scar_mmap_open(self.path.encode("utf-8"), 0, ctypes.byref(mm))
        if rc != 0:
            raise RuntimeError(f"scar_mmap_open failed on {self.path} (rc={rc})")
        self._owner = _MmapOwner(self.codec.lib.scar_mmap_close, mm)
        self._open = True
        if not mm.base_ptr or mm.byte_len < 64:
            self.close()
            raise RuntimeError(f"scar_mmap_open returned invalid/truncated view on {self.path}")
        brc = self.codec.lib.scar_qw4_view_bind(
            mm.base_ptr, mm.byte_len, 1 if self.verify_crc else 0, ctypes.byref(self._qv)
        )
        if brc != 0:
            self.close()
            raise RuntimeError(f"Law-1 scar_qw4_view_bind FAILED on {self.path} (verify_crc={self.verify_crc})")
        return self

    def close(self, force: bool = False) -> None:
        if not self._open:
            return
        if len(self._live_views) > 0:
            if not force:
                raise BufferError(f"Cannot unmap {self.path}: {len(self._live_views)} exported memoryview(s) still alive")
            # Exception unwinding / GC: never force-unmap live pointers! Detach owner so it
            # unmaps automatically as soon as the last surviving memoryview is released.
            self._open = False
            self._owner = None
            return
        self._open = False
        owner = self._owner
        self._owner = None
        if owner is not None:
            owner.unmap()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(force=(exc_type is not None))

    def __del__(self) -> None:
        if getattr(self, "_open", False):
            self.close(force=True)

    @property
    def base_ptr(self) -> int:
        if not self._open or self._owner is None:
            raise RuntimeError("Qw4MmapViewCtx is closed")
        return int(self._owner.mm.base_ptr)

    @property
    def byte_len(self) -> int:
        if self._owner is None:
            return 0
        return int(self._owner.mm.byte_len)

    @property
    def hdr(self) -> ScarQw4HeaderV1:
        return self._qv.hdr

    def get_descs(self) -> List[ScarQw4TensorDescV1]:
        if not self._open or self._owner is None:
            raise RuntimeError("Qw4MmapViewCtx is closed")
        out: List[ScarQw4TensorDescV1] = []
        for i in range(int(self._qv.hdr.num_descriptors)):
            td = ScarQw4TensorDescV1()
            if self.codec.lib.scar_qw4_view_get_desc(ctypes.byref(self._qv), i, ctypes.byref(td)) != 0:
                raise RuntimeError(f"scar_qw4_view_get_desc failed at idx={i}")
            out.append(td)
        return out

    def ptr_at(self, offset: int, length: int) -> int:
        if offset < 0 or length < 0 or offset + length > self.byte_len:
            raise IndexError(f"Out-of-bounds mmap slice [{offset}..{offset + length}) vs {self.byte_len}")
        return self.base_ptr + offset

    def memoryview_at(self, offset: int, length: int) -> memoryview:
        """
        True zero-copy read-only `memoryview` directly over the PROT_READ mmap slice.
        Tracked via WeakSet + refcounted `_MmapOwner` (BufferError on normal leak, zero SIGSEGV on exception!).
        """
        addr = self.ptr_at(offset, length)
        if length == 0:
            return memoryview(b"")
        assert self._owner is not None
        arr = (ctypes.c_ubyte * length).from_address(addr)
        holder = _TrackedMmapSlice(self._owner)
        # Acyclic ownership: memoryview/sub-views -> arr -> holder -> _MmapOwner.
        arr._scar_holder = holder  # type: ignore[attr-defined]
        self._live_views.add(holder)
        return memoryview(arr).cast("B").toreadonly()


class Qw4StreamWriterCtx:
    """Context manager wrapping ScarQw4StreamWriter (validates raw tensors on write, atomic commit, abort on error)."""

    def __init__(
        self,
        codec: ScarCodecLib,
        dst_path: str,
        flags: int,
        d_model: int,
        num_layers: int,
        vocab_size: int,
        num_experts: int,
        moe_top_k: int,
        max_descriptors: int = 4096,
    ):
        self.codec = codec
        self.dst_path = dst_path
        self._d_model = int(d_model)
        self._num_layers = int(num_layers)
        self._num_experts = int(num_experts)
        self._byref = ctypes.byref
        self._abort_fn = codec.lib.scar_qw4_writer_abort
        self.w = ScarQw4StreamWriter()
        self.w.fd = -1
        self._active = False
        rc = codec.lib.scar_qw4_writer_begin(
            self._byref(self.w), dst_path.encode("utf-8"),
            flags, d_model, num_layers, vocab_size, num_experts, moe_top_k, max_descriptors,
        )
        if rc != 0:
            raise RuntimeError(f"scar_qw4_writer_begin failed for {dst_path} (rc={rc})")
        self._active = True

    def append(
        self,
        layer_idx: int,
        sub_id: int,
        kind: int,
        rows: int,
        cols: int,
        data: Any,
        aux0: int = 0,
        byte_len_override: Optional[int] = None,
        verify_inner: bool = True,
    ) -> None:
        if not self._active:
            raise RuntimeError("Qw4StreamWriterCtx is closed")
        tid = scar_qw4_make_tensor_id(layer_idx, sub_id)
        addr, keep = _as_c_ptr(data)
        try:
            actual = _buf_nbytes(data)
            if byte_len_override is not None:
                nbytes = int(byte_len_override)
                if nbytes < 0 or (actual is not None and nbytes > actual):
                    raise ValueError(f"Qw4StreamWriterCtx.append byte_len_override={nbytes} out of bounds for buffer ({actual}B)")
            elif actual is not None:
                nbytes = actual
            else:
                raise TypeError(f"Cannot infer byte length for {type(data)}")

            if kind in (SCAR_QW4_TKIND_RAW_FP16, SCAR_QW4_TKIND_RAW_FP32, SCAR_QW4_TKIND_RAW_I64):
                vrc = self.codec.lib.scar_qw4_validate_raw_tensor_bytes(addr, nbytes, rows, cols, kind)
                if vrc != 0:
                    raise ValueError(
                        f"scar_qw4_validate_raw_tensor_bytes FAILED (layer={layer_idx}, sub={sub_id}, kind={kind}, {rows}x{cols})"
                    )
            elif kind == SCAR_QW4_TKIND_SC2D_BLOB:
                if verify_inner:
                    if nbytes < SCAR_SCI2D_HDR_BYTES:
                        raise ValueError(f"SC2D_BLOB < {SCAR_SCI2D_HDR_BYTES}B (layer={layer_idx}, sub={sub_id})")
                    h1_chk = ScarContainerHeaderV6.from_address(addr)
                    self.codec.assert_qw4_codec_enabled(
                        int(h1_chk.codec_mode), f"Qw4StreamWriterCtx.append(layer={layer_idx},sub={sub_id})"
                    )
                    orows = ctypes.c_uint32(0)
                    ocols = ctypes.c_uint32(0)
                    numel = self.codec.lib.scar_sci2d_decode_from_buf(
                        addr, nbytes, None, None, 0, self._byref(orows), self._byref(ocols),
                    )
                    if numel == 0 or int(orows.value) != rows or int(ocols.value) != cols:
                        raise ValueError(
                            f"SC2D_BLOB FAILED C11 Law-1 + CRC32 / shape check "
                            f"(layer={layer_idx}, sub={sub_id}, expected={rows}x{cols}, got={orows.value}x{ocols.value}, numel={numel})"
                        )
            elif kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                if (
                    sub_id != SCAR_QW4_SUB_MOE_SLAB
                    or layer_idx == SCAR_QW4_ROOT_LAYER
                    or layer_idx < 0
                    or layer_idx >= self._num_layers
                ):
                    raise ValueError(
                        f"Non-canonical LAYER_MOE_SLAB descriptor (layer={layer_idx}, sub_id={sub_id}) — fail-closed!"
                    )
                if addr == 0 or nbytes < ctypes.sizeof(ScarMoeSlabHeaderV1) or nbytes > 0x7FFFFFFF:
                    raise ValueError(f"LAYER_MOE_SLAB invalid pointer/length (addr=0x{addr:x}, nbytes={nbytes}B)")
                if verify_inner:
                    slab_arr = (ctypes.c_ubyte * nbytes).from_address(addr)
                    slab_mv = memoryview(slab_arr).cast("B").toreadonly()
                    try:
                        self.codec.validate_moe_slab_inner_blobs(slab_mv, layer_idx, self._d_model, self._num_experts)
                    finally:
                        slab_mv.release()
                        del slab_arr
            else:
                raise ValueError(f"Unsupported QW4 tensor kind={kind} (layer={layer_idx}, sub={sub_id})")

            rc = self.codec.lib.scar_qw4_writer_append_tensor(
                self._byref(self.w), tid, layer_idx, kind, sub_id, rows, cols, aux0, addr, nbytes,
            )
        finally:
            _release_keep(keep)
        if rc != 0:
            raise RuntimeError(
                f"scar_qw4_writer_append_tensor failed (layer={layer_idx}, sub={sub_id}, kind={kind}, rc={rc})"
            )

    def commit(self) -> None:
        if not self._active:
            return
        self._active = False
        rc = self.codec.lib.scar_qw4_writer_commit(self._byref(self.w))
        if rc != 0:
            raise RuntimeError(f"scar_qw4_writer_commit failed for {self.dst_path} (rc={rc})")

    def abort(self) -> None:
        if not self._active:
            return
        self._active = False
        fn = self._abort_fn
        byref_fn = self._byref
        if fn is not None and byref_fn is not None:
            fn(byref_fn(self.w))

    def __enter__(self) -> "Qw4StreamWriterCtx":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.abort()
        elif self._active:
            self.commit()

    def __del__(self) -> None:
        if getattr(self, "_active", False):
            self.abort()


def _py_apply_twisted_q(m: int, v8: Sequence[float]) -> List[float]:
    v = [float(x) for x in v8]
    idx = m & 3
    for stage in range(3):
        c, s, neg_mask = TWISTED_E8_STAGE_PARAMS[stage][idx]
        stride = 1 << stage
        p = 0
        i = 0
        while i < 8:
            for j in range(stride):
                sp = -s if ((neg_mask >> p) & 1) else s
                x = v[i + j]
                y = v[i + j + stride]
                v[i + j] = c * x - sp * y
                v[i + j + stride] = sp * x + c * y
                p += 1
            i += stride << 1
    return v


def run_bridge_self_test(lib_path: Optional[str] = None) -> None:
    """
    100% stdlib self-test (runs directly on Mac without numpy/torch AND on Colab!):
    Verifies ABI structs, canonical E8 LUT, Uniform3+SignMask Q_m parity for Dual/Race4/Triple,
    FWHT_WIDE-512 + Rademacher0, Law-1-validated parse_sc2d_header (incl. corrupt CRC rejection!),
    pre-alloc decode_sc2d, coupled-2 INT4_SCAR, raw-tensor NaN rejection, tracked zero-copy
    memoryview_at (incl. BufferError guard!), LayerMoESlab, and SCARQW41 Law-1 CRC32.
    """
    import tempfile
    codec = ScarCodecLib(lib_path)
    e8_lut = codec.extract_canonical_e8_lut()
    assert len(e8_lut) == 241

    rows, cols = 4, 64
    bpr = 1
    row_m = array.array("H", [SCAR_FP16_ONE_BITS] * rows)
    row_e = array.array("h", [0] * rows)
    col_m = array.array("H", [SCAR_FP16_ONE_BITS] * cols)
    col_e = array.array("h", [0] * cols)
    scales = array.array("H", [SCAR_FP16_ONE_BITS] * (rows * bpr))
    s64 = codec.extract_default_signs64()
    assert len(s64) == 64 and all(x in (-1.0, 1.0) for x in s64)

    for mode, stride, has_rot in (
        (SCAR_SCI2D_CODEC_TWISTED_DUAL_E8, 16, False),
        (SCAR_SCI2D_CODEC_RACE4_TWISTED_E8, 16, True),
        (SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, 24, False),
        (SCAR_SCI2D_CODEC_JOINT_RACE4_E8, 16, True),
    ):
        codes = bytearray(rows * bpr * stride)
        rots = array.array("H", [0] * (rows * bpr)) if has_rot else None
        expected = [0.0] * (rows * cols)
        for r in range(rows):
            rot16 = 0
            for g in range(8):
                c1 = 1 + ((r * 17 + g * 13) % 240)
                c2 = 0 if (r == 3 and g == 7) else (1 + ((r * 29 + g * 31) % 240))
                c3 = 1 + ((r * 43 + g * 7) % 240) if mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 else 0
                is_joint = (mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8)
                m2 = ((r + g) & 3) if (has_rot and ((c1 | c2) != 0 if is_joint else c2 != 0)) else 0
                base = r * stride
                codes[base + g] = c1
                codes[base + 8 + g] = c2
                if stride == 24:
                    codes[base + 16 + g] = c3
                if has_rot:
                    rot16 |= (m2 << (2 * g))
                w8 = list(e8_lut[c1])
                if is_joint and m2 > 0:
                    w8 = _py_apply_twisted_q(m2 - 1, w8)
                if c2 != 0:
                    q2 = _py_apply_twisted_q(m2, e8_lut[c2])
                    for k in range(8):
                        w8[k] += SCAR_TWISTED_E8_RHO1_F32 * q2[k]
                if mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 and c3 != 0:
                    q3 = _py_apply_twisted_q(1, e8_lut[c3])
                    for k in range(8):
                        w8[k] += SCAR_TWISTED_E8_RHO2_F32 * q3[k]
                for k in range(8):
                    expected[r * 64 + g * 8 + k] = w8[k]
            if rots is not None:
                rots[r] = rot16
            fw = _py_fwht64(expected[r * 64:(r + 1) * 64])
            expected[r * 64:(r + 1) * 64] = [fw[k] * s64[k] for k in range(64)]

        subf = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES
        blob = codec.pack_precomputed_sc2d(
            rows=rows, cols=cols, codec_mode=mode, subflags2d=subf,
            row_m_f16=row_m, row_exp2=row_e, col_m_f16=col_m, col_exp2=col_e,
            codes_u8=codes, block_scales=scales, e8_shells_u16=rots,
        )
        hdr = codec.parse_sc2d_header(memoryview(blob).toreadonly(), verify_law1=True)
        assert hdr["codec_mode"] == mode and hdr["rows"] == rows and hdr["cols"] == cols
        assert (hdr["shells_offset"] > 0) == has_rot
        # Verify corrupt inner SC2D CRC fails closed!
        bad_blob = bytearray(blob)
        bad_blob[-1] ^= 0xFF
        crc_rejected = False
        try:
            codec.parse_sc2d_header(bad_blob, verify_law1=True)
        except ValueError:
            crc_rejected = True
        assert crc_rejected, "parse_sc2d_header failed to reject corrupt SC2D CRC!"

        dec, dr, dc = codec.decode_sc2d(memoryview(blob).toreadonly())
        assert (dr, dc) == (rows, cols)
        max_diff = max(abs(dec[i] - expected[i]) for i in range(rows * cols))
        assert max_diff < 2e-6, f"Twisted-E8 mode={mode} decode parity mismatch: max_diff={max_diff}"

    # 1a2. Verify Construction-A E8H_12B (7) and HOLO4_E8H_14B (8) via C11 canonical orbit export
    e8h_orbs = codec.extract_canonical_e8h_orbits_u16()
    assert len(e8h_orbs) == 256 and e8h_orbs[0] == 0xFFFF and e8h_orbs[1] == 0x0000
    rm13 = scar_e8h_rm13_signs()
    assert len(rm13) == 16 and all(len(r) == 8 for r in rm13)
    # Self-verify SCAR_E8H_SHELL_EDGES against decoded E8H_12B (6 shells, clamped to 256) orbit norms!
    for sh in range(6):
        lo_oi = SCAR_E8H_SHELL_EDGES[sh]
        hi_oi = min(SCAR_E8H_SHELL_EDGES[sh + 1], 256)
        exp_n2 = 2.0 * float(sh + 1)
        for oi in range(lo_oi, hi_oi):
            v8 = scar_e8h_decode_orbit_pack(e8h_orbs[oi], is_10b=False)
            assert abs(sum(x * x for x in v8) - exp_n2) < 1e-6, f"E8H shell {sh} oi={oi} norm^2 mismatch"
    for mode in sorted(E8H_CODEC_MODES):
        is_holo4 = mode in ROT_SEL_CODEC_MODES
        codes = bytearray(rows * bpr * 12)
        rots = array.array("H", [0] * (rows * bpr)) if is_holo4 else None
        expected = [0.0] * (rows * cols)
        for r in range(rows):
            rot16 = 0
            for g in range(8):
                oi = 0 if (r == 2 and g == 5) else (1 + ((r * 37 + g * 29 + 240) % 255))
                h4 = 0 if oi == 0 else ((r * 5 + g * 3 + 1) & 15)
                rm = 0 if (oi == 0 or not is_holo4) else ((r + g) & 3)
                base = r * 12
                codes[base + g] = oi
                if (g & 1) == 0:
                    codes[base + 8 + (g >> 1)] |= (h4 & 0xF)
                else:
                    codes[base + 8 + (g >> 1)] |= ((h4 & 0xF) << 4)
                if is_holo4:
                    rot16 |= (rm << (2 * g))
                w8 = [0.0] * 8
                if oi != 0:
                    base8 = scar_e8h_decode_orbit_pack(e8h_orbs[oi], is_10b=False)
                    sg = rm13[h4]
                    w8 = [base8[k] * sg[k] for k in range(8)]
                    if rm > 0:
                        w8 = _py_apply_twisted_q(rm - 1, w8)
                for k in range(8):
                    expected[r * 64 + g * 8 + k] = w8[k]
            if rots is not None:
                rots[r] = rot16
            fw = _py_fwht64(expected[r * 64:(r + 1) * 64])
            expected[r * 64:(r + 1) * 64] = [fw[k] * s64[k] for k in range(64)]
        subf = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES
        blob = codec.pack_precomputed_sc2d(
            rows=rows, cols=cols, codec_mode=mode, subflags2d=subf,
            row_m_f16=row_m, row_exp2=row_e, col_m_f16=col_m, col_exp2=col_e,
            codes_u8=codes, block_scales=scales, e8_shells_u16=rots,
        )
        hdr = codec.parse_sc2d_header(memoryview(blob).toreadonly(), verify_law1=True)
        assert hdr["codec_mode"] == mode and hdr["code_stride"] == 12
        assert (hdr["shells_offset"] > 0) == is_holo4
        dec, dr, dc = codec.decode_sc2d(memoryview(blob).toreadonly())
        assert (dr, dc) == (rows, cols)
        max_diff = max(abs(dec[i] - expected[i]) for i in range(rows * cols))
        assert max_diff < 2e-6, f"E8H mode={mode} decode parity mismatch: max_diff={max_diff}"

    # 1a3. Verify Construction-A E8H_14B_PURE (9): golden CRC32, exact shell edges, anti-zero-skip oi in {256,512,768,1019},
    # FWHT_WIDE & FWHT_WIDE|SCALE_TILE512 parity, plus Law-1 fail-closed rejects!
    e8h10_orbs = codec.extract_canonical_e8h10_orbits_u16()
    assert len(e8h10_orbs) == SCAR_E8H10_LUT_LEN
    assert e8h10_orbs[0] == 0xFFFF and e8h10_orbs[1] == 0x0000 and e8h10_orbs[1019] == 0xD000 and e8h10_orbs[1020] == 0xFFFF
    assert scar_e8h_decode_orbit_pack(0xFFFF, is_10b=True) == (0.0,) * 8
    for sh in range(8):
        lo_oi = SCAR_E8H_SHELL_EDGES[sh]
        hi_oi = SCAR_E8H_SHELL_EDGES[sh + 1]
        exp_n2 = 2.0 * float(sh + 1)
        for oi in range(lo_oi, hi_oi):
            v8 = scar_e8h_decode_orbit_pack(e8h10_orbs[oi], is_10b=True)
            assert abs(sum(x * x for x in v8) - exp_n2) < 1e-6, f"E8H10 shell {sh} oi={oi} norm^2 mismatch"
    p9_rows, p9_cols = 2, 512
    p9_bpr = p9_cols // 64
    p9_codes = bytearray(p9_rows * p9_bpr * 12)
    p9_hi16 = array.array("H", [0] * (p9_rows * p9_bpr))
    p9_scales_blk = array.array("H", [SCAR_FP16_ONE_BITS] * (p9_rows * p9_bpr))
    p9_scales_t512 = array.array("H", [float_to_f16_finite_u16(0.5), float_to_f16_finite_u16(1.5)])
    p9_exp = [0.0] * (p9_rows * p9_cols)
    rad512_p9 = scar_rademacher0_signs(512)
    special_ois = (0, 1, 255, 256, 512, 768, 1019, 452)
    for r in range(p9_rows):
        row_lat = [0.0] * p9_cols
        for blk in range(p9_bpr):
            b_idx = r * p9_bpr + blk
            hi16 = 0
            for g in range(8):
                oi = special_ois[g] if (r == 0 and blk == 0) else (1 + ((r * 211 + blk * 97 + g * 131 + 255) % SCAR_E8H10_MAX_ORBIT))
                h4 = 0 if oi == 0 else ((r * 7 + blk * 3 + g * 5 + 1) & 15)
                p9_codes[b_idx * 12 + g] = oi & 0xFF
                if (g & 1) == 0:
                    p9_codes[b_idx * 12 + 8 + (g >> 1)] |= (h4 & 0xF)
                else:
                    p9_codes[b_idx * 12 + 8 + (g >> 1)] |= ((h4 & 0xF) << 4)
                hi16 |= ((oi >> 8) & 3) << (2 * g)
                if oi != 0:
                    base8 = scar_e8h_decode_orbit_pack(e8h10_orbs[oi], is_10b=True)
                    sg = rm13[h4]
                    for k in range(8):
                        row_lat[blk * 64 + g * 8 + k] = base8[k] * sg[k]
            p9_hi16[b_idx] = hi16
        fw_row = codec.fwht_wide_inplace(row_lat, 512)
        for c in range(p9_cols):
            p9_exp[r * p9_cols + c] = fw_row[c] * rad512_p9[c]
    p9_rm = array.array("H", [SCAR_FP16_ONE_BITS] * p9_rows)
    p9_re = array.array("h", [0] * p9_rows)
    p9_cm = array.array("H", [SCAR_FP16_ONE_BITS] * p9_cols)
    p9_ce = array.array("h", [0] * p9_cols)
    for use_t512 in (False, True):
        sf9 = (SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_FWHT_WIDE
               | (SCAR_SCI2D_SUBFLAG_SCALE_TILE512 if use_t512 else 0))
        blob9 = codec.pack_precomputed_sc2d(
            rows=p9_rows, cols=p9_cols, codec_mode=SCAR_SCI2D_CODEC_E8H_14B_PURE, subflags2d=sf9,
            row_m_f16=p9_rm, row_exp2=p9_re, col_m_f16=p9_cm, col_exp2=p9_ce,
            codes_u8=p9_codes, block_scales=(p9_scales_t512 if use_t512 else p9_scales_blk),
            e8_shells_u16=p9_hi16,
        )
        hdr9 = codec.parse_sc2d_header(memoryview(blob9).toreadonly(), verify_law1=True)
        assert len(blob9) == scar_sci2d_precomputed_byte_len(p9_rows, p9_cols, SCAR_SCI2D_CODEC_E8H_14B_PURE, sf9)
        assert hdr9["codec_mode"] == SCAR_SCI2D_CODEC_E8H_14B_PURE and hdr9["code_stride"] == 12 and hdr9["shells_offset"] > 0
        assert hdr9["scales_count"] == (p9_rows if use_t512 else p9_rows * p9_bpr)
        dec9, dr9, dc9 = codec.decode_sc2d(memoryview(blob9).toreadonly())
        assert (dr9, dc9) == (p9_rows, p9_cols)
        exp9 = [p9_exp[i] * ((0.5 if (i // p9_cols) == 0 else 1.5) if use_t512 else 1.0) for i in range(p9_rows * p9_cols)]
        assert max(abs(dec9[i] - exp9[i]) for i in range(p9_rows * p9_cols)) < 2e-6
    # Law-1 fail-closed rejects for E8H_14B_PURE: missing FWHT_WIDE, cols%512!=0, oi=1020, oi=0&h4!=0
    p9_base_kw = dict(
        rows=p9_rows, cols=p9_cols, codec_mode=SCAR_SCI2D_CODEC_E8H_14B_PURE,
        subflags2d=SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_FWHT_WIDE,
        row_m_f16=p9_rm, row_exp2=p9_re, col_m_f16=p9_cm, col_exp2=p9_ce,
        codes_u8=p9_codes, block_scales=p9_scales_blk, e8_shells_u16=p9_hi16,
    )
    bad_c_1020, bad_h_1020 = bytearray(p9_codes), array.array("H", p9_hi16)
    bad_c_1020[0] = 1020 & 0xFF
    bad_h_1020[0] = (bad_h_1020[0] & ~3) | (1020 >> 8)
    bad_c_vac = bytearray(p9_codes)
    bad_c_vac[8] |= 1  # octad 0 has oi=0, set h4=1 -> Law-1 reject!
    p9_rejects = {
        "no_fwht": dict(subflags2d=SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES),
        "bad_cols": dict(
            cols=128, col_m_f16=array.array("H", [SCAR_FP16_ONE_BITS] * 128),
            col_exp2=array.array("h", [0] * 128), codes_u8=bytearray(4 * 12),
            block_scales=array.array("H", [SCAR_FP16_ONE_BITS] * 4), e8_shells_u16=array.array("H", [0] * 4),
        ),
        "oi_1020": dict(codes_u8=bad_c_1020, e8_shells_u16=bad_h_1020),
        "vac_h4": dict(codes_u8=bad_c_vac),
    }
    for bad_case, ov in p9_rejects.items():
        threw = False
        try:
            codec.pack_precomputed_sc2d(**{**p9_base_kw, **ov})
        except (ValueError, RuntimeError):
            threw = True
        assert threw, f"E8H_14B_PURE Law-1 case '{bad_case}' was not rejected"

    # 1b. Verify FWHT_WIDE (512) + rademacher0_sign exact parity on RACE4_TWISTED_E8
    w_rows, w_cols = 2, 512
    w_bpr = w_cols // 64
    w_codes = bytearray(w_rows * w_bpr * 16)
    w_rots = array.array("H", [0] * (w_rows * w_bpr))
    w_scales = array.array("H", [SCAR_FP16_ONE_BITS] * (w_rows * w_bpr))
    w_exp = [0.0] * (w_rows * w_cols)
    rad512 = scar_rademacher0_signs(512)
    for r in range(w_rows):
        row_lat = [0.0] * w_cols
        for blk in range(w_bpr):
            rot16 = 0
            b_idx = r * w_bpr + blk
            for g in range(8):
                c1 = 1 + ((r * 31 + blk * 11 + g * 7) % 240)
                c2 = 1 + ((r * 19 + blk * 23 + g * 5) % 240)
                m2 = (r + blk + g) & 3
                w_codes[b_idx * 16 + g] = c1
                w_codes[b_idx * 16 + 8 + g] = c2
                rot16 |= (m2 << (2 * g))
                w8 = list(e8_lut[c1])
                q2 = _py_apply_twisted_q(m2, e8_lut[c2])
                for k in range(8):
                    row_lat[blk * 64 + g * 8 + k] = w8[k] + SCAR_TWISTED_E8_RHO1_F32 * q2[k]
            w_rots[b_idx] = rot16
        fw_row = codec.fwht_wide_inplace(row_lat, 512)
        for c in range(w_cols):
            w_exp[r * w_cols + c] = fw_row[c] * rad512[c]
    w_blob = codec.pack_precomputed_sc2d(
        rows=w_rows, cols=w_cols, codec_mode=SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,
        subflags2d=SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_FWHT_WIDE,
        row_m_f16=array.array("H", [SCAR_FP16_ONE_BITS] * w_rows), row_exp2=array.array("h", [0] * w_rows),
        col_m_f16=array.array("H", [SCAR_FP16_ONE_BITS] * w_cols), col_exp2=array.array("h", [0] * w_cols),
        codes_u8=w_codes, block_scales=w_scales, e8_shells_u16=w_rots,
    )
    w_hdr = codec.parse_sc2d_header(w_blob)
    assert w_hdr["shells_offset"] > 0 and (w_hdr["subflags2d"] & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0
    w_dec, wdr, wdc = codec.decode_sc2d(w_blob)
    assert (wdr, wdc) == (w_rows, w_cols)
    assert max(abs(w_dec[i] - w_exp[i]) for i in range(w_rows * w_cols)) < 2e-6

    # 1c. Verify SCALE_TILE512 (0x8000): 1 shared FP16 scale per 8 Block-64s (cols=512) + fail-closed cols=128
    t512_scales = array.array("H", [float_to_f16_finite_u16(0.5), float_to_f16_finite_u16(1.5)])
    t512_exp = [w_exp[i] * (0.5 if (i // w_cols) == 0 else 1.5) for i in range(w_rows * w_cols)]
    t512_blob = codec.pack_precomputed_sc2d(
        rows=w_rows, cols=w_cols, codec_mode=SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,
        subflags2d=(SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES
                    | SCAR_SCI2D_SUBFLAG_FWHT_WIDE | SCAR_SCI2D_SUBFLAG_SCALE_TILE512),
        row_m_f16=array.array("H", [SCAR_FP16_ONE_BITS] * w_rows), row_exp2=array.array("h", [0] * w_rows),
        col_m_f16=array.array("H", [SCAR_FP16_ONE_BITS] * w_cols), col_exp2=array.array("h", [0] * w_cols),
        codes_u8=w_codes, block_scales=t512_scales, e8_shells_u16=w_rots,
    )
    t512_hdr = codec.parse_sc2d_header(t512_blob, verify_law1=True)
    assert (t512_hdr["subflags2d"] & SCAR_SCI2D_SUBFLAG_SCALE_TILE512) != 0
    t512_dec, t512_r, t512_c = codec.decode_sc2d(t512_blob)
    assert (t512_r, t512_c) == (w_rows, w_cols)
    assert max(abs(t512_dec[i] - t512_exp[i]) for i in range(w_rows * w_cols)) < 2e-6
    t512_bad_cols_rej = False
    try:
        codec.pack_precomputed_sc2d(
            rows=2, cols=128, codec_mode=SCAR_SCI2D_CODEC_TWISTED_DUAL_E8,
            subflags2d=(SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES
                        | SCAR_SCI2D_SUBFLAG_SCALE_TILE512),
            row_m_f16=array.array("H", [SCAR_FP16_ONE_BITS] * 2), row_exp2=array.array("h", [0] * 2),
            col_m_f16=array.array("H", [SCAR_FP16_ONE_BITS] * 128), col_exp2=array.array("h", [0] * 128),
            codes_u8=bytearray(4 * 16), block_scales=array.array("H", [SCAR_FP16_ONE_BITS]),
        )
    except ValueError:
        t512_bad_cols_rej = True
    assert t512_bad_cols_rej, "pack_precomputed_sc2d failed to reject SCALE_TILE512 with cols=128!"

    # 1d. Verify Wave U2C-2 DRY helpers: scar_sci2d_scale_count, HC_SC2D_SUBS classifier, should_promote_raw_f16,
    # APEX_EXPERT_CODEC_NAMES (excludes pruned holo4-e8h), and encode_qw4_role_sc2d across all 5 roles!
    sf_t512 = SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_SCALE_TILE512
    assert scar_sci2d_scale_count(4, 512, sf_t512) == 4
    assert scar_sci2d_scale_count(1, 2048, sf_t512) == 4
    assert scar_sci2d_scale_count(4, 128, SCAR_SCI2D_SUBFLAG_FP16_SCALES) == 8
    # Row-geometry fail-closed: rows=8, cols=64 has nb=8 (divisible by 8!) but MUST reject SCALE_TILE512!
    sc_bad_rej = False
    try:
        scar_sci2d_scale_count(8, 64, sf_t512)
    except ValueError:
        sc_bad_rej = True
    assert sc_bad_rej, "scar_sci2d_scale_count failed to reject rows=8, cols=64 under SCALE_TILE512!"
    assert "holo4-e8h" in CODEC_NAME_TO_MODE and "holo4-e8h" not in APEX_EXPERT_CODEC_NAMES
    assert SCAR_SCI2D_CODEC_JOINT_RACE4_E8 in TWISTED_E8_CODEC_MODES and SCAR_SCI2D_CODEC_JOINT_RACE4_E8 in GPU_LATTICE_CODEC_MODES
    assert classify_qwen4_tensor("model.hyper_connection_mixer.input_mix_weight_down.weight", 40) == ("SC2D", SCAR_QW4_ROOT_LAYER, SCAR_QW4_SUB_FINAL_HC_DOWN, 0)
    assert classify_qwen4_tensor("model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", 40) == ("SC2D", 0, SCAR_QW4_SUB_HC_ATTN_UP, 0)
    assert classify_qwen4_tensor("model.layers.0.attn_hyper_connection.block_inject_weight.weight", 40) == ("RAW_F16", 0, SCAR_QW4_SUB_HC_ATTN_INJECT, 0)
    assert classify_qwen4_tensor("model.layers.0.mlp_hyper_connection.block_inject_weight.weight", 40) == ("RAW_F16", 0, SCAR_QW4_SUB_HC_MLP_INJECT, 0)
    assert should_promote_raw_f16(SCAR_QW4_SUB_EMBED_TOKENS, lm_head_int4=True, hc_int4=True) is True
    assert should_promote_raw_f16(SCAR_QW4_SUB_LM_HEAD, lm_head_int4=False, hc_int4=True) is True
    assert should_promote_raw_f16(SCAR_QW4_SUB_LM_HEAD, lm_head_int4=True, hc_int4=False) is False
    assert should_promote_raw_f16(SCAR_QW4_SUB_HC_ATTN_DOWN, lm_head_int4=False, hc_int4=False, layer_idx=0) is True
    assert should_promote_raw_f16(SCAR_QW4_SUB_HC_ATTN_DOWN, lm_head_int4=False, hc_int4=True, layer_idx=0) is False
    # W2-A HC-INT4 shielding: Root FINAL_HC_{DOWN,UP} + L0 HC_{ATTN,MLP}_UP stay RAW_FP16; L1+ HC_*_UP go SC2D!
    assert should_promote_raw_f16(SCAR_QW4_SUB_FINAL_HC_DOWN, lm_head_int4=True, hc_int4=True, layer_idx=SCAR_QW4_ROOT_LAYER) is True
    assert should_promote_raw_f16(SCAR_QW4_SUB_FINAL_HC_UP, lm_head_int4=True, hc_int4=True, layer_idx=SCAR_QW4_ROOT_LAYER) is True
    assert should_promote_raw_f16(SCAR_QW4_SUB_HC_ATTN_UP, lm_head_int4=True, hc_int4=True, layer_idx=0) is True
    assert should_promote_raw_f16(SCAR_QW4_SUB_HC_MLP_UP, lm_head_int4=True, hc_int4=True, layer_idx=0) is True
    assert should_promote_raw_f16(SCAR_QW4_SUB_HC_ATTN_UP, lm_head_int4=True, hc_int4=True, layer_idx=1) is False
    assert should_promote_raw_f16(SCAR_QW4_SUB_HC_MLP_UP, lm_head_int4=True, hc_int4=True, layer_idx=1) is False
    # Verify encode_qw4_role_sc2d (hc_up cols=256 -> coupled-2 INT4_SCAR r=8 sp=8, FWHT_WIDE=0; hc_down cols=512 -> FWHT_WIDE=1 r=0 sp=8!)
    hc_up_blob = codec.encode_qw4_role_sc2d(
        array.array("f", [math.sin(0.11 * i) for i in range(64 * 256)]), 64, 256, "hc_up"
    )
    hc_up_hdr = codec.parse_sc2d_header(hc_up_blob, verify_law1=True)
    assert (hc_up_hdr["subflags2d"] & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) == 0 and hc_up_hdr["num_spikes"] == 8 and hc_up_hdr["scar_rank"] == 8
    assert (hc_up_hdr["subflags2d"] & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0
    hc_sm_blob = codec.encode_qw4_role_sc2d(
        array.array("f", [math.sin(0.11 * i) for i in range(16 * 256)]), 16, 256, "hc_up"
    )
    hc_sm_hdr = codec.parse_sc2d_header(hc_sm_blob, verify_law1=True)
    assert hc_sm_hdr["num_spikes"] == 0 and hc_sm_hdr["scar_rank"] == 0
    hc_dn_blob = codec.encode_qw4_role_sc2d(
        array.array("f", [math.sin(0.11 * i) for i in range(64 * 512)]), 64, 512, "hc_down"
    )
    hc_dn_hdr = codec.parse_sc2d_header(hc_dn_blob, verify_law1=True)
    assert (hc_dn_hdr["subflags2d"] & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0 and hc_dn_hdr["num_spikes"] == 8 and hc_dn_hdr["scar_rank"] == 0
    lmh_blob = codec.encode_qw4_role_sc2d(
        array.array("f", [math.cos(0.07 * i) for i in range(64 * 512)]), 64, 512, "lm_head"
    )
    lmh_hdr = codec.parse_sc2d_header(lmh_blob, verify_law1=True)
    assert (lmh_hdr["subflags2d"] & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0 and lmh_hdr["num_spikes"] == 0 and lmh_hdr["scar_rank"] == 0
    assert len(lmh_blob) == scar_sci2d_precomputed_byte_len(64, 512, SCAR_SCI2D_CODEC_INT4_BLK64, lmh_hdr["subflags2d"])
    # Verify scar_sci2d_precomputed_byte_len & scar_sci2d_build_subflags exact match across modes 3..9!
    for cm_chk in (3, 4, 5, 6, 7, 8, 9):
        sf_chk = scar_sci2d_build_subflags(512, cm_chk, use_tile512=True, use_fwht_wide=True)
        c_st = scar_sci2d_code_stride(cm_chk)
        has_ax = scar_sci2d_has_aux_u16(cm_chk, sf_chk)
        b_chk = codec.pack_precomputed_sc2d(
            rows=2, cols=512, codec_mode=cm_chk, subflags2d=sf_chk,
            row_m_f16=p9_rm, row_exp2=p9_re, col_m_f16=p9_cm, col_exp2=p9_ce,
            codes_u8=bytearray(16 * c_st), block_scales=array.array("H", [0, 0]),
            e8_shells_u16=(array.array("H", [0] * 16) if has_ax else None),
        )
        assert len(b_chk) == scar_sci2d_precomputed_byte_len(2, 512, cm_chk, sf_chk), f"byte_len mismatch mode={cm_chk}"
    # Verify exact 0.0-ULP bijection: FWHT-8(xv[inv_perm])[h] == sum_k rm13_half[h, k] * xv[k] for h=0..7!
    rm13_h = scar_e8h_rm13_signs()[:8]
    xv = [math.sin(0.37 * k + 0.11) for k in range(8)]
    fw8 = [xv[k] for k in SCAR_E8H_FWHT8_INV_PERM]
    for st in (1, 2, 4):
        for i0 in range(0, 8, st * 2):
            for j0 in range(i0, i0 + st):
                a0, b0 = fw8[j0], fw8[j0 + st]
                fw8[j0], fw8[j0 + st] = a0 + b0, a0 - b0
    for h_i in range(8):
        dot_ref = sum(xv[k] * rm13_h[h_i][k] for k in range(8))
        assert abs(fw8[h_i] - dot_ref) < 1e-12, f"RM(1,3) FWHT-8 inv_perm mismatch at h={h_i}!"
    # Verify shared_scar_r8=True (§32.8 item 6: coupled-2 INT4_SCAR r=8 + sp=8)
    sh_r8_blob = codec.encode_qw4_role_sc2d(
        array.array("f", [math.sin(0.13 * i) for i in range(64 * 512)]), 64, 512, "shared_expert", shared_scar_r8=True
    )
    sh_r8_hdr = codec.parse_sc2d_header(sh_r8_blob, verify_law1=True)
    assert sh_r8_hdr["scar_rank"] == 8 and sh_r8_hdr["num_spikes"] == 8 and (sh_r8_hdr["subflags2d"] & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0

    # 2. Verify encode_extended_sc2d + LayerMoESlab + SCARQW41 writer + NaN reject + tracked memoryview_at
    dense_r, dense_c = 64, 512
    mat = array.array("f", [math.sin(0.13 * i) * 0.25 + (3.0 if (i % 64) == 7 else 0.0) for i in range(dense_r * dense_c)])
    imp = array.array("f", [1.0 + 0.01 * (c % 16) for c in range(dense_c)])
    dense_blob = codec.encode_qw4_role_sc2d(mat, dense_r, dense_c, "dense", col_importance_opt=imp)
    _, dr, dc = codec.decode_sc2d(dense_blob)
    assert (dr, dc) == (dense_r, dense_c)

    exp_blob_gu = codec.encode_extended_sc2d(
        array.array("f", [math.cos(0.07 * i) for i in range(64 * 64)]), 64, 64,
        codec_mode=SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, use_fwht_wide=0,
    )
    exp_blob_dn = codec.encode_extended_sc2d(
        array.array("f", [math.sin(0.09 * i) for i in range(64 * 32)]), 64, 32,
        codec_mode=SCAR_SCI2D_CODEC_JOINT_RACE4_E8, use_fwht_wide=0,
    )
    if not codec.runtime_v1_enabled():
        v1_blob_dn = codec.encode_extended_sc2d(
            array.array("f", [math.sin(0.09 * i) for i in range(64 * 32)]), 64, 32,
            codec_mode=SCAR_SCI2D_CODEC_RACE4_TWISTED_E8, use_fwht_wide=0,
        )
        v1_slab_rej = False
        try:
            codec.pack_moe_slab(
                num_experts=1, has_shared=0, top_k=1,
                entries=[(0, SCAR_MOE_PROJ_GATE_UP, exp_blob_gu), (0, SCAR_MOE_PROJ_DOWN, v1_blob_dn)],
            )
        except ValueError:
            v1_slab_rej = True
        assert v1_slab_rej, "pack_moe_slab failed to reject V1-only Mode 4 under SCAR_ENABLE_V1=0!"
    sh_blob_g = codec.encode_extended_sc2d(
        array.array("f", [math.sin(0.05 * i) for i in range(32 * 64)]), 32, 64,
        codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64, use_fwht_wide=0,
    )
    sh_blob_u = codec.encode_extended_sc2d(
        array.array("f", [math.cos(0.06 * i) for i in range(32 * 64)]), 32, 64,
        codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64, use_fwht_wide=0,
    )
    sh_blob_d = codec.encode_extended_sc2d(
        array.array("f", [math.sin(0.08 * i) for i in range(64 * 32)]), 64, 32,
        codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64, use_fwht_wide=0,
    )
    slab = codec.pack_moe_slab(
        num_experts=2, has_shared=1, top_k=1,
        entries=[
            (0, SCAR_MOE_PROJ_GATE_UP, exp_blob_gu), (0, SCAR_MOE_PROJ_DOWN, exp_blob_dn),
            (1, SCAR_MOE_PROJ_GATE_UP, exp_blob_gu), (1, SCAR_MOE_PROJ_DOWN, exp_blob_dn),
            (2, SCAR_MOE_PROJ_SHARED_GATE, sh_blob_g), (2, SCAR_MOE_PROJ_SHARED_UP, sh_blob_u),
            (2, SCAR_MOE_PROJ_SHARED_DOWN, sh_blob_d),
        ],
    )
    # Negative write-time checks on pack_moe_slab: corrupt inner blob + non-uniform moe_inter!
    bad_exp = bytearray(exp_blob_dn)
    bad_exp[-1] ^= 0xFF
    bad_pack_rej = False
    try:
        codec.pack_moe_slab(
            num_experts=2, has_shared=0, top_k=1,
            entries=[
                (0, SCAR_MOE_PROJ_GATE_UP, exp_blob_gu), (0, SCAR_MOE_PROJ_DOWN, bad_exp),
                (1, SCAR_MOE_PROJ_GATE_UP, exp_blob_gu), (1, SCAR_MOE_PROJ_DOWN, exp_blob_dn),
            ],
        )
    except ValueError:
        bad_pack_rej = True
    assert bad_pack_rej, "pack_moe_slab failed to reject corrupt inner SC2D blob!"

    exp_gu_diff = codec.encode_extended_sc2d(
        array.array("f", [math.cos(0.11 * i) for i in range(32 * 64)]), 32, 64,
        codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64, use_fwht_wide=0,
    )
    exp_dn_diff = codec.encode_extended_sc2d(
        array.array("f", [math.sin(0.11 * i) for i in range(64 * 16)]), 64, 16,
        codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64, use_fwht_wide=0,
    )
    diff_inter_rej = False
    try:
        codec.pack_moe_slab(
            num_experts=2, has_shared=0, top_k=1,
            entries=[
                (0, SCAR_MOE_PROJ_GATE_UP, exp_blob_gu), (0, SCAR_MOE_PROJ_DOWN, exp_blob_dn),
                (1, SCAR_MOE_PROJ_GATE_UP, exp_gu_diff), (1, SCAR_MOE_PROJ_DOWN, exp_dn_diff),
            ],
        )
    except ValueError:
        diff_inter_rej = True
    assert diff_inter_rej, "pack_moe_slab failed to reject non-uniform moe_inter across routed experts!"

    with tempfile.TemporaryDirectory() as td:
        out_p = os.path.join(td, "bridge_selftest.qw4.scar")
        with Qw4StreamWriterCtx(codec, out_p, SCAR_QW4_FLAG_HAS_SCACHE_10, 64, 1, 16, 2, 1, 32) as w:
            w.append(SCAR_QW4_ROOT_LAYER, SCAR_QW4_SUB_EMBED_TOKENS, SCAR_QW4_TKIND_RAW_FP16,
                     16, 64, f32_seq_to_le16_finite_bytes([0.01 * i for i in range(16 * 64)]))
            w.append(0, SCAR_QW4_SUB_DN_OUT_PROJ, SCAR_QW4_TKIND_SC2D_BLOB, dense_r, dense_c, dense_blob)
            w.append(0, SCAR_QW4_SUB_MOE_SLAB, SCAR_QW4_TKIND_LAYER_MOE_SLAB, 2, 7, slab, aux0=1)
            bad_nan = struct.pack("<H", 0x7E00) * 64
            rejected = False
            try:
                w.append(0, SCAR_QW4_SUB_INPUT_NORM, SCAR_QW4_TKIND_RAW_FP16, 64, 1, bad_nan)
            except ValueError:
                rejected = True
            assert rejected, "Qw4StreamWriterCtx.append failed to reject NaN RAW_FP16!"
            bad_sc2d = bytearray(dense_blob)
            bad_sc2d[-1] ^= 0xFF
            sc2d_rejected = False
            try:
                w.append(0, SCAR_QW4_SUB_QSA_O_PROJ, SCAR_QW4_TKIND_SC2D_BLOB, dense_r, dense_c, bad_sc2d)
            except ValueError:
                sc2d_rejected = True
            assert sc2d_rejected, "Qw4StreamWriterCtx.append failed to reject corrupt SC2D_BLOB CRC32!"
            bad_slab = bytearray(slab)
            bad_slab[-1] ^= 0xFF
            slab_rejected = False
            try:
                w.append(0, SCAR_QW4_SUB_MOE_SLAB, SCAR_QW4_TKIND_LAYER_MOE_SLAB, 2, 7, bad_slab, aux0=1)
            except ValueError:
                slab_rejected = True
            assert slab_rejected, "Qw4StreamWriterCtx.append failed to reject corrupt inner LAYER_MOE_SLAB!"
            non_canon_rej = False
            try:
                w.append(SCAR_QW4_ROOT_LAYER, SCAR_QW4_SUB_MOE_SLAB, SCAR_QW4_TKIND_LAYER_MOE_SLAB, 2, 7, slab, aux0=1)
            except ValueError:
                non_canon_rej = True
            assert non_canon_rej, "Qw4StreamWriterCtx.append failed to reject non-canonical root LAYER_MOE_SLAB!"

        if not codec.runtime_v1_enabled():
            v1_sc2d_rej = False
            try:
                with Qw4StreamWriterCtx(codec, os.path.join(td, "v1_rej.qw4.scar"), 0, 64, 1, 16, 1, 1, 8) as wv1:
                    wv1.append(0, SCAR_QW4_SUB_DN_OUT_PROJ, SCAR_QW4_TKIND_SC2D_BLOB, 64, 32, v1_blob_dn)
            except ValueError:
                v1_sc2d_rej = True
            assert v1_sc2d_rej, "Qw4StreamWriterCtx.append failed to reject V1-only Mode 4 under SCAR_ENABLE_V1=0!"

        # Full end-to-end outer + inner verify_qw4_file MUST pass on clean container!
        vinfo = codec.verify_qw4_file(out_p, verify_crc=True)
        assert vinfo["num_descriptors"] == 3 and vinfo["d_model"] == 64

        # Forged-outer-CRC negative tests: prove outer Qw4MmapViewCtx passes while verify_qw4_file rejects EVERY case!
        with open(out_p, "rb") as f_ok:
            clean_bytes = f_ok.read()
        desc_sz = ctypes.sizeof(ScarQw4TensorDescV1)
        sh_sz = ctypes.sizeof(ScarMoeSlabHeaderV1)
        en_sz = ctypes.sizeof(ScarMoeExpertEntry)

        def _assert_forged_rejected(mut_buf: bytearray, tag: str) -> None:
            assert_forged_qw4_rejected(codec, mut_buf, td, tag)

        # (a) Tampered inner dense SC2D_BLOB
        b_dense = bytearray(clean_bytes)
        hb = ScarQw4HeaderV1.from_buffer(b_dense, 0)
        td_d = ScarQw4TensorDescV1.from_buffer(b_dense, int(hb.desc_offset) + 1 * desc_sz)
        b_dense[int(td_d.byte_offset) + int(td_d.byte_len) - 1] ^= 0xFF
        del td_d, hb
        _assert_forged_rejected(b_dense, "dense_sc2d")

        # (b) Tampered inner routed expert inside LAYER_MOE_SLAB
        b_routed = bytearray(clean_bytes)
        hb = ScarQw4HeaderV1.from_buffer(b_routed, 0)
        td_s = ScarQw4TensorDescV1.from_buffer(b_routed, int(hb.desc_offset) + 2 * desc_sz)
        s_off = int(td_s.byte_offset)
        sh_b = ScarMoeSlabHeaderV1.from_buffer_copy(b_routed[s_off:s_off + sh_sz])
        em0 = ScarMoeExpertEntry.from_buffer_copy(b_routed[s_off + int(sh_b.entries_offset):s_off + int(sh_b.entries_offset) + en_sz])
        b_routed[s_off + int(em0.rel_offset) + int(em0.byte_len) - 1] ^= 0xFF
        del td_s, hb
        _assert_forged_rejected(b_routed, "slab_routed")

        # (c) Tampered inner shared expert inside LAYER_MOE_SLAB
        b_shared = bytearray(clean_bytes)
        hb = ScarQw4HeaderV1.from_buffer(b_shared, 0)
        td_s = ScarQw4TensorDescV1.from_buffer(b_shared, int(hb.desc_offset) + 2 * desc_sz)
        s_off = int(td_s.byte_offset)
        sh_b = ScarMoeSlabHeaderV1.from_buffer_copy(b_shared[s_off:s_off + sh_sz])
        last_e = int(sh_b.num_entries) - 1
        em_sh = ScarMoeExpertEntry.from_buffer_copy(
            b_shared[s_off + int(sh_b.entries_offset) + last_e * en_sz:s_off + int(sh_b.entries_offset) + (last_e + 1) * en_sz]
        )
        b_shared[s_off + int(em_sh.rel_offset) + int(em_sh.byte_len) - 1] ^= 0xFF
        del td_s, hb
        _assert_forged_rejected(b_shared, "slab_shared")

        # (d) Non-canonical LAYER_MOE_SLAB descriptor (sub_id != SCAR_QW4_SUB_MOE_SLAB)
        b_noncanon = bytearray(clean_bytes)
        hb = ScarQw4HeaderV1.from_buffer(b_noncanon, 0)
        td_s = ScarQw4TensorDescV1.from_buffer(b_noncanon, int(hb.desc_offset) + 2 * desc_sz)
        td_s.sub_id = SCAR_QW4_SUB_QSA_Q_PROJ
        td_s.tensor_id = scar_qw4_make_tensor_id(int(td_s.layer_idx), SCAR_QW4_SUB_QSA_Q_PROJ)
        del td_s, hb
        _assert_forged_rejected(b_noncanon, "slab_noncanon_subid")

        # (e) Structural LayerMoESlab failures (magic, has_shared=2, reserved!=0, dup key, overlapping & unaligned spans)
        e_off_s = int(ScarMoeSlabHeaderV1.from_buffer_copy(slab[:sh_sz]).entries_offset)
        em0_s = ScarMoeExpertEntry.from_buffer_copy(slab[e_off_s:e_off_s + en_sz])
        def _mut_dup(sb: bytearray) -> None:
            em1 = ScarMoeExpertEntry.from_buffer(sb, e_off_s + en_sz)
            em1.expert_id = em0_s.expert_id
            em1.proj_kind = em0_s.proj_kind
        def _mut_overlap(sb: bytearray) -> None:
            em1 = ScarMoeExpertEntry.from_buffer(sb, e_off_s + en_sz)
            em1.rel_offset = em0_s.rel_offset
            em1.byte_len = em0_s.byte_len
        def _mut_unaligned(sb: bytearray) -> None:
            em1 = ScarMoeExpertEntry.from_buffer(sb, e_off_s + en_sz)
            em1.rel_offset = int(em1.rel_offset) + 4
            em1.byte_len = int(em1.byte_len) - 4
        def _mut_reserved(sb: bytearray) -> None:
            sh_m = ScarMoeSlabHeaderV1.from_buffer(sb, 0)
            sh_m.reserved[0] = 1
        def _mut_bad_pk(sb: bytearray) -> None:
            ScarMoeExpertEntry.from_buffer(sb, e_off_s + en_sz).proj_kind = 5
        def _mut_bad_eid(sb: bytearray) -> None:
            ScarMoeExpertEntry.from_buffer(sb, e_off_s + en_sz).expert_id = 999
        for s_tag, mut_s in (
            ("bad_magic", lambda sb: setattr(ScarMoeSlabHeaderV1.from_buffer(sb, 0), "magic", b"FORGED00")),
            ("bad_has_shared", lambda sb: setattr(ScarMoeSlabHeaderV1.from_buffer(sb, 0), "has_shared", 2)),
            ("bad_topk_gt_max", lambda sb: setattr(ScarMoeSlabHeaderV1.from_buffer(sb, 0), "top_k", SCAR_MOE_MAX_TOPK + 1)),
            ("bad_reserved", _mut_reserved),
            ("bad_proj_kind", _mut_bad_pk),
            ("bad_expert_id", _mut_bad_eid),
            ("dup_entry", _mut_dup),
            ("overlap_span", _mut_overlap),
            ("unaligned_span", _mut_unaligned),
        ):
            bad_slab = bytearray(slab)
            mut_s(bad_slab)
            s_rej = False
            try:
                validate_moe_slab_structure(codec, bad_slab, 0, 2)
            except ValueError:
                s_rej = True
            assert s_rej, f"validate_moe_slab_structure failed to reject '{s_tag}'!"
        # Also verify top_k=9 (> SCAR_MOE_MAX_TOPK=8) rejected even when num_experts >= 9!
        slab9 = codec.pack_moe_slab(
            10, 0, 2,
            [
                (e_i, p_k, exp_blob_gu if p_k == SCAR_MOE_PROJ_GATE_UP else exp_blob_dn)
                for e_i in range(10) for p_k in (SCAR_MOE_PROJ_GATE_UP, SCAR_MOE_PROJ_DOWN)
            ],
            verify_inner=False,
        )
        ScarMoeSlabHeaderV1.from_buffer(slab9, 0).top_k = 9
        t9_rej = False
        try:
            validate_moe_slab_structure(codec, slab9, 0, 10)
        except ValueError:
            t9_rej = True
        assert t9_rej, "validate_moe_slab_structure failed to reject top_k=9 (> SCAR_MOE_MAX_TOPK=8)!"

        with Qw4MmapViewCtx(codec, out_p, verify_crc=True) as mv:
            descs = mv.get_descs()
            assert len(descs) == 3 and int(mv.hdr.d_model) == 64
            slab_mv = mv.memoryview_at(int(descs[2].byte_offset), int(descs[2].byte_len))
            assert bytes(slab_mv[:8]) == bytes(slab[:8]) and slab_mv[0] == slab[0]
            # Verify active-view BufferError guard before releasing!
            buf_err = False
            try:
                mv.close()
            except BufferError:
                buf_err = True
            assert buf_err, "Qw4MmapViewCtx.close() failed to block unmap with live memoryview!"
            slab_mv.release()
            del slab_mv
        # Verify post-close get_descs() guard (prevents post-unmap UAF!)
        closed_err = False
        try:
            mv.get_descs()
        except RuntimeError:
            closed_err = True
        assert closed_err, "Qw4MmapViewCtx.get_descs() failed to block post-close call!"
        # Also verify exception unwinding keeps surviving memoryview valid (ZERO SIGSEGV!)
        leaked_mv = None
        try:
            with Qw4MmapViewCtx(codec, out_p, verify_crc=True) as mv2:
                d2 = mv2.get_descs()
                leaked_mv = mv2.memoryview_at(int(d2[2].byte_offset), int(d2[2].byte_len))
                raise RuntimeError("simulated abort with live view")
        except RuntimeError:
            pass
        assert leaked_mv is not None and bytes(leaked_mv[:8]) == bytes(slab[:8])
        leaked_mv.release()
        del leaked_mv

        # Verify patch_sc2d_col_deq scales decoded columns by exact 2^E and passes Law-1 + CRC32!
        w_b0, r_b0, c_b0 = codec.decode_sc2d(exp_blob_dn)
        h_dn = codec.parse_sc2d_header(exp_blob_dn, verify_law1=True)
        deq_dn = int(h_dn["deq_offset"])
        cm_dn = exp_blob_dn[deq_dn + r_b0 * 4:deq_dn + r_b0 * 4 + c_b0 * 2]
        ce_dn = list(struct.unpack(f"<{c_b0}h", exp_blob_dn[deq_dn + r_b0 * 4 + c_b0 * 2:deq_dn + r_b0 * 4 + c_b0 * 4]))
        ce_dn_2x = struct.pack(f"<{c_b0}h", *(e + 1 for e in ce_dn))
        patched_dn = codec.patch_sc2d_col_deq(exp_blob_dn, cm_dn, ce_dn_2x)
        w_b1, r_b1, c_b1 = codec.decode_sc2d(patched_dn)
        assert (r_b1, c_b1) == (r_b0, c_b0)
        max_2x_err = max(abs(w_b1[i] - 2.0 * w_b0[i]) for i in range(len(w_b0)))
        assert max_2x_err < 1.0e-5, f"patch_sc2d_col_deq 2x scale error too high: {max_2x_err}"

        # Verify _ModularLibProxy rejects CDLL builtin attribute shadowing & resolves symlinks
        if isinstance(codec.lib, _ModularLibProxy):
            for bad_attr in ("_name", "_handle", "_FuncPtr", "__bogus_dunder__"):
                assert not hasattr(codec.lib, bad_attr), f"_ModularLibProxy leaked '{bad_attr}'"
            sym_p = Path(td) / Path(codec.lib_path).name
            sym_p.symlink_to(Path(codec.lib_path).resolve())
            sym_codec = ScarCodecLib(str(sym_p))
            assert isinstance(sym_codec.lib, _ModularLibProxy)
            assert len(sym_codec.extract_canonical_e8h_orbits_u16()) == 256
            sym_codec.validate_raw_tensor_bytes(struct.pack("<2f", 1.0, 2.0), 1, 2, SCAR_QW4_TKIND_RAW_FP32)

    print(f"[scar_codec_bridge] --self-test PASS (lib={codec.lib_path}, E8=241, Dual/Race4/Triple+FWHT512 <2e-6, Law1-SC2D+Slab+ForgedCRC+refcounted-mmap OK)")


if __name__ == "__main__":
    run_bridge_self_test()
