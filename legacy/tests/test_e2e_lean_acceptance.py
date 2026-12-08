"""Opaque-Box 4-Tier E2E Acceptance Suite for ScarField T=0 Ablation, Diagnosis & `scar_lean` (Feature F7).

Requirement-driven suite derived strictly from:
  - `ORIGINAL_REQUEST.md` (R1-R3, Acceptance Criteria, Follow-up: MPS + CUDA portability)
  - `PROJECT.md` (Feature Inventory F1-F9, Interface Contracts, Code Layout)
  - `SCOPE.md` (Dual-mode contract vs `--strict` / `SCAR_E2E_STRICT=1`)
  - `AGENTS.md` (Sections 1-6: Zero-Facade, SCache O(1), MoS, Zero-Sync, Post-Backprop, Zero-Gaussian, Peer-Review)
  - `docs/ESTUDO_FLUXO_APRENDIZADO_T0.md` (7 phases, 60 numbered stages, §4 probes)

Counts:
  - Tier 1: 50 tests (`>= 5` per feature F1-F9)
  - Tier 2: 48 tests (`>= 5` per feature F1-F9)
  - Tier 3:  9 tests (cross-feature pairwise combinations)
  - Tier 4:  8 tests (real-world workloads & report completeness)
  - Total : 115 tests
"""

from __future__ import annotations

import ast
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from tests.e2e_bottlenecks.conftest import (
    MAX_DRIVER_BYTES,
    WATCH_OPS,
    assert_driver_memory_bounded,
    assert_mps_fallback_disabled,
    assert_no_mps_fallback_warnings,
    assert_scache_o1_bytes,
    assert_zero_watch_ops,
    cosine_similarity_flat,
    make_harmonic_tensor,
    make_structured_utf8_batch,
    mps_subprocess_env,
    profile_watch_ops_dispatch,
    scan_all_active_paths_for_syncs,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_facades,
    sha256_file,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
PYTHON_EXE = str(VENV_PYTHON if VENV_PYTHON.is_file() else Path(sys.executable))

ESTUDO_PATH = REPO_ROOT / "docs" / "ESTUDO_FLUXO_APRENDIZADO_T0.md"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

DIAGNOSTICO_PATH = REPO_ROOT / "docs" / "DIAGNOSTICO_ARQUITETURA_T0_E_PROTOTIPO_ENXUTO.md"
ABLATE_SCRIPT = REPO_ROOT / "scripts" / "ablate_t0_components.py"
BENCHMARK_SCRIPT = REPO_ROOT / "scripts" / "benchmark_lean_vs_v11_2.py"
ABLATION_REPORT_PATH = REPO_ROOT / "artifacts" / "ablation_t0" / "ablation_report.json"
COMPARISON_REPORT_PATH = REPO_ROOT / "artifacts" / "lean_benchmark" / "comparison_report.json"
SCAR_LEAN_DIR = REPO_ROOT / "scar_lean"
SCAR_LEAN_TEST_FILE = REPO_ROOT / "tests" / "test_scar_lean_t0.py"
SELF_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Embedded Pre-Existing Git Baseline Manifest (Zero Scratch Dependency)
# ---------------------------------------------------------------------------

BASELINE_MODIFIED_64_SHA256: Dict[str, str] = {
    ".agents/skills/system-one-architecture/SKILL.md": "8d6e66b8d5a013f4573274daabec4258a61cab194e9781afa1c77a759653b1f6",
    ".github/workflows/scar_codec_ci.yml": "581f55682e49cd7c8c7bcd024d1397ac6e7637da15f00b953437c4bd9725d58b",
    "AGENTS.md": "c7d4000791ce0fc9e3999df35b37b5b09c51d7a0c08541d6308924fca925e89e",
    "CHANGELOG.md": "4a258b47bf521e4e50c9653e0241b5f9f8e56d8c64f521b4e7819798591925eb",
    "CITATION.cff": "b9f551c201b60288ef1be2d08f75b23e4226665ecce2ff614d598d64b4e7190d",
    "docs/SCARFIELD_V10_FRONTIER_RESEARCH_ROADMAP.md": "605b95355ec53543757e2b919b6c621ce6631e38538c86c497a9e8426536cc7b",
    "examples/04_kv_cache_replacement_demo.py": "bbba25b32ab609eb42e980049ad5beda04cecc92e79ab8b6133ee1b7c6f258ba",
    "mixture_of_scars/__init__.py": "f5f17d9e33a0f26079f55333b6aae3135a7f107472a471e41314c77df7108875",
    "paper_latex/public_data_paper/figures/fig1_scarcodec_public_data.pdf": "0255193580a3935d08f4461e2b5851b786a10cdb9858dd72a46b641172c42482",
    "paper_latex/public_data_paper/figures/fig1_scarcodec_public_data.png": "110a50c2c649a307ed2c6c4d92a44399127338044d43db6dd49d7133ba529650",
    "paper_latex/public_data_paper/main.tex": "0c1c17470847f56bf159ee369cba7716d14244f202ff17d0bd532713a947f817",
    "pyproject.toml": "ceb792ee49883152d72404ad860f28fd95e71da811d91f9301367c30975f3a3a",
    "scar_cache/__init__.py": "60b6ac98f87d4d03b3e6a8fbd16ca6b63f1532eefb091aea26777f00c62c122d",
    "scar_cache/core.py": "28a9268aacf9b20153b84ffffdc7cd35aef9b3ca2fed33874c1801626697ba0d",
    "scar_cache/golden_slice_v4.py": "4dac6545eb5819a81ad19c5b80aa6ee7ffde798c87852969c7e5cde7b7189ace",
    "scar_cache/mos.py": "105e5cd4fc2ddc3c3f8ab4fda65648ef3f23bc3a422ed3bea6b1a953c3c00450",
    "scar_cache/multi_slot.py": "67b4959c86fe1dce39ee46c44797eb407ae01e5f3cdcfc7bab6ed93142af7c14",
    "scar_cache/projections.py": "dd96fc5ca6ddf1daad23758b7668407e30b96fd2ee9297c8ca59af7919246228",
    "scar_cache/sinkhorn_rebasin.py": "66dbc1390bc808276850d797c98e3bda85c6e9a420ad71d100c55fdc633edb3f",
    "scar_cache/speculative_ghost_jump.py": "68aa20579578d9639600e2da5a1a798a445996f317f6cef923c827702e6bba4e",
    "scar_cache/triton_delta.py": "92e478d95817c4fc51a622c258110cd0a766957b06ce03d1c8625a304c9071ad",
    "scar_codec/README.md": "f8202439c64e54c08523935a624740b0d2ed3a66262de290e3cdd89fe2fc1e22",
    "scar_codec/__init__.py": "3b45ba4d2795e2d68d557feb824856d2b239aabedfb686ead55a40c07bb1b1ec",
    "scar_codec/binary_format.py": "648d9eb265f095e850876531754447e4ff954890242747b35d3e1f9e04ab9c2c",
    "scar_codec/c_kernels.c": "22c10b2ccd31b0632a81c84580781723303917816674463e7460e7cfff6e4f7f",
    "scar_codec/cli.py": "0803e9056b3eeb3cf100a7fcd1343faadf4f2a53e09a9f913243a2ca2bdec031",
    "scar_codec/core.py": "0ca74d9cabf542b1f7529ae3fc2f7c2996f1702bd4d663c941e077cb5f9f4e4c",
    "scar_codec/nd_e8.py": "408fb5ed6fc13a4f3b900f3ad7f46e6fd1c655e8385b559288e2ed56589e4c6b",
    "scar_codec/numpy_engine.py": "3c2892ab0fa0a01e981dbc746529c60c4f69d1b3e414f3dc6491ac4b90f39503",
    "scar_codec/pyproject.standalone.toml": "98c268222416ef096e4a3aff4e1bf03da9e07fc57acf96486b09e3e226de4331",
    "scar_codec/zarr_codec.py": "a900edf1c85768c4c222e710bc13e7c1fd5bb43caf7dad66638e915529d0c25b",
    "scar_field/__init__.py": "41f744b045aaba459cad74d584466afa0ef4bd42691e9cc1d2a0e967b52dc365",
    "scar_field/batched_super_fleet.py": "875c864f2d0200cfbfcc7a65f5324d3b82c1b0c42ded57db137e3b2df8409a4a",
    "scar_field/byte_shock_simplex.py": "c8cc16e4b2aea77cefd44c3fd68086d15f06de2eca2d464ffdb850e8b1160335",
    "scar_field/cayley_geodesic.py": "c56182eba60b8e6e6007935be69c6efd99c3b4995ace3489277957a291c7f8a0",
    "scar_field/contrastive_biorth_p1.py": "cf059220544b932fc32c8a4cbade701943950f7bc1264194db8d343e77435c3a",
    "scar_field/e8_lattice.py": "1a57a03b7f98cedadcee0967840436cc31364483538a80c8de247aba770debc8",
    "scar_field/elastic_mos.py": "12b34420d792fbb7b0d3b477ffda8d97a245266e1dba4588f1741467b446576a",
    "scar_field/engine.py": "a7f19f1c19f938f7fa1bcae559113ca58947da89e66154673f3b8f9e1324fdac",
    "scar_field/geodesic_expansion.py": "3060be85382b39fa75a76fa8a40adf113cd0c4d961ddb027c7132ceacbcc305f",
    "scar_field/macro_scout_fleet.py": "1be8f9e1b31bca39fabec4967d68828ed296329564b51633eadaee4d574c774f",
    "scar_field/proper_time_bus.py": "f7244a4ff5e64230784b2b132a7b6a8b9e06004c661939cfcb0dc28298c433f3",
    "scar_field/riemannian_muon.py": "fd5b5c50fc64af70154512492ac4f736c46e09803aeba6eda1136a81861f38df",
    "scar_field/s1_scouts.py": "b05c4eeb65c8a204d79fbc1971aab294a77c4d68554ecc5d7354dbdf9c48485b",
    "scar_field/triton_kernels.py": "fafe2c722cfb6c27e0bcf6dffc3271733be81fe699bd8eeffb0bf741de18ede2",
    "scar_native/__init__.py": "aff88da9ade2d08a933e98059b1d5d3bf55b2041a5c183c6256d289890c593ee",
    "scar_native/chunkwise_wy.py": "61b186ddca66739482b500c8d640ef8950943343098efb2fe49abfc3b39bb17b",
    "scripts/audit_scarcodec_forensic_and_scarfield_synergy.py": "8a5a7a2344e682e80aea8e6b710dc27d8f931de3593f872b7d4d3a329ddfe5bc",
    "scripts/benchmark_physics_lab_full_biorthogonal_v6_2.py": "bd8ab9e3752b861900b7a4da1d34a96b50902815e80f91752b97ad877cb9c42c",
    "scripts/benchmark_scar_codec_biorthogonal_v6_1.py": "eee71cea029a5e47ccfd1b34afd0717a673cc82588fc31c51b4cf1f5c7d4d390",
    "scripts/benchmark_scar_codec_expanded_real_physics_v2_0.py": "71e8a032d3532671b955f3b5a6f9e83e0889fcaa244a91330163c9f9baac15a3",
    "scripts/benchmark_scar_codec_modern_sota_v3_0.py": "629d983aee3ec5a8df7626d46693bade0cef3f5aaaaf50bc9ad9a502a56f5f66",
    "scripts/benchmark_scar_codec_physical_v4_0.py": "b1ebf12a607d3d07ca7030eaf9ae43a07c041f07dda1a301b89f48ef6802668e",
    "scripts/benchmark_scar_codec_public_datasets_v1_0.py": "15153ca93457ae234af703b9fe71346b6baa282e5dd1e92cb10f568b24656ff5",
    "scripts/benchmark_scar_codec_v6_3_forensic_real_data.py": "d0136cb5e3be8012629b1f67a9c549475f2e9aba7be5786e7b6c8dd76fb0dd62",
    "scripts/benchmark_scar_codec_v6_consolidation.py": "16d4efbfdc8e4d08084590c09c355a77a428d564da4721009d142d1d88291da6",
    "scripts/benchmark_scar_codec_zfp_fpack_minheap_v1_1.py": "33653812ff8a8c90c6a358e782bcbcb40fa5bb6e0983c52b05327de6cded53a9",
    "tests/test_multi_slot.py": "dba960f6caaea8a38dd62c82044f85eda900f61c4547c13239c105297092cf6c",
    "tests/test_physics_lab_production_forensic.py": "d0a70ffa31a340c8e6bb293c47ca0b3cddc8479b8ac246b662bc9f537fa02fe2",
    "tests/test_scar_codec_expanded_real_physics.py": "517906d2d41fb64c0706e629ee6806b49f483006135b9c80a7e6c3e93250c25f",
    "tests/test_scar_codec_forensic_and_synergy.py": "c46f0fcd85a6480d0ebd232c1dc7e05113565d268964d4cb002533f451578d63",
    "tests/test_scar_codec_public_datasets.py": "902fadbfefe1aa320d9167c2ec1b33782c3a7c2eec856a5d29903da269a6a699",
    "tests/test_sinkhorn_rebasin.py": "a0f9a050f183198a14a0eb03553fd90b3b4677dc4cfcee4733a5e345e7e0706f",
    "uv.lock": "b9a2a8bf326a971f92113c668194ec027f18f7e8262101d462428972ae169567",
}

BASELINE_UNTRACKED_59_PROD_SHA256: Dict[str, str] = {
    "docs/ESTUDO_FLUXO_APRENDIZADO_T0.md": "196361cd876215002011350a3794a0a082677ec9d01529e7e1d347c1ec1fbacd",
    "docs/M_BENCH_R3_MPS_BENCHMARKS_REPORT.md": "3229fe82a0a0dd9bd958087e19e6efc8015244f841154b13fc1bfbbf811ac2a3",
    "docs/M_BENCH_R4_ARCHITECTURE_AUDIT_AND_PEER_REVIEW.md": "d6e85e32e8fa5cb1d4fbf0f85069f159f96a7f4d91df8be90af084902e8a64e1",
    "docs/R5_LEARNING_VISUALIZATION_PLAN.md": "2198f577f2281c91ac2556207cda2f511ef47361dd482069427e1ab932723817",
    "docs/SCARFIELD_V11_2_COMPARATIVE_PROTOTYPES_REPORT.md": "8c30dba7cd18515e12969c5b552b50782f6fa3b2e10a9a93a882a6ef5977d81c",
    "docs/SCARFIELD_V11_2_PEER_REVIEW_AND_VERIFICATION_REPORT.md": "b4ab4a6e39e487e49c6d6628901e2d4fb3e2d5f252a2a225057fadcdbcaab3a2",
    "scar_field/anti_memorization_eval.py": "7aa4e1ae75b68c6f5d3e9b64964b7d66a9f95f3c58ef9cd67ab628bc75143ac1",
    "scar_field/blind_natural_eval.py": "2c23b6a979738c47ec187679c0a8cedf6163dd057af1e86776408c44b8681a6c",
    "scar_field/harmonic_native_learning.py": "3e12d03c0f472d8b6a20b115fa84a295405c5df347953b762e42ea791d2c759f",
    "scar_field/metal_kernels.py": "ea0acd4f19c2f65751cd85539609be66e9f618a643d9db5dc7fb47d760a5d0cb",
    "scar_field/multihop_v10.py": "382e6022344265331fd6ae1fc1b4b43e0d85ce6eee83e4588582f518672c5de5",
    "scar_field/observatory_snapshot.py": "1036e02abcfa24b18ea4fb99466e1175852daded46e47a312ad3337805c73301",
    "scar_field/point_scar_flow.py": "5afc89365e0a2c36cb625430c143e2fc62d855c7070dd8f67266ded0989ce6b7",
    "scar_field/spectral_init_v10.py": "bc2c59a031084d6af49a90f09e7c1c2aba5d2a424d15004aa2c48ce4e8c1516e",
    "scar_field/tabula_rasa_v10_curriculum.py": "6f609e8b84eef86147926e54d4e10736d62d79fac916b2b62a48fbb99315214c",
    "scar_field/telemetry.py": "1bea1130f31678f991b9aaff34f8897e262a2d2061c3b4642ca4165bd28b32c2",
    "scripts/benchmark_m_bench_r3_r5_mps.py": "94e79dd34eab1b5b7ed93d8fc5ccf861bef57b0999ff85f742c7f9c8013cd4be",
    "scripts/benchmark_scarfield_v11_2_prototypes.py": "06e8b92c8178bda0f136437f39f0a0ef19de2ee7df0f82770cead006381de086",
    "scripts/build_self_contained_colab_4h_notebook.py": "169aef352c5565f719ea7329cc76718d3dfdc151aab135b65394e2c0ba328c2e",
    "scripts/colab_deep_crystal_g4_v11_2.py": "7cceb435940b94b052860b99459021a76f56856e332ba027dc294243b91982db",
    "scripts/colab_progressive_anneal_v11_2.py": "a22f71bd5bc8146a017fe30cf2190494d030e64e3c7df27f9ae6b3b8559e1703",
    "scripts/colab_surgical_c5_mos_head_v11_2.py": "a87cb2b82540ecb6cce47446a690ff573fcc09a5d195fafa45e58a7495601d28",
    "scripts/colab_train_4h_heavy_v11_2.py": "fa763a5b19b2a5b929b2c25154abf5f3af5e2840a33c4fc0bb60f2f1fe1b2f5e",
    "scripts/colab_train_overnight_a100_v11_2.py": "a15552278ac772aca90c00a886f09b8f2245fa88be10fd924775046ca6945ecb",
    "scripts/colab_train_scar_field_v11_harmonic_tabula_rasa.py": "81bf80302f47a43a0e5a7f6b9cb5662c9c4c0109b3972103230b1b0d18429780",
    "scripts/export_and_eval_local_scarfield.py": "2ebfb06977362294d9e78b2ff8433e1f38de7c58bf63ec9ec42067496368f76a",
    "scripts/run_anti_memorization_eval.py": "e3cdc845764b4bb53140ca05bab23b3bc1cbe613c58b7d8e4df3fd80b25b087c",
    "scripts/run_m_bench_r4_learning_3d_mps.py": "de7db3356229e959418f4006b1a426a27c1456ac45f488c74f3ea4d9668cb870",
    "tests/e2e_bottlenecks/__init__.py": "518207d628c66cef9e63b011cef890a4c03ed1c793342c8140b6b5c72d9c09cd",
    "tests/e2e_bottlenecks/conftest.py": "af5fde23541eb447da1fa020fe58df987a5e48bced1d638b7b721aeff53cb0b9",
    "tests/e2e_bottlenecks/test_tier1_bottlenecks.py": "dc25ce945f3c1032f22d5ef1a9fd9986446ce660042b79955443ad81a3164f59",
    "tests/e2e_bottlenecks/test_tier2_boundaries.py": "6b0320ecabdb5bed13b2297288b96653aa1e2824a228edc7d05c6b4877851408",
    "tests/e2e_bottlenecks/test_tier3_combinations.py": "986375bb4d0d0286062ed051a01ff255e898d8c283b64dddd8848306681c1699",
    "tests/e2e_bottlenecks/test_tier4_workloads.py": "47cb528f375a99988c120581b50b265bedff932ea499551f5da3be2ee9f3f103",
    "tests/e2e_bottlenecks/test_tier5_adversarial.py": "2e95360eceb7cc77b75861f508ecb3afa1e5bf1bf7a6fcc45a6f0d0d5bd59fd5",
    "tests/e2e_r1_r5/README.md": "30d8a8cd34f3d3be4b3f3940f41f309472dc8ad7f609d7716698fa6ef89061d0",
    "tests/e2e_r1_r5/__init__.py": "7a7211f6321b0a203a5db69fb6f6cca30614f65f73c40639665da7243bd0ac63",
    "tests/e2e_r1_r5/conftest.py": "ad0bfa5ea1d91b5fd6cb4995fcba6f5c6a162a02441e7e0795426783aa82ee7b",
    "tests/e2e_r1_r5/test_tier1_features.py": "741d678c64dceef75697a87fafeb1eb9a270e3f851193701ada0d98c29dfef4b",
    "tests/e2e_r1_r5/test_tier2_boundaries.py": "691cfa4f1b7047256eb5a735e465c6b324614da8dd1a59bd0fab9008cb9dfa00",
    "tests/e2e_r1_r5/test_tier3_cross_feature.py": "674910a0ee6199ec5120f3a0785826c1db93bf04d70c34a3d94667a6f3c78745",
    "tests/e2e_r1_r5/test_tier4_workloads.py": "ccf2ff892f4894df380fd8dd5a9b695b9f7e42251ed893479dbfdc6f6b98a067",
    "tests/test_anti_memorization_eval.py": "96a0b7dbca1ee8e91e7ce5daef2914102603b36329a62c3c071100fedf549722",
    "tests/test_bus_learning_m2.py": "fca302c742c845fde1a7b42427447ba2b9104a363403275356c02e3cb8ccff98",
    "tests/test_harmonic_native_learning.py": "eb538f09a6557d99cf824356fbc7eff7c4c45481ab848705d978d6348dc8a850",
    "tests/test_m_bench_r3_r5.py": "3d6997a6ba0b05d561c12e605a9014cba41d8bb90c34c4e051d627bf9c264b06",
    "tests/test_m_bench_r4_learning_3d.py": "3feb5aa77d715427b29b3152469f9a771e5dc0b1d4827138585ea776d482954e",
    "tests/test_m_purge_r3_fixes.py": "aec319bdfb79fa938ab66d9d21ab8953a183afaab2c7064f58be79cee61c2b1e",
    "tests/test_m_scar_op_organs_sm1.py": "8d2e94921feec832dc35d2086028a3b222218950c7f825dd555b50622fb6808f",
    "tests/test_m_scar_op_organs_sm2.py": "57ace9e9178393437acfee3f9f550b4327f1d7b7a2b584ec8cd86c44cb1d4a53",
    "tests/test_m_scarfield_mps.py": "e03a76281e5d1148631796a4d30ccc80c6f580fd4ee71404c3b5e9f7374c50f1",
    "tests/test_metal_kernels_m1.py": "2dab2f88c9c7d33a2c0913d6215b5e1bae990be0f9b554bac9734071037fc914",
    "tests/test_mos_m3.py": "978901899d13af140a4d0634d230062e5d7d2a512910c47bdcd56fff2582923f",
    "tests/test_scar_codec_v6_4_hardening.py": "a49e41ee35d4bfccb8f480bf7b6016a36e5519f1810a00b1f24d4fdf436c1757",
    "tests/test_scar_codec_v6_5_hardening.py": "20d15d1d1b5e4a15bb264500aa7af289ce48f561d734ef353ec4172e55ca9025",
    "tests/test_scar_field_v11_1_hardening.py": "2c221cade7e2f08cbd68d894abc9e9c40a33997e6d7e117fc56988924194fa45",
    "tests/test_scar_field_v11_2_e2e_verification.py": "ccea96ae1fcd54c4d4eae08d16c6054da785ed0eb8ab852ccd1a8383181eed72",
    "tests/test_scar_field_v11_2_hardening.py": "5afa61f0a1d6dcaceef6b68e669df96f0aa16fdb4e908c9159d99c434ea881e0",
    "tests/test_zerosync_m4.py": "caf9c896a85661f3a44716fae835028333656d5194b847235154097bfe50e4f2",
}

BASELINE_DELETED_558_COUNT = 558
BASELINE_DELETED_558_LIST_SHA256 = "7fe66c6970444c55ce929922a3eb8e68a5d73fce2cfced0477067d321caf62f4"

PREEXISTING_UNTRACKED_PREFIXES = (
    "adversarial/",
    "artifacts/colab_heavy_4h/",
    "artifacts/local_crystal_export_20261128/",
    "artifacts/local_train_1h_20261128/",
    "artifacts/overnight_blackwell_95gb/",
    "tests/e2e_bottlenecks/",
    "tests/e2e_r1_r5/",
)

ALLOWED_PARALLEL_FILES = frozenset({
    "scripts/ablate_t0_components.py",
    "scripts/benchmark_lean_vs_v11_2.py",
    "docs/DIAGNOSTICO_ARQUITETURA_T0_E_PROTOTIPO_ENXUTO.md",
    "tests/test_scar_lean_t0.py",
    "tests/test_e2e_lean_acceptance.py",
})

ALLOWED_PARALLEL_PREFIXES = (
    "scar_lean/",
    "artifacts/ablation_t0/",
    "artifacts/lean_benchmark/",
)

# Narrowly scoped F6 audit allowlist for verified external user/Colab sync edits
# (2 files cleared via Sentinel Notice 2026-11-30T20:43:54Z & teamwork_explorer_f6_audit;
# +7 files cleared by Project Orchestrator 2026-11-30T21:11:33Z after M1 Forensic Auditor e05991a6
# traced them to independent conversation 2b3990be-2635-4b7d-98c1-2d81f1cbd3e0 — 9 files total).
AUTHORIZED_EXTERNAL_SYNC_FILES = frozenset({
    "scripts/colab_surgical_c5_mos_head_v11_2.py",
    "scar_field/byte_shock_simplex.py",
    "scar_field/batched_super_fleet.py",
    "scar_field/harmonic_native_learning.py",
    "scar_field/proper_time_bus.py",
    "scar_field/geodesic_expansion.py",
    "scar_cache/speculative_ghost_jump.py",
    "scar_field/engine.py",
    "tests/test_scar_field_v11_2_e2e_verification.py",
})

# Read-only provenance allowlist for concurrent external-session untracked files
# (detected 2026-12-01T01:13Z outside Teamwork; verified read-only via SHA-256).
AUTHORIZED_EXTERNAL_UNTRACKED_FILES: Dict[str, str] = {
    "docs/RELATORIO_AUDITORIA_PODAS_CAPACIDADE.md": "39f4af68c8c52a9b93d908f6667da7d4d3248d20b400cbb319c55ce6ac7358aa",
    "docs/PLANO_MIGRACAO_NATIVA_TITAN.md": "3106ab4b9357e5f9d485418c3ee1181bbb2773a12dd95e721ee4b217ab778c60",
}
AUTHORIZED_EXTERNAL_UNTRACKED_PREFIXES: Tuple[str, ...] = ("native/",)

EXPECTED_STAGE_COUNTS_BY_PHASE: Dict[int, int] = {
    0: 6,
    1: 9,
    2: 7,
    3: 3,
    4: 9,
    5: 19,
    6: 7,
}


# ---------------------------------------------------------------------------
# Dual-Mode Gating & Hardware Fixtures
# ---------------------------------------------------------------------------

def is_strict_e2e(config: Optional[pytest.Config] = None) -> bool:
    env_flag = os.environ.get("SCAR_E2E_STRICT", "0").strip().lower() in {"1", "true", "yes"}
    cli_flag = bool(config.getoption("strict", default=False)) if config is not None else False
    return env_flag or cli_flag


def _require_or_skip(condition: bool, message: str, *, strict: bool) -> None:
    if condition:
        return
    if strict:
        pytest.fail(f"[strict-mode] Required deliverable missing: {message}")
    pytest.skip(f"[contract-mode] Pending M1/M2/M3 artifact: {message}")


def _safe_relpath(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def _require_file(path: Path, label: str, *, strict: bool) -> Path:
    _require_or_skip(path.is_file(), f"{label} ({_safe_relpath(path)})", strict=strict)
    return path


def _require_scar_lean(*, strict: bool) -> Tuple[Any, Any, Any, Any]:
    init_py = SCAR_LEAN_DIR / "__init__.py"
    _require_or_skip(init_py.is_file(), "scar_lean package (scar_lean/__init__.py)", strict=strict)
    import scar_lean
    return (
        scar_lean,
        getattr(scar_lean, "LeanScarConfig"),
        getattr(scar_lean, "LeanScarEngine"),
        getattr(scar_lean, "LeanScarTrainer"),
    )


def _load_json_report(
    report_path: Path,
    script_path: Optional[Path],
    label: str,
    *,
    strict: bool,
    tmp_path: Optional[Path] = None,
    device: str = "cpu",
    extra_cli_args: Sequence[str] = (),
) -> Dict[str, Any]:
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    alt_quick = report_path.parent / "ablation_report_cpu_quick.json"
    if not strict and report_path == ABLATION_REPORT_PATH and alt_quick.is_file():
        return json.loads(alt_quick.read_text(encoding="utf-8"))
    if strict:
        _require_or_skip(False, f"{label} ({_safe_relpath(report_path)})", strict=True)
    if script_path is not None and script_path.is_file() and tmp_path is not None:
        out_p = tmp_path / report_path.name
        proc = _run_cli(script_path, ["--device", device, "--mode", "quick", *extra_cli_args, "--out-json", str(out_p)])
        assert proc.returncode == 0, f"{script_path.name} failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
        assert out_p.is_file(), f"{script_path.name} did not emit {out_p}"
        return json.loads(out_p.read_text(encoding="utf-8"))
    _require_or_skip(False, f"{label} ({_safe_relpath(report_path)})", strict=strict)
    raise AssertionError("Unreachable")


def _run_cli(script_path: Path, args: Sequence[str], *, env_extra: Optional[Dict[str, str]] = None, timeout: Optional[int] = None) -> subprocess.CompletedProcess[str]:
    env = mps_subprocess_env()
    env["PYTHONPATH"] = str(REPO_ROOT)
    if env_extra:
        env.update(env_extra)
    eff_timeout = timeout if timeout is not None else (360 if torch.cuda.is_available() else 180)
    return subprocess.run(
        [PYTHON_EXE, str(script_path), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=eff_timeout,
    )


@pytest.fixture(autouse=True)
def mps_hygiene_cleanup():
    yield
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def enforce_no_mps_fallback():
    assert_mps_fallback_disabled()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught
    assert_no_mps_fallback_warnings(caught)


@pytest.fixture(scope="session")
def mps_device() -> torch.device:
    if not torch.backends.mps.is_available():
        pytest.skip("Apple Metal MPS device (mps:0) is unavailable.")
    return torch.device("mps")


@pytest.fixture(scope="session")
def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable.")
    return torch.device("cuda:0")


# ---------------------------------------------------------------------------
# Deterministic Zero-Gaussian Helpers & AST Portability Scanners
# ---------------------------------------------------------------------------

def _mps_excluded_by_markexpr(config: Optional[pytest.Config]) -> bool:
    if config is None:
        return False
    markexpr = str(getattr(config.option, "markexpr", "") or "").lower()
    return bool(re.search(r"\bnot\s+mps\b", markexpr))


def _available_devices_for_test(config: Optional[pytest.Config] = None) -> List[torch.device]:
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available() and not _mps_excluded_by_markexpr(config):
        devs.append(torch.device("mps"))
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    return devs


def _cosine_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    af = a.detach().float()
    bf = b.detach().float()
    na = af.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    nb = bf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return ((af / na) * (bf / nb)).sum(dim=-1)


def _build_parallel_quads_tensor(quads: Sequence[Tuple[str, str, str, str]], max_len: int = 64) -> torch.Tensor:
    out = torch.full((len(quads), 4, max_len), 32, dtype=torch.long)
    for qi, quad in enumerate(quads):
        for li, text in enumerate(quad):
            raw = text.encode("utf-8")[:max_len]
            if raw:
                out[qi, li, : len(raw)] = torch.tensor(list(raw), dtype=torch.long)
    return out


def _build_sft_batch(turns_batch: Sequence[Sequence[Tuple[str, str]]], seq_len: int = 96, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    from scar_field.engine import encode_sft_dialogue_bytes_and_mask

    bsz = len(turns_batch)
    bx = torch.full((bsz, seq_len), 32, dtype=torch.long)
    mx = torch.zeros((bsz, seq_len - 1), dtype=torch.float32)
    for i, turns in enumerate(turns_batch):
        arr_u8, mask_f32 = encode_sft_dialogue_bytes_and_mask(list(turns))
        n = min(seq_len, len(arr_u8))
        bx[i, :n] = torch.tensor(arr_u8[:n].tolist(), dtype=torch.long)
        m_n = min(seq_len - 1, len(mask_f32))
        mx[i, :m_n] = torch.tensor(mask_f32[:m_n].tolist(), dtype=torch.float32)
    return bx.to(device), mx.to(device)


def _extract_device_metrics_float(metrics: Dict[str, Any], key: str) -> float:
    val = metrics[key]
    if isinstance(val, torch.Tensor):
        return float(val.detach().cpu().float())
    return float(val)


_TORCH_DEVICE_FACTORIES = frozenset({
    "tensor", "as_tensor", "zeros", "zeros_like", "ones", "ones_like",
    "empty", "empty_like", "full", "full_like", "arange", "linspace",
    "eye", "rand", "randn", "randperm",
})


def _extract_hardcoded_mps_or_cpu(
    expr: ast.AST,
    torch_aliases: Set[str],
    device_fn_aliases: Set[str],
) -> Optional[str]:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        low = expr.value.strip().lower()
        if low in ("mps", "cpu") or low.startswith(("mps:", "cpu:")):
            return repr(expr.value)
    if isinstance(expr, ast.Call):
        fn = expr.func
        is_torch_device = (
            isinstance(fn, ast.Attribute)
            and fn.attr == "device"
            and isinstance(fn.value, ast.Name)
            and fn.value.id in torch_aliases
        ) or (isinstance(fn, ast.Name) and fn.id in device_fn_aliases)
        if is_torch_device:
            for a in expr.args[:1]:
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    low = a.value.strip().lower()
                    if low in ("mps", "cpu") or low.startswith(("mps:", "cpu:")):
                        return f"torch.device({a.value!r})"
            for kw in expr.keywords:
                if kw.arg in ("type", "device") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    low = kw.value.value.strip().lower()
                    if low in ("mps", "cpu") or low.startswith(("mps:", "cpu:")):
                        return f"torch.device({kw.value.value!r})"
    return None


def _mps_orelse_lacks_cuda_parity(orelse: List[ast.AST]) -> bool:
    """Return True if an `if *.type == 'mps'` else/elif chain raises or omits CUDA/generic handling."""
    if not orelse:
        return False
    if any(isinstance(stmt, ast.Raise) for stmt in orelse):
        return True
    if all(isinstance(stmt, ast.Pass) for stmt in orelse):
        return True
    if len(orelse) == 1 and isinstance(orelse[0], ast.If):
        elif_node = orelse[0]
        cond_s = ast.unparse(elif_node.test)
        if "cuda" in cond_s.lower():
            # `elif dev.type == 'cuda'`: check that CUDA branch itself doesn't raise
            return any(isinstance(stmt, ast.Raise) for stmt in elif_node.body)
        if not elif_node.orelse:
            return True
        return _mps_orelse_lacks_cuda_parity(elif_node.orelse)
    return False


def _scan_device_agnostic_portability(roots: Sequence[Path]) -> List[str]:
    """Audit active modules for MPS-only/CPU-only hardcoding or non-CPU linalg calls."""
    violations: List[str] = []
    boundary_names = {
        "__init__", "__post_init__", "__repr__", "__str__",
        "main", "main_cli", "to_dict", "from_dict", "to_host_dict",
        "flush_async_telemetry", "flush_metrics_host", "flush_host",
    }
    for root in roots:
        py_files = [root] if root.is_file() else sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
        for p in py_files:
            rel = _safe_relpath(p)
            src_text = p.read_text(encoding="utf-8")
            src_lines = src_text.splitlines()
            tree = ast.parse(src_text)
            torch_aliases: Set[str] = {"torch"}
            device_fn_aliases: Set[str] = set()
            factory_fn_aliases: Set[str] = set()
            for imp in ast.walk(tree):
                if isinstance(imp, ast.Import):
                    for alias in imp.names:
                        if alias.name == "torch":
                            torch_aliases.add(alias.asname or "torch")
                elif isinstance(imp, ast.ImportFrom) and imp.module == "torch":
                    for alias in imp.names:
                        as_name = alias.asname or alias.name
                        if alias.name == "device":
                            device_fn_aliases.add(as_name)
                        elif alias.name in _TORCH_DEVICE_FACTORIES:
                            factory_fn_aliases.add(as_name)
            for node in tree.body:
                fns: List[Tuple[str, ast.AST]] = []
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fns.append((node.name, node))
                elif isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            fns.append((f"{node.name}.{item.name}", item))
                for qname, fn in fns:
                    short_name = qname.split(".")[-1]
                    is_boundary = short_name in boundary_names or short_name.startswith(("save_", "load_", "export_", "flush_", "cli_"))
                    for sub in ast.walk(fn):
                        if isinstance(sub, ast.Call):
                            fn_expr = sub.func
                            if isinstance(fn_expr, ast.Attribute) and fn_expr.attr == "to" and not is_boundary:
                                for a in sub.args:
                                    hit = _extract_hardcoded_mps_or_cpu(a, torch_aliases, device_fn_aliases)
                                    if hit is not None:
                                        violations.append(f"{rel}:{sub.lineno} {qname} hardcoded .to({hit})")
                                for kw in sub.keywords:
                                    if kw.arg == "device":
                                        hit = _extract_hardcoded_mps_or_cpu(kw.value, torch_aliases, device_fn_aliases)
                                        if hit is not None:
                                            violations.append(f"{rel}:{sub.lineno} {qname} hardcoded .to(device={hit})")
                            is_torch_factory = (
                                isinstance(fn_expr, ast.Attribute)
                                and fn_expr.attr != "device"
                                and isinstance(fn_expr.value, ast.Name)
                                and fn_expr.value.id in torch_aliases
                            ) or (isinstance(fn_expr, ast.Name) and fn_expr.id in factory_fn_aliases)
                            if is_torch_factory and not is_boundary:
                                for kw in sub.keywords:
                                    if kw.arg == "device":
                                        hit = _extract_hardcoded_mps_or_cpu(kw.value, torch_aliases, device_fn_aliases)
                                        if hit is not None:
                                            call_name = f"{fn_expr.value.id}.{fn_expr.attr}" if isinstance(fn_expr, ast.Attribute) else fn_expr.id
                                            violations.append(f"{rel}:{sub.lineno} {qname} hardcoded {call_name}(..., device={hit})")
                            if isinstance(fn_expr, ast.Attribute) and fn_expr.attr in ("synchronize",):
                                if isinstance(fn_expr.value, ast.Attribute) and fn_expr.value.attr in ("mps", "cuda") and not is_boundary:
                                    violations.append(f"{rel}:{sub.lineno} {qname} calls .{fn_expr.value.attr}.synchronize()")
                            if isinstance(fn_expr, ast.Attribute) and fn_expr.attr in {"svd", "eigh", "qr", "solve", "cholesky", "inv", "pinv", "lstsq"}:
                                if isinstance(fn_expr.value, ast.Attribute) and fn_expr.value.attr == "linalg":
                                    if not is_boundary:
                                        src_line = src_lines[sub.lineno - 1] if 0 < sub.lineno <= len(src_lines) else ""
                                        if "cpu" not in src_line:
                                            guarded_cpu = False
                                            for parent in ast.walk(fn):
                                                if isinstance(parent, ast.If) and "cpu" in ast.unparse(parent.test) and "==" in ast.unparse(parent.test):
                                                    if any(c is sub for c in ast.walk(ast.Module(body=parent.body, type_ignores=[]))):
                                                        guarded_cpu = True
                                                        break
                                            if not guarded_cpu:
                                                violations.append(f"{rel}:{sub.lineno} {qname} unguarded torch.linalg.{fn_expr.attr}()")
                        if isinstance(sub, ast.If) and not is_boundary:
                            cond_s = ast.unparse(sub.test)
                            if ".type == 'mps'" in cond_s or '.type == "mps"' in cond_s:
                                if not sub.orelse:
                                    body_s = ast.unparse(ast.Module(body=sub.body, type_ignores=[]))
                                    if "mps" not in body_s.lower() and "msl" not in body_s.lower():
                                        violations.append(f"{rel}:{sub.lineno} {qname} mps-only branch without cuda/generic parity")
                                elif _mps_orelse_lacks_cuda_parity(sub.orelse):
                                    violations.append(f"{rel}:{sub.lineno} {qname} mps-only branch with raising/incomplete else lacking cuda parity")
    return violations


def _is_nontrivial_stmt(stmt: ast.AST) -> bool:
    if isinstance(stmt, ast.Pass):
        return False
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Constant, ast.Ellipsis if hasattr(ast, "Ellipsis") else ast.Constant)):
        return False
    if isinstance(stmt, ast.Return) and (stmt.value is None or isinstance(stmt.value, ast.Constant)):
        return False
    return True


def _count_nontrivial_defs(py_path: Path) -> int:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    count = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(_is_nontrivial_stmt(s) for s in node.body):
                count += 1
        elif isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if any(_is_nontrivial_stmt(s) for m in methods for s in m.body):
                count += 1
    return count


def _collect_ast_code_identifiers(roots: Sequence[Path]) -> Set[str]:
    """Collect lowercase identifier/attribute/def tokens from non-comment, non-docstring AST nodes."""
    tokens: Set[str] = set()
    for root in roots:
        py_files = [root] if root.is_file() else sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
        for p in py_files:
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    tokens.add(node.id.lower())
                elif isinstance(node, ast.Attribute):
                    tokens.add(node.attr.lower())
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    tokens.add(node.name.lower())
                elif isinstance(node, ast.alias):
                    tokens.add(node.name.lower())
                    if node.asname:
                        tokens.add(node.asname.lower())
    return tokens


def _git_porcelain_entries() -> List[Tuple[str, str]]:
    if not (REPO_ROOT / ".git").exists():
        return []
    out = subprocess.check_output(["git", "status", "--porcelain", "-uall"], cwd=str(REPO_ROOT), text=True)
    entries: List[Tuple[str, str]] = []
    for raw in out.splitlines():
        if not raw.strip():
            continue
        code = raw[:2]
        path_part = raw[3:]
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1]
        entries.append((code, path_part))
    return entries


# ===========================================================================
# TIER 1 — Isolated Feature & Contract Verification (50 tests)
# ===========================================================================

# --- Feature F1: 7-Phase / 60-Stage Architectural Diagnosis (5 tests) --------

@pytest.mark.tier1
def test_t1_f1_01_reference_study_has_exact_7_phases_and_60_stages() -> None:
    text = ESTUDO_PATH.read_text(encoding="utf-8")
    phases = re.findall(r"^### Fase (\d+)\b", text, flags=re.MULTILINE)
    stages = re.findall(r"^#### Etapa (\d+)\.(\d+)\b", text, flags=re.MULTILINE)
    assert [int(p) for p in phases] == list(range(7)), f"Expected Fase 0..6, got {phases}"
    assert len(stages) == 60, f"Expected 60 stages, got {len(stages)}"
    counts: Dict[int, int] = {}
    for ph_s, st_s in stages:
        ph_i = int(ph_s)
        counts[ph_i] = counts.get(ph_i, 0) + 1
    assert counts == EXPECTED_STAGE_COUNTS_BY_PHASE


@pytest.mark.tier1
def test_t1_f1_02_agents_md_has_exact_14_canonical_components() -> None:
    text = AGENTS_PATH.read_text(encoding="utf-8")
    sec42 = text.split("### 4.2", 1)[1].split("## 5.", 1)[0]
    items = re.findall(r"^(\d+)\.\s+\*\*", sec42, flags=re.MULTILINE)
    assert [int(x) for x in items] == list(range(1, 15)), f"Expected 14 components, got {items}"
    assert "@torch.no_grad()" in text
    assert "34.8 KB" in text and ("opcional" in text.lower() or "sem teto" in text.lower())
    assert "CUDA" in text and "MPS" in text
    assert "WebGPU/WGSL" in text


def _covered_stages_in_text(text: str) -> Set[Tuple[int, int]]:
    covered: Set[Tuple[int, int]] = set()
    for ph_s, st_s in re.findall(r"\b(\d+)\.(\d+)\b", text):
        covered.add((int(ph_s), int(st_s)))
    for ph1_s, lo_s, ph2_s, hi_s in re.findall(r"\b(\d+)\.(\d+)\s*[`]*\s*[–—-]\s*[`]*\s*(\d+)\.(\d+)\b", text):
        ph1, lo, ph2, hi = int(ph1_s), int(lo_s), int(ph2_s), int(hi_s)
        if ph1 == ph2 and lo <= hi <= 25:
            for st in range(lo, hi + 1):
                covered.add((ph1, st))
    return covered


@pytest.mark.tier1
def test_t1_f1_03_diagnostic_report_covers_all_7_phases_and_60_stages(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    covered = _covered_stages_in_text(text)
    for ph, n_st in EXPECTED_STAGE_COUNTS_BY_PHASE.items():
        assert re.search(rf"\bFase\s+{ph}\b", text), f"Missing Fase {ph} in diagnostic report"
        for st in range(1, n_st + 1):
            assert (ph, st) in covered, f"Missing stage {ph}.{st} in diagnostic report"


@pytest.mark.tier1
def test_t1_f1_04_diagnostic_classifies_scar_operator_and_14_components(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    for term in ("e8", "vernier", "scar_poles", "mos", "scache"):
        assert term in low, f"Diagnostic report missing scar operator term: {term}"
    for cls_word in ("essencial", "substitu", "redundante"):
        assert cls_word in low, f"Diagnostic report missing classification category '{cls_word}'"
    for comp_kw in (
        "gosset e8",
        "vernier",
        "sterbenz",
        "cayley",
        "gate g0",
        "byteshock",
        "tsallis-1.5",
        "chunkwise wy",
        "behrens",
        "tri-compass",
        "ghost-jump",
        "sinkhorn",
        ".uscar",
        "pointscarflow",
    ):
        assert comp_kw in low, f"Diagnostic report missing §4.2 canonical component reference: {comp_kw}"


@pytest.mark.tier1
def test_t1_f1_05_diagnostic_documents_known_baseline_bottlenecks_and_defects(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    assert "_credit_bus_joint_o1_" in text or "recomput" in low
    assert "mosgeodesicdomainbank" in low or "elastic_mos" in low
    assert "588" in text or "rep3" in low
    assert "mps" in low and "cuda" in low, "Diagnostic report must explicitly analyze BOTH MPS and CUDA"


# --- Feature F2: Reproducible Ablation Harness (5 tests) -------------------

@pytest.mark.tier1
def test_t1_f2_01_ablate_cli_exists_and_help_contract(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    proc = _run_cli(script, ["--help"])
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    help_txt = proc.stdout + proc.stderr
    for flag in ("--device", "--mode", "--out-json"):
        assert flag in help_txt, f"Missing CLI flag {flag} in --help"
    for dev_opt in ("cpu", "mps", "cuda", "auto"):
        assert dev_opt in help_txt, f"Missing --device option {dev_opt} in --help"


def _extract_ablation_arm_metrics(arm: Dict[str, Any]) -> Dict[str, float]:
    learning = arm.get("learning", arm)
    scache = arm.get("scache_o1", arm)
    num = arm.get("numerical_integrity", arm)
    perf = arm.get("performance_and_sync", arm)
    start_val = learning.get("loss_cap_start")
    end_val = learning.get("loss_cap_end")
    delta_val = learning.get("delta_loss", learning.get("loss_cap_delta"))
    if delta_val is None and start_val is not None and end_val is not None:
        delta_val = float(end_val) - float(start_val)
    scache_delta = scache.get("scache_delta_bytes", scache.get("delta_bytes"))
    nan_cnt = num.get("nan_inf_count")
    ms_step = perf.get("ms_per_step_steady", perf.get("s_per_step_steady"))
    out: Dict[str, float] = {}
    for k, v in (
        ("loss_cap_start", start_val),
        ("loss_cap_end", end_val),
        ("delta_loss", delta_val),
        ("scache_delta_bytes", scache_delta),
        ("nan_inf_count", nan_cnt),
        ("ms_per_step", ms_step),
    ):
        assert v is not None, f"Ablation arm missing metric '{k}': {arm}"
        out[k] = float(v)
        assert math.isfinite(out[k]), f"Non-finite '{k}' in ablation arm: {v}"
    return out


@pytest.mark.tier1
def test_t1_f2_02_ablate_quick_cpu_runs_and_writes_valid_json(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    out_json = tmp_path / "ablation_cpu_quick.json"
    proc = _run_cli(
        script,
        ["--device", "cpu", "--mode", "quick", "--arms", "A0_full_v11_2,A1_minimal_baseline", "--n-steps", "4", "--out-json", str(out_json)],
    )
    assert proc.returncode == 0, f"Ablation CPU quick failed: {proc.stderr}\n{proc.stdout}"
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and len(data.get("arms", data)) >= 2


@pytest.mark.tier1
def test_t1_f2_03_ablate_report_isolates_scar_operator_variants(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    data = _load_json_report(
        ABLATION_REPORT_PATH,
        script,
        "Ablation JSON report",
        strict=strict,
        tmp_path=tmp_path,
        extra_cli_args=("--arms", "A0_full_v11_2,B1_no_e8_continuous_float,B2_crystal_only,B4_no_ternary_scars,B5_no_symplectic_scars,B6_mos_top1", "--n-steps", "4"),
    )
    arms = data.get("arms") or data.get("ablations") or data.get("results") or []
    assert isinstance(arms, (list, dict)) and len(arms) >= 4
    blob = json.dumps(data).lower()
    assert "e8" in blob
    assert "ternary" in blob
    assert ("symplectic" in blob or "scar_poles" in blob)
    assert "mos" in blob


@pytest.mark.tier1
def test_t1_f2_04_ablate_report_isolates_canonical_components_and_metrics(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    data = _load_json_report(
        ABLATION_REPORT_PATH,
        script,
        "Ablation JSON report",
        strict=strict,
        tmp_path=tmp_path,
        extra_cli_args=("--arms", "A0_full_v11_2,A1_minimal_baseline,B4_no_ternary_scars,D2_no_kalman_fast_wy", "--n-steps", "4"),
    )
    arms_raw = data.get("arms") or data.get("ablations") or data.get("results")
    assert arms_raw is not None
    arm_list = list(arms_raw.values()) if isinstance(arms_raw, dict) else list(arms_raw)
    assert len(arm_list) >= 4
    ok_arms = 0
    for arm in arm_list:
        assert isinstance(arm, dict)
        if arm.get("status", "ok") != "ok":
            continue
        ok_arms += 1
        m = _extract_ablation_arm_metrics(arm)
        assert int(m["scache_delta_bytes"]) == 0
        assert int(m["nan_inf_count"]) == 0
    assert ok_arms >= 3, f"Expected >= 3 'ok' ablation arms, got {ok_arms}"


@pytest.mark.tier1
@pytest.mark.static_ast
def test_t1_f2_05_ablate_script_ast_zero_autograd_and_zero_gaussian(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    assert scan_files_for_autograd([script]) == []
    assert scan_files_for_gaussians([script]) == []
    assert scan_files_for_legacy_facades([script]) == []
    assert _scan_device_agnostic_portability([script]) == []


# --- Feature F3: Minimal Core Synthesis (5 tests) --------------------------

@pytest.mark.tier1
def test_t1_f3_01_diagnostic_defines_minimal_indispensable_core(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    assert "scar_lean" in text
    assert ("núcleo mínimo" in low or "nucleo minimo" in low or "minimal core" in low)
    for mod in ("harmonic.py", "scache.py", "geodesic.py", "model.py", "trainer.py"):
        assert mod in text, f"Diagnostic minimal-core spec missing module mapping '{mod}'"


@pytest.mark.tier1
def test_t1_f3_02_minimal_core_reduces_stage_count_below_baseline_60(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    assert "60" in text
    if COMPARISON_REPORT_PATH.is_file() or (BENCHMARK_SCRIPT.is_file() and not strict):
        rep = _load_json_report(COMPARISON_REPORT_PATH, BENCHMARK_SCRIPT, "Comparison JSON", strict=strict, tmp_path=tmp_path)
        lean_stages = rep.get("lean_stage_count") or rep.get("scar_lean", {}).get("stage_count")
        base_stages = rep.get("baseline_stage_count") or rep.get("v11_2", {}).get("stage_count", 60)
        if lean_stages is not None:
            assert 1 <= int(lean_stages) < int(base_stages)


@pytest.mark.tier1
def test_t1_f3_03_minimal_core_retains_genuine_mos_scache_e8_cayley_tsallis(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8").lower()
    for kw in ("gosset e8", "scache", "cayley", "tsallis-1.5", "mos"):
        assert kw in text, f"Minimal core must retain genuine '{kw}'"
    if (SCAR_LEAN_DIR / "__init__.py").is_file() or strict:
        _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
        for mod_name, min_defs in (
            ("harmonic.py", 1),
            ("scache.py", 2),
            ("geodesic.py", 2),
            ("model.py", 1),
            ("trainer.py", 1),
        ):
            mod_p = SCAR_LEAN_DIR / mod_name
            assert mod_p.is_file(), f"Missing scar_lean/{mod_name}"
            n_defs = _count_nontrivial_defs(mod_p)
            assert n_defs >= min_defs, (
                f"scar_lean/{mod_name} must contain >= {min_defs} non-trivial function/class defs, found {n_defs}"
            )
        code_tokens = _collect_ast_code_identifiers([SCAR_LEAN_DIR])
        assert any("e8" in t or "ternary" in t for t in code_tokens), "scar_lean AST missing genuine E8/ternary ops"
        assert any("cayley" in t for t in code_tokens), "scar_lean AST missing genuine Cayley ops"
        assert any("tsallis" in t or "spherical_cap" in t for t in code_tokens), "scar_lean AST missing genuine Tsallis-1.5 ops"
        assert any("scache" in t or "w_fast" in t or "chunkwise" in t for t in code_tokens), "scar_lean AST missing genuine SCache ops"
        assert any("mos" in t or "expert" in t for t in code_tokens), "scar_lean AST missing genuine MoS ops"

        from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs

        eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64, num_experts=4, top_k_experts=1), device="cpu")
        bx = make_structured_utf8_batch(2, 32, device="cpu")
        with torch.no_grad():
            scores, _, aux = eng.forward_sequence(bx, state=eng.init_state(2))
        assert scores.shape == (2, 32, 256) and bool(torch.isfinite(scores).all())
        assert "max_w_cos" in aux, f"forward_sequence aux missing 'max_w_cos': {list(aux)}"
        assert aux["max_w_cos"].shape == (2, 32) and bool(torch.isfinite(aux["max_w_cos"]).all())
        is_already_probs = bool((scores.min() >= -1e-6) and ((scores.sum(dim=-1) - 1.0).abs().amax() < 1e-3))
        probs = scores if is_already_probs else tsallis15_spherical_cap_probs(scores)[0]
        assert bool(torch.isfinite(probs).all())
        assert float((probs.sum(dim=-1) - 1.0).abs().amax()) < 1e-3
        assert float((probs > 0.0).float().sum(dim=-1).mean()) < 256.0, "Expected sparse spherical-cap support, got dense uniform scores"


@pytest.mark.tier1
def test_t1_f3_04_minimal_core_eliminates_credit_bus_recomputations(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    assert "_credit_bus_joint_o1_" in text or "forward_scores" in text
    assert ("recomput" in low or "duplicad" in low or "redund" in low)


@pytest.mark.tier1
def test_t1_f3_05_minimal_core_synergy_matrix_covers_all_14_components(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    assert "4.1" in text or "sinergia" in low
    for idx in range(1, 15):
        assert re.search(rf"(?:^|\|\s*|\b#?){idx}\b", text, flags=re.MULTILINE), f"Missing component #{idx} in synergy matrix"


# --- Feature F4: Lean Parallel Prototype `scar_lean/` (8 tests) ------------

@pytest.mark.tier1
def test_t1_f4_01_scar_lean_package_layout_and_public_api(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    for rel in ("__init__.py", "config.py", "harmonic.py", "scache.py", "geodesic.py", "model.py", "trainer.py"):
        _require_or_skip((SCAR_LEAN_DIR / rel).is_file(), f"scar_lean/{rel}", strict=strict)
    mod, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    assert cfg_cls is not None and eng_cls is not None and trn_cls is not None


@pytest.mark.tier1
def test_t1_f4_02_lean_engine_zero_legacy_modules_and_requires_grad_false(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(), device="cpu")
    eng.assert_zero_legacy_modules()
    params = list(eng.parameters()) if hasattr(eng, "parameters") else []
    assert all(not p.requires_grad for p in params), "All LeanScarEngine parameters must have requires_grad == False"


@pytest.mark.tier1
def test_t1_f4_03_lean_forward_sequence_shape_contract_and_no_grad(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    st0 = eng.init_state(batch_size=2)
    bx = make_structured_utf8_batch(2, 32, device="cpu")
    with torch.no_grad():
        scores, st1, aux = eng.forward_sequence(bx, state=st0)
    assert scores.shape == (2, 32, 256)
    assert bool(torch.isfinite(scores).all())
    assert isinstance(st1.total_state_bytes, int) and st1.total_state_bytes > 0
    assert isinstance(aux, dict)


@pytest.mark.tier1
def test_t1_f4_04_lean_trainer_step_batch_reduces_loss_from_t0(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(eng)
    bx, mx = _build_sft_batch(
        [
            [("What is 2+2?", "4"), ("Capital of France?", "Paris")],
            [("Soma 3+5?", "8"), ("Cor do ceu?", "Azul")],
        ],
        seq_len=96,
        device="cpu",
    )
    snap_before = [p.detach().clone() for p in eng.parameters()] if hasattr(eng, "parameters") else []
    losses: List[float] = []
    with torch.no_grad():
        for _ in range(25):
            m = trn.step_batch_(bx, target_loss_mask=mx)
            losses.append(_extract_device_metrics_float(m, "loss_cap"))
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
    assert losses[-1] < losses[0], f"Expected active learning drop from T=0, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    if snap_before:
        snap_after = list(eng.parameters())
        max_delta = max(float((a - b).abs().amax()) for a, b in zip(snap_after, snap_before))
        assert max_delta > 0.0, "Parameters did not update during training"


@pytest.mark.tier1
@pytest.mark.static_ast
def test_t1_f4_05_lean_static_ast_zero_sync_zero_autograd_zero_gaussian(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _require_or_skip(SCAR_LEAN_DIR.is_dir(), "scar_lean directory", strict=strict)
    assert scan_all_active_paths_for_syncs([SCAR_LEAN_DIR]) == []
    assert scan_files_for_autograd([SCAR_LEAN_DIR]) == []
    assert scan_files_for_gaussians([SCAR_LEAN_DIR]) == []
    assert scan_files_for_legacy_facades([SCAR_LEAN_DIR]) == []


@pytest.mark.tier1
@pytest.mark.mps
def test_t1_f4_06_lean_mps_step_batch_and_forward_watch_ops_empty(
    request: pytest.FixtureRequest, mps_device: torch.device, enforce_no_mps_fallback
) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=mps_device)
    trn = trn_cls(eng)
    st = eng.init_state(2)
    bx = make_structured_utf8_batch(2, 32, device=mps_device)
    with torch.no_grad():
        _, hits_fwd = profile_watch_ops_dispatch(lambda: eng.forward_sequence(bx, state=st), dev=mps_device)
        assert hits_fwd == [], f"MPS forward WATCH_OPS non-empty: {hits_fwd}"
        _, hits_trn = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx), dev=mps_device)
        assert hits_trn == [], f"MPS step_batch_ WATCH_OPS non-empty: {hits_trn}"
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


@pytest.mark.tier1
def test_t1_f4_07_lean_cuda_step_batch_and_forward_watch_ops_empty(
    request: pytest.FixtureRequest, cuda_device: torch.device
) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=cuda_device)
    trn = trn_cls(eng)
    st = eng.init_state(2)
    bx, mx = _build_sft_batch([[("2+2?", "4")], [("3+3?", "6")]], seq_len=64, device=cuda_device)
    with torch.no_grad():
        _, hits_fwd = profile_watch_ops_dispatch(lambda: eng.forward_sequence(bx, state=st), dev=cuda_device)
        assert hits_fwd == [], f"CUDA forward WATCH_OPS non-empty: {hits_fwd}"
        _, hits_trn = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx, target_loss_mask=mx), dev=cuda_device)
        assert hits_trn == [], f"CUDA step_batch_ WATCH_OPS non-empty: {hits_trn}"
        m0 = trn.step_batch_(bx, target_loss_mask=mx)
        l0 = _extract_device_metrics_float(m0, "loss_cap")
        l1 = l0
        for _ in range(20):
            m1 = trn.step_batch_(bx, target_loss_mask=mx)
            l1 = _extract_device_metrics_float(m1, "loss_cap")
        assert l1 < l0, f"Expected CUDA learning drop, got {l0:.4f} -> {l1:.4f}"


@pytest.mark.tier1
@pytest.mark.static_ast
def test_t1_f4_08_lean_device_agnostic_dispatch_no_mps_or_cpu_only_hardcoding(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _require_or_skip(SCAR_LEAN_DIR.is_dir(), "scar_lean directory", strict=strict)
    violations = _scan_device_agnostic_portability([SCAR_LEAN_DIR])
    assert violations == [], f"Device-agnostic portability violations in scar_lean: {violations}"


# --- Feature F5: `SCache O(1)` Invariance & IEEE-754 Normality (6 tests) ---

@pytest.mark.tier1
def test_t1_f5_01_baseline_v11_2_scache_o1_delta_bytes_zero() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16)
    eng = ScarFieldEngine(cfg)

    def _measure(seq_t: int) -> int:
        bx = make_structured_utf8_batch(2, seq_t, device="cpu")
        st0 = eng.init_state(2, "cpu")
        out = eng.forward_sequence(bx, state=st0)
        return int(out["state"].total_state_bytes)

    counts = assert_scache_o1_bytes(_measure, lengths=(32, 128, 512), min_bytes=1024)
    assert len(set(counts.values())) == 1


@pytest.mark.tier1
def test_t1_f5_02_lean_scache_o1_delta_bytes_zero(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")

    def _measure(seq_t: int) -> int:
        bx = make_structured_utf8_batch(2, seq_t, device="cpu")
        st0 = eng.init_state(2)
        with torch.no_grad():
            _, st1, _ = eng.forward_sequence(bx, state=st0)
        return int(st1.total_state_bytes)

    counts = assert_scache_o1_bytes(_measure, lengths=(32, 64, 128), min_bytes=64)
    assert len(set(counts.values())) == 1


@pytest.mark.tier1
def test_t1_f5_03_baseline_v11_2_unit_norm_and_harmonic_t0_invariance() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16)
    eng = ScarFieldEngine(cfg)
    bx = make_structured_utf8_batch(2, 32, device="cpu")
    out = eng.forward_sequence(bx, state=eng.init_state(2, "cpu"))
    for key in ("h_form", "h_world"):
        t = out[key]
        assert bool(torch.isfinite(t).all())
        norms = t.norm(dim=-1)
        assert float((norms - 1.0).abs().amax()) < 1e-4
    f_norms = eng.frontend.byte_form_poles.norm(dim=-1)
    w_norms = eng.frontend.byte_world_poles.norm(dim=-1)
    assert float((f_norms - 1.0).abs().amax()) < 1e-4
    assert float((w_norms - 1.0).abs().amax()) < 1e-4


@pytest.mark.tier1
def test_t1_f5_04_lean_unit_norm_and_numerical_health_check_t0(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(eng)
    bx = make_structured_utf8_batch(2, 32, device="cpu")
    with torch.no_grad():
        scores, st, aux = eng.forward_sequence(bx, state=eng.init_state(2))
        health0 = eng.numerical_health_check({"scores": scores, **{k: v for k, v in aux.items() if isinstance(v, torch.Tensor)}})
        assert isinstance(health0, dict)
        assert "nan_inf_count" in health0, f"numerical_health_check missing 'nan_inf_count': {list(health0)}"
        assert _extract_device_metrics_float(health0, "nan_inf_count") == 0.0
        for _ in range(5):
            m = trn.step_batch_(bx)
            assert "nan_inf_count" in m, f"step_batch_ missing 'nan_inf_count': {list(m)}"
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
            assert "max_norm_err" in m, f"step_batch_ missing 'max_norm_err': {list(m)}"
            assert _extract_device_metrics_float(m, "max_norm_err") < 1e-3


@pytest.mark.tier1
@pytest.mark.mps
def test_t1_f5_05_baseline_v11_2_zero_sync_step_batch_and_forward_mps(
    mps_device: torch.device, enforce_no_mps_fallback
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16)
    eng = ScarFieldEngine(cfg).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)
    tr = eng.create_harmonic_native_trainer()
    bx = make_structured_utf8_batch(2, 32, device=mps_device)
    st = eng.init_state(2, mps_device)
    with torch.no_grad():
        _, hits_fwd = profile_watch_ops_dispatch(lambda: eng.forward_sequence(bx, state=st), dev=mps_device)
        assert hits_fwd == [], f"Baseline MPS forward WATCH_OPS: {hits_fwd}"
        _, hits_trn = profile_watch_ops_dispatch(lambda: tr.step_batch_(bx, async_mode=True), dev=mps_device)
        assert hits_trn == [], f"Baseline MPS step_batch_ WATCH_OPS: {hits_trn}"
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


@pytest.mark.tier1
def test_t1_f5_06_lean_bfloat16_and_float32_cpu_mps_cuda_parity(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    devices = _available_devices_for_test(request.config)
    bx_cpu = make_structured_utf8_batch(2, 32, device="cpu")
    ref_eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    with torch.no_grad():
        ref_scores, _, _ = ref_eng.forward_sequence(bx_cpu, state=ref_eng.init_state(2))
    for dev in devices:
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=dev)
            if hasattr(eng, "to"):
                eng = eng.to(device=dev, dtype=dt)
            with torch.no_grad():
                scores, st, _ = eng.forward_sequence(bx_cpu.to(dev), state=eng.init_state(2))
            assert bool(torch.isfinite(scores).all()), f"Non-finite on {dev} {dt}"
            assert isinstance(st.total_state_bytes, int)
            cos = cosine_similarity_flat(scores, ref_scores)
            min_cos = 0.99 if dt in (torch.bfloat16, torch.float16) else 0.999
            assert cos >= min_cos, f"Cross-device parity {dev} {dt} cos={cos:.5f} < {min_cos}"


# --- Feature F6: Pre-Existing Codebase Preservation (5 tests) ---------------

def _assert_authorized_external_sync_clean(path: Path) -> None:
    assert path.is_file(), f"Missing authorized external-sync baseline file: {path}"
    ast.parse(path.read_text(encoding="utf-8"))
    assert scan_files_for_autograd([path]) == [], f"Autograd violation in external sync file {path}"
    assert scan_files_for_gaussians([path]) == [], f"Gaussian violation in external sync file {path}"


@pytest.mark.tier1
def test_t1_f6_01_core_packages_have_no_untracked_or_unauthorized_edits() -> None:
    core_pkgs = ("scar_field", "scar_cache", "scar_codec", "scar_native", "mixture_of_scars")
    for rel, expected_sha in BASELINE_MODIFIED_64_SHA256.items():
        if rel.startswith(tuple(p + "/" for p in core_pkgs)):
            p = REPO_ROOT / rel
            assert p.is_file(), f"Missing baseline modified core file: {rel}"
            if rel in AUTHORIZED_EXTERNAL_SYNC_FILES:
                _assert_authorized_external_sync_clean(p)
            else:
                assert sha256_file(p) == expected_sha, f"Core file modified beyond baseline: {rel}"
    for rel, expected_sha in BASELINE_UNTRACKED_59_PROD_SHA256.items():
        if rel.startswith(tuple(p + "/" for p in core_pkgs)):
            p = REPO_ROOT / rel
            assert p.is_file(), f"Missing baseline untracked core file: {rel}"
            if rel in AUTHORIZED_EXTERNAL_SYNC_FILES:
                _assert_authorized_external_sync_clean(p)
            else:
                assert sha256_file(p) == expected_sha, f"Untracked core file modified beyond baseline: {rel}"
    for code, rel in _git_porcelain_entries():
        if rel.startswith(tuple(p + "/" for p in core_pkgs)) and code.strip() != "D":
            assert (rel in BASELINE_MODIFIED_64_SHA256) or (rel in BASELINE_UNTRACKED_59_PROD_SHA256), (
                f"Unauthorized new/modified file in core package: {code} {rel}"
            )


@pytest.mark.tier1
def test_t1_f6_02_preexisting_scripts_and_docs_untouched() -> None:
    for rel, expected_sha in {**BASELINE_MODIFIED_64_SHA256, **BASELINE_UNTRACKED_59_PROD_SHA256}.items():
        if rel.startswith(("scripts/", "docs/")):
            p = REPO_ROOT / rel
            assert p.is_file(), f"Missing pre-existing file: {rel}"
            if rel in AUTHORIZED_EXTERNAL_SYNC_FILES:
                _assert_authorized_external_sync_clean(p)
            else:
                assert sha256_file(p) == expected_sha, f"Pre-existing script/doc modified: {rel}"


@pytest.mark.tier1
def test_t1_f6_03_preexisting_tests_and_pyproject_untouched() -> None:
    for rel, expected_sha in {**BASELINE_MODIFIED_64_SHA256, **BASELINE_UNTRACKED_59_PROD_SHA256}.items():
        if rel == "pyproject.toml" or rel.startswith("tests/"):
            p = REPO_ROOT / rel
            assert p.is_file(), f"Missing pre-existing file: {rel}"
            if rel in AUTHORIZED_EXTERNAL_SYNC_FILES:
                _assert_authorized_external_sync_clean(p)
            else:
                assert sha256_file(p) == expected_sha, f"Pre-existing test/pyproject modified: {rel}"
    entries = _git_porcelain_entries()
    if (REPO_ROOT / ".git").exists():
        del_files = sorted(rel for code, rel in entries if code.strip() == "D")
        assert len(del_files) == BASELINE_DELETED_558_COUNT
        assert hashlib.sha256("\n".join(del_files).encode()).hexdigest() == BASELINE_DELETED_558_LIST_SHA256


@pytest.mark.tier1
def test_t1_f6_04_parallel_artifacts_strictly_inside_allowed_layout() -> None:
    for code, rel in _git_porcelain_entries():
        if code.strip() == "D":
            continue
        if rel in BASELINE_MODIFIED_64_SHA256 or rel in BASELINE_UNTRACKED_59_PROD_SHA256:
            continue
        if rel in AUTHORIZED_EXTERNAL_UNTRACKED_FILES:
            p = REPO_ROOT / rel
            assert p.is_file() and sha256_file(p) == AUTHORIZED_EXTERNAL_UNTRACKED_FILES[rel], (
                f"External untracked file missing or altered beyond read-only provenance: {rel}"
            )
            continue
        if rel in ALLOWED_PARALLEL_FILES or rel.startswith(ALLOWED_PARALLEL_PREFIXES) or rel.startswith(PREEXISTING_UNTRACKED_PREFIXES) or rel.startswith(AUTHORIZED_EXTERNAL_UNTRACKED_PREFIXES):
            continue
        raise AssertionError(f"Unexpected file outside allowed parallel layout: {code} {rel}")


@pytest.mark.tier1
def test_t1_f6_05_preexisting_v11_2_imports_and_smoke_unaffected() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.harmonic_native_learning import ScarFieldHarmonicNativeTrainer

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))
    eng.assert_zero_legacy_modules()
    tr = eng.create_harmonic_native_trainer()
    assert isinstance(tr, ScarFieldHarmonicNativeTrainer)
    bx = make_structured_utf8_batch(1, 32, device="cpu")
    res = tr.step_batch_(bx)
    assert math.isfinite(float(res["loss_cap"]))


# --- Feature F7: Opaque-Box E2E Suite & Dual-Mode Infrastructure (5 tests) --

@pytest.mark.tier1
def test_t1_f7_01_test_infra_and_markers_registered_in_pyproject() -> None:
    txt = PYPROJECT_PATH.read_text(encoding="utf-8")
    for m in ("tier1:", "tier2:", "tier3:", "tier4:", "mps:", "static_ast:"):
        assert m in txt, f"Marker {m} missing in pyproject.toml"
    assert not (REPO_ROOT / "tests" / "conftest.py").exists(), "Root tests/conftest.py must NOT exist"


@pytest.mark.tier1
def test_t1_f7_02_dual_mode_helper_detects_strict_and_contract_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCAR_E2E_STRICT", "0")
    assert not is_strict_e2e(None)
    monkeypatch.setenv("SCAR_E2E_STRICT", "1")
    assert is_strict_e2e(None)


@pytest.mark.tier1
@pytest.mark.static_ast
def test_t1_f7_03_e2e_suite_self_ast_zero_gaussians() -> None:
    assert scan_files_for_gaussians([SELF_PATH]) == []


@pytest.mark.tier1
def test_t1_f7_04_test_infra_doc_exists_when_e2e_ready() -> None:
    tree = ast.parse(SELF_PATH.read_text(encoding="utf-8"))
    tier_counts = {"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            decs = [ast.unparse(d) for d in node.decorator_list]
            for t in tier_counts:
                if any(f"mark.{t}" in d for d in decs):
                    tier_counts[t] += 1
    assert tier_counts["tier1"] == 50
    assert tier_counts["tier2"] == 48
    assert tier_counts["tier3"] == 9
    assert tier_counts["tier4"] == 8


@pytest.mark.tier1
def test_t1_f7_05_scar_lean_unit_suite_exists_and_passes(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    unit_test = _require_file(SCAR_LEAN_TEST_FILE, "scar_lean unit test suite", strict=strict)
    env = mps_subprocess_env()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [PYTHON_EXE, "-m", "pytest", str(unit_test), "-q"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, f"Unit suite failed:\n{proc.stdout}\n{proc.stderr}"


# --- Feature F8: Comparative MPS/CUDA/CPU Validation (6 tests) -------------

@pytest.mark.tier1
def test_t1_f8_01_benchmark_cli_exists_and_help_contract(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    proc = _run_cli(script, ["--help"])
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    help_txt = proc.stdout + proc.stderr
    for flag in ("--device", "--mode", "--out-json"):
        assert flag in help_txt
    for dev_opt in ("cpu", "mps", "cuda", "auto"):
        assert dev_opt in help_txt


@pytest.mark.tier1
def test_t1_f8_02_benchmark_quick_cpu_runs_and_emits_schema(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    out_json = tmp_path / "bench_cpu_quick.json"
    proc = _run_cli(script, ["--device", "cpu", "--mode", "quick", "--out-json", str(out_json)])
    assert proc.returncode == 0, f"Benchmark CPU quick failed: {proc.stderr}\n{proc.stdout}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "scar_lean" in data and ("v11_2" in data or "baseline" in data)


@pytest.mark.tier1
def test_t1_f8_03_benchmark_reports_learning_bpb_ooc_o1_stages_throughput(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    data = _load_json_report(COMPARISON_REPORT_PATH, script, "Comparison JSON report", strict=strict, tmp_path=tmp_path)
    lean = data.get("scar_lean")
    base = data.get("v11_2") or data.get("baseline")
    assert isinstance(lean, dict) and isinstance(base, dict)
    for arm in (lean, base):
        for k in ("loss_start", "loss_end", "scache_delta_bytes", "stage_count", "throughput_tok_s"):
            assert k in arm, f"Comparison report missing key '{k}': {arm}"
        assert int(arm["scache_delta_bytes"]) == 0
        assert float(arm["loss_end"]) < float(arm["loss_start"])
    assert any(k in json.dumps(data).lower() for k in ("bpb", "ooc", "max_w_cos"))


@pytest.mark.tier1
@pytest.mark.mps
def test_t1_f8_04_benchmark_mps_execution_zero_watch_ops(
    request: pytest.FixtureRequest, mps_device: torch.device, tmp_path: Path, enforce_no_mps_fallback
) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    out_json = tmp_path / "bench_mps_quick.json"
    proc = _run_cli(script, ["--device", "mps", "--mode", "quick", "--out-json", str(out_json)])
    assert proc.returncode == 0, f"Benchmark MPS quick failed: {proc.stderr}\n{proc.stdout}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    lean = data["scar_lean"]
    assert lean.get("watch_ops", []) == []
    assert int(lean["scache_delta_bytes"]) == 0


@pytest.mark.tier1
def test_t1_f8_05_benchmark_cuda_execution_zero_watch_ops(
    request: pytest.FixtureRequest, cuda_device: torch.device, tmp_path: Path
) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    out_json = tmp_path / "bench_cuda_quick.json"
    proc = _run_cli(script, ["--device", "cuda", "--mode", "quick", "--out-json", str(out_json)])
    assert proc.returncode == 0, f"Benchmark CUDA quick failed: {proc.stderr}\n{proc.stdout}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    lean = data["scar_lean"]
    assert lean.get("watch_ops", []) == []
    assert float(lean["loss_end"]) < float(lean["loss_start"])
    assert int(lean["scache_delta_bytes"]) == 0


@pytest.mark.tier1
@pytest.mark.static_ast
def test_t1_f8_06_benchmark_script_ast_zero_autograd_and_zero_gaussian(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    assert scan_files_for_autograd([script]) == []
    assert scan_files_for_gaussians([script]) == []
    assert scan_files_for_legacy_facades([script]) == []
    assert _scan_device_agnostic_portability([script]) == []


# --- Feature F9: Integrated Diagnostic Report & Peer Review Gate (5 tests) --

@pytest.mark.tier1
def test_t1_f9_01_diagnostic_report_present_and_substantive(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    assert len(text.splitlines()) >= 120
    assert len(text) >= 5000


@pytest.mark.tier1
def test_t1_f9_02_diagnostic_reports_empirical_ablation_and_comparison_numbers(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    nums = re.findall(r"\b\d+\.\d{2,}\b", text)
    assert len(nums) >= 10, "Diagnostic report must contain empirical decimal measurements"
    assert ("ablation" in text.lower() or "ablação" in text.lower())


@pytest.mark.tier1
def test_t1_f9_03_agents_sec6_a_f_checklist_all_verified(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    low = diag.read_text(encoding="utf-8").lower()
    for gate in ("ieee-754", "crc32", "mmap", "delta_bytes", "zero-sync", "no_grad", "mps", "cuda"):
        assert gate in low, f"AGENTS.md §6 peer-review gate topic '{gate}' missing in diagnostic report"


@pytest.mark.tier1
def test_t1_f9_04_no_mandatory_34_8kb_cap_and_no_webgpu_regression() -> None:
    agents_txt = AGENTS_PATH.read_text(encoding="utf-8")
    assert "sem teto obrigatório de `34.8 KB`" in agents_txt or "preset opcional" in agents_txt
    assert "nem alvos `WebGPU/WGSL`" in agents_txt
    if SCAR_LEAN_DIR.is_dir():
        for p in SCAR_LEAN_DIR.rglob("*.py"):
            src = p.read_text(encoding="utf-8").lower()
            assert "wgsl" not in src and "webgpu" not in src, f"WebGPU/WGSL regression in {p}"
            assert "34.8" not in src and "35635" not in src, f"Hardcoded 34.8 KB cap in {p}"


@pytest.mark.tier1
@pytest.mark.static_ast
def test_t1_f9_05_no_legacy_nn_or_bpe_imports_in_lean_and_scripts(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    roots: List[Path] = []
    for p in (SCAR_LEAN_DIR, ABLATE_SCRIPT, BENCHMARK_SCRIPT):
        _require_or_skip(p.exists(), _safe_relpath(p), strict=strict)
        roots.append(p)
    assert scan_files_for_legacy_facades(roots) == []


# ===========================================================================
# TIER 2 — Boundary Value Analysis, Extremes & Invalid Inputs (48 tests)
# ===========================================================================

# --- Feature F1 Boundaries (5 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f1_01_phase_stage_numbering_contiguous_and_unique() -> None:
    text = ESTUDO_PATH.read_text(encoding="utf-8")
    stages = re.findall(r"^#### Etapa (\d+)\.(\d+)\b", text, flags=re.MULTILINE)
    seen: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in stages]
    assert len(seen) == len(set(seen)) == 60
    expected = [(ph, st) for ph, cnt in EXPECTED_STAGE_COUNTS_BY_PHASE.items() for st in range(1, cnt + 1)]
    assert seen == expected


@pytest.mark.tier2
def test_t2_f1_02_repeat_phase_rep3_boundary_exact_code_vs_spec() -> None:
    from scar_field.byte_shock_simplex import ByteShockFrontEnd

    fe = ByteShockFrontEnd(vocab_size=256, d_form=64, d_world=64, enable_repeat_phase=True)
    for p in fe.parameters():
        p.requires_grad_(False)
    b_run3 = torch.tensor([[ord("a"), ord("a"), ord("a"), ord("!")]], dtype=torch.long)
    b_run2 = torch.tensor([[ord("a"), ord("a"), ord("b"), ord("!")]], dtype=torch.long)
    b_run4 = torch.tensor([[ord("a"), ord("a"), ord("a"), ord("a")]], dtype=torch.long)
    with torch.no_grad():
        _, hw3, _ = fe(b_run3)
        _, hw2, _ = fe(b_run2)
        _, hw4, _ = fe(b_run4)
    assert bool(torch.isfinite(hw3).all()) and bool(torch.isfinite(hw4).all())
    cos_3_vs_4 = float(_cosine_rows(hw3[:, 3:4], hw4[:, 3:4]).squeeze())
    cos_2_vs_3 = float(_cosine_rows(hw2[:, 2:3], hw3[:, 2:3]).squeeze())
    assert cos_3_vs_4 < 0.999 and cos_2_vs_3 < 0.999


@pytest.mark.tier2
def test_t2_f1_03_diagnostic_handles_zero_scale_saddle_boundary(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    low = diag.read_text(encoding="utf-8").lower()
    assert ("sela" in low or "saddle" in low or "tau_base" in low)


@pytest.mark.tier2
def test_t2_f1_04_diagnostic_covers_fallback_branches_boundary(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    assert ("fallback" in low or "block64kalman" in low or "bipartitesphericalcapmixer" in low or "legacy_max" in low)


@pytest.mark.tier2
def test_t2_f1_05_diagnostic_zero_34_8kb_mandatory_cap_violation(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    if "34.8" in text:
        assert ("opcional" in low or "optional" in low or "preset" in low or "sem teto" in low)


# --- Feature F2 Boundaries (5 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f2_01_ablate_invalid_device_flag_fails_cleanly(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    proc = _run_cli(script, ["--device", "tpu_invalid", "--mode", "quick"])
    assert proc.returncode != 0


@pytest.mark.tier2
def test_t2_f2_02_ablate_invalid_mode_flag_fails_cleanly(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    proc = _run_cli(script, ["--device", "cpu", "--mode", "ultra_invalid"])
    assert proc.returncode != 0


@pytest.mark.tier2
def test_t2_f2_03_ablate_cuda_unavailable_error_or_fallback_contract(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    out_auto = tmp_path / "ablate_auto.json"
    proc_auto = _run_cli(
        script,
        ["--device", "auto", "--mode", "quick", "--arms", "A0_full_v11_2", "--n-steps", "3", "--out-json", str(out_auto)],
    )
    assert proc_auto.returncode == 0, f"--device auto failed: {proc_auto.stderr}"
    if not torch.cuda.is_available():
        proc_cuda = _run_cli(
            script,
            ["--device", "cuda", "--mode", "quick", "--arms", "A0_full_v11_2", "--n-steps", "3", "--out-json", str(tmp_path / "bad_cuda.json")],
        )
        assert proc_cuda.returncode != 0, "Passing --device cuda when CUDA is unavailable must fail cleanly"
    else:
        proc_cuda = _run_cli(
            script,
            ["--device", "cuda", "--mode", "quick", "--arms", "A0_full_v11_2", "--n-steps", "3", "--out-json", str(tmp_path / "ok_cuda.json")],
        )
        assert proc_cuda.returncode == 0, f"--device cuda failed on CUDA host: {proc_cuda.stderr}"


@pytest.mark.tier2
def test_t2_f2_04_ablate_deterministic_seed_reproducibility(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    p1 = tmp_path / "r1.json"
    p2 = tmp_path / "r2.json"
    args_base = ["--device", "cpu", "--mode", "quick", "--arms", "A0_full_v11_2,A1_minimal_baseline", "--n-steps", "4"]
    assert _run_cli(script, [*args_base, "--out-json", str(p1)]).returncode == 0
    assert _run_cli(script, [*args_base, "--out-json", str(p2)]).returncode == 0
    j1 = json.loads(p1.read_text(encoding="utf-8"))
    j2 = json.loads(p2.read_text(encoding="utf-8"))
    a1 = j1.get("arms") or j1.get("ablations") or j1.get("results")
    a2 = j2.get("arms") or j2.get("ablations") or j2.get("results")
    if isinstance(a1, dict):
        for k in a1:
            m1 = _extract_ablation_arm_metrics(a1[k])
            m2 = _extract_ablation_arm_metrics(a2[k])
            assert math.isclose(m1["loss_cap_end"], m2["loss_cap_end"], rel_tol=1e-5, abs_tol=1e-5)
    else:
        for x, y in zip(a1, a2):
            m1 = _extract_ablation_arm_metrics(x)
            m2 = _extract_ablation_arm_metrics(y)
            assert math.isclose(m1["loss_cap_end"], m2["loss_cap_end"], rel_tol=1e-5, abs_tol=1e-5)


@pytest.mark.tier2
def test_t2_f2_05_ablate_degenerate_all_pad_or_single_byte_input_edge(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(eng)
    bx_pad = torch.full((2, 16), 32, dtype=torch.long)
    bx_one = torch.full((2, 1), 65, dtype=torch.long)
    with torch.no_grad():
        m_pad = trn.step_batch_(bx_pad)
        m_one = trn.step_batch_(bx_one)
    assert math.isfinite(_extract_device_metrics_float(m_pad, "loss_cap"))
    assert math.isfinite(_extract_device_metrics_float(m_one, "loss_cap"))


# --- Feature F3 Boundaries (5 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f3_01_minimal_core_non_multiple_64_dim_rejected_cleanly(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    with pytest.raises((ValueError, AssertionError)):
        cfg = cfg_cls(d_model=65, d_bus=65, d_key=65)
        eng_cls(cfg, device="cpu")


@pytest.mark.tier2
def test_t2_f3_02_minimal_core_d_bus_not_divisible_by_num_heads_rejected(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    with pytest.raises((ValueError, AssertionError)):
        cfg = cfg_cls(d_model=64, d_bus=64, d_key=64, num_heads=3)
        eng_cls(cfg, device="cpu")


@pytest.mark.tier2
def test_t2_f3_03_minimal_core_zero_or_negative_cycles_rejected(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    for bad_cyc in (0, -1):
        with pytest.raises((ValueError, AssertionError)):
            cfg = cfg_cls(d_model=64, d_bus=64, d_key=64, num_cycles=bad_cyc)
            eng_cls(cfg, device="cpu")


@pytest.mark.tier2
def test_t2_f3_04_minimal_core_e8_lut_exact_256_entries_and_vacuum_0x00(request: pytest.FixtureRequest) -> None:
    from scar_codec.nd_e8 import build_canonical_e8_lut256_np
    from scar_field.e8_lattice import build_canonical_e8_lut256

    lut_t = build_canonical_e8_lut256("cpu")
    lut_np = build_canonical_e8_lut256_np()
    assert lut_t.shape == (256, 8) and lut_np.shape == (256, 8)
    assert float(lut_t[0].abs().amax()) == 0.0
    assert float(np.max(np.abs(lut_t.numpy() - lut_np))) < 1e-5


@pytest.mark.tier2
def test_t2_f3_05_minimal_core_no_dead_or_frozen_parameters_after_step(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(eng)
    named_before = {n: p.detach().clone() for n, p in eng.named_parameters()}
    assert len(named_before) > 0
    bx, mx = _build_sft_batch([[("Compute 7*9", "63")], [("Capital of Brazil", "Brasilia")]], seq_len=64, device="cpu")
    with torch.no_grad():
        for _ in range(3):
            trn.step_batch_(bx, target_loss_mask=mx)
    changed = [n for n, p in eng.named_parameters() if float((p.detach() - named_before[n]).abs().amax()) > 0.0]
    assert len(changed) >= max(1, len(named_before) // 2), f"Too few parameters updated: {changed} vs {list(named_before)}"


# --- Feature F4 Boundaries (5 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f4_01_lean_empty_and_single_byte_sequence_t0_t1(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(eng)
    bx0 = torch.zeros((2, 0), dtype=torch.long)
    with torch.no_grad():
        try:
            s0, st0, _ = eng.forward_sequence(bx0, state=eng.init_state(2))
            assert s0.shape == (2, 0, 256)
            assert isinstance(st0.total_state_bytes, int)
        except ValueError:
            pass
        bx1 = torch.full((2, 1), 65, dtype=torch.long)
        s1, st1, _ = eng.forward_sequence(bx1, state=eng.init_state(2))
        assert s1.shape == (2, 1, 256) and bool(torch.isfinite(s1).all())
        m1 = trn.step_batch_(bx1)
        assert math.isfinite(_extract_device_metrics_float(m1, "loss_cap"))


@pytest.mark.tier2
def test_t2_f4_02_lean_out_of_range_byte_ids_clamped_or_rejected(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    bx_bad = torch.tensor([[-5, 0, 255, 300] * 4], dtype=torch.long)
    with torch.no_grad():
        try:
            scores, _, _ = eng.forward_sequence(bx_bad, state=eng.init_state(1))
            assert scores.shape == (1, 16, 256) and bool(torch.isfinite(scores).all())
        except ValueError:
            pass


@pytest.mark.tier2
def test_t2_f4_03_lean_control_bytes_0x00_0x02_0x03_0x04_isolation(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    bx = torch.tensor([[0x02, 85, 115, 101, 114, 0x03, 65, 0x04, 0x00, 32, 32, 32, 32, 32, 32, 32]], dtype=torch.long)
    with torch.no_grad():
        scores, st, aux = eng.forward_sequence(bx, state=eng.init_state(1))
    assert bool(torch.isfinite(scores).all())
    assert isinstance(st.total_state_bytes, int)
    assert isinstance(aux, dict)


@pytest.mark.tier2
def test_t2_f4_04_lean_repeated_bytes_and_all_zero_batch(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(eng)
    bx_zero = torch.zeros((2, 32), dtype=torch.long)
    bx_rep = torch.full((2, 32), ord("7"), dtype=torch.long)
    with torch.no_grad():
        s_z, _, _ = eng.forward_sequence(bx_zero, state=eng.init_state(2))
        s_r, _, _ = eng.forward_sequence(bx_rep, state=eng.init_state(2))
        assert bool(torch.isfinite(s_z).all()) and bool(torch.isfinite(s_r).all())
        m_z = trn.step_batch_(bx_zero)
        assert _extract_device_metrics_float(m_z, "nan_inf_count") == 0.0


@pytest.mark.tier2
def test_t2_f4_05_lean_all_pad_mask_zero_target_loss_mask(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(eng)
    bx = make_structured_utf8_batch(2, 32, device="cpu")
    mx_zero = torch.zeros((2, 31), dtype=torch.float32)
    with torch.no_grad():
        m = trn.step_batch_(bx, target_loss_mask=mx_zero)
    loss_val = _extract_device_metrics_float(m, "loss_cap")
    assert math.isfinite(loss_val) and loss_val == 0.0
    assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0


# --- Feature F5 Boundaries (7 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f5_01_scache_o1_across_t_32_64_128_512_2048(request: pytest.FixtureRequest) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))

    def _measure_base(seq_t: int) -> int:
        bx = make_structured_utf8_batch(1, seq_t, device="cpu")
        return int(eng.forward_sequence(bx, state=eng.init_state(1, "cpu"))["state"].total_state_bytes)

    assert_scache_o1_bytes(_measure_base, lengths=(32, 64, 128, 512, 2048), min_bytes=1024)

    if (SCAR_LEAN_DIR / "__init__.py").is_file() or is_strict_e2e(request.config):
        _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=is_strict_e2e(request.config))
        lean = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")

        def _measure_lean(seq_t: int) -> int:
            bx = make_structured_utf8_batch(1, seq_t, device="cpu")
            with torch.no_grad():
                _, st1, _ = lean.forward_sequence(bx, state=lean.init_state(1))
            return int(st1.total_state_bytes)

        assert_scache_o1_bytes(_measure_lean, lengths=(32, 64, 128, 512, 2048), min_bytes=64)


@pytest.mark.tier2
def test_t2_f5_02_ieee754_extremes_1e_20_1e20_subnormal_1e_40_zero_nan(request: pytest.FixtureRequest) -> None:
    from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs
    from scar_field.e8_lattice import project_rows_to_unit_sphere

    for dev in _available_devices_for_test(request.config):
        r_small = make_harmonic_tensor((2, 64), seed_phase=0.11, device=dev) * 1e-20
        r_large = make_harmonic_tensor((2, 64), seed_phase=0.23, device=dev) * 1e20
        r_sub = torch.full((1, 64), 1e-40, dtype=torch.float32, device=dev)
        r_zero = torch.zeros((1, 64), dtype=torch.float32, device=dev)
        r_nzero = -torch.zeros((1, 64), dtype=torch.float32, device=dev)
        for lbl, t in (("1e-20", r_small), ("1e20", r_large), ("1e-40", r_sub)):
            y = project_rows_to_unit_sphere(t)
            assert bool(torch.isfinite(y).all()), f"Non-finite {lbl} on {dev}"
            assert float((y.norm(dim=-1) - 1.0).abs().amax()) < 1e-4
        for z in (r_zero, r_nzero):
            yz = project_rows_to_unit_sphere(z)
            assert float(yz.abs().amax()) == 0.0
        for nf in (float("inf"), float("-inf"), float("nan")):
            r_nf = torch.tensor([[nf] + [1.0] * 63], dtype=torch.float32, device=dev)
            ynf = project_rows_to_unit_sphere(r_nf)
            assert ynf.shape == (1, 64)
            assert ynf.dtype == torch.float32 and ynf.device.type == dev.type
            if not math.isnan(nf):
                # Non-NaN inf input may propagate NaN on norm division in raw projection without crashing,
                # whereas zero/finite tail entries must not emit unexpected shape/device mismatches.
                assert ynf.ndim == 2
        sc = torch.tensor([[1e4, -1e4] + [0.0] * 254, [0.0] * 256], dtype=torch.float32, device=dev)
        probs, _ = tsallis15_spherical_cap_probs(sc)
        assert bool(torch.isfinite(probs).all())
        assert float((probs.sum(dim=-1) - 1.0).abs().amax()) < 1e-4
        sc_nf = torch.tensor(
            [
                [float("inf"), 1.0] + [0.0] * 254,
                [float("-inf")] * 256,
                [float("nan"), 1.0] + [0.0] * 254,
            ],
            dtype=torch.float32,
            device=dev,
        )
        probs_nf, _ = tsallis15_spherical_cap_probs(sc_nf)
        assert probs_nf.shape == (3, 256) and probs_nf.device.type == dev.type
        assert bool(torch.isfinite(probs_nf[:2]).all())
        assert float((probs_nf[:2].sum(dim=-1) - 1.0).abs().amax()) < 1e-4
        assert float(probs_nf[0, 0]) == 1.0
        assert bool(torch.isnan(probs_nf[2]).all())


@pytest.mark.tier2
def test_t2_f5_03_control_bytes_0x00_0x02_0x03_0x04_baseline_bus_invariants() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))
    bx = torch.tensor([[0x02, ord("H"), ord("i"), 0x03, ord("O"), ord("k"), 0x04, 0x00]], dtype=torch.long)
    out = eng.forward_sequence(bx, state=eng.init_state(1, "cpu"))
    st = out["state"]
    assert bool(st.has_origin[0])
    assert bool(st.origin_frozen[0])
    assert bool(torch.isfinite(out["bus_ctx"]).all())


@pytest.mark.tier2
def test_t2_f5_04_repeated_bytes_run_length_vs_distinct_bytes_separation(request: pytest.FixtureRequest) -> None:
    from scar_field.byte_shock_simplex import ByteShockFrontEnd

    fe = ByteShockFrontEnd(vocab_size=256, d_form=64, d_world=64, enable_repeat_phase=True)
    for p in fe.parameters():
        p.requires_grad_(False)
    b_pair = torch.tensor(
        [[ord("="), ord("8"), ord("0"), ord("!")], [ord("="), ord("8"), ord("0"), ord("0")]],
        dtype=torch.long,
    )
    with torch.no_grad():
        _, hw, _ = fe(b_pair)
    cos = float(_cosine_rows(hw[0, -1:], hw[1, -1:]).squeeze())
    assert cos < 0.98, f"Expected repeat-phase separation between '80' and '800', got cos={cos}"
    if (SCAR_LEAN_DIR / "__init__.py").is_file() or is_strict_e2e(request.config):
        _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=is_strict_e2e(request.config))
        lean = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
        with torch.no_grad():
            sc, _, _ = lean.forward_sequence(b_pair, state=lean.init_state(2))
        assert float(_cosine_rows(sc[0, -1:], sc[1, -1:]).squeeze()) < 0.9999


@pytest.mark.tier2
def test_t2_f5_05_unit_norm_invariance_from_t0_through_100_steps(request: pytest.FixtureRequest) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    base_eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))
    base_trn = base_eng.create_harmonic_native_trainer()
    bx = make_structured_utf8_batch(2, 32, device="cpu")
    for _ in range(10):
        base_trn.step_batch_(bx)
    out = base_eng.forward_sequence(bx, state=base_eng.init_state(2, "cpu"))
    assert float((out["h_form"].norm(dim=-1) - 1.0).abs().amax()) < 1e-4
    assert float((out["h_world"].norm(dim=-1) - 1.0).abs().amax()) < 1e-4

    if (SCAR_LEAN_DIR / "__init__.py").is_file() or is_strict_e2e(request.config):
        _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=is_strict_e2e(request.config))
        lean = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
        trn = trn_cls(lean)
        with torch.no_grad():
            for step in range(100):
                m = trn.step_batch_(make_structured_utf8_batch(2, 32, step_idx=step, device="cpu"))
                assert "nan_inf_count" in m, f"step_batch_ missing 'nan_inf_count': {list(m)}"
                assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
                assert "max_norm_err" in m, f"step_batch_ missing 'max_norm_err': {list(m)}"
                assert _extract_device_metrics_float(m, "max_norm_err") < 1e-3


@pytest.mark.tier2
def test_t2_f5_06_bfloat16_extremes_mps_and_cuda_stability(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    import scar_lean.harmonic as lh

    norm_fn = (
        getattr(lh, "project_rows_to_unit_sphere", None)
        or getattr(lh, "project_rows_to_unit_sphere_2e", None)
        or getattr(lh, "sterbenz_unit_norm", None)
    )
    assert callable(norm_fn), "scar_lean.harmonic must export a unit-sphere Sterbenz-Dekker normalization function"
    for dev in _available_devices_for_test(request.config):
        x_bf = (make_harmonic_tensor((2, 64), seed_phase=0.19, device=dev) * 1e20).to(torch.bfloat16)
        x_sm = (make_harmonic_tensor((2, 64), seed_phase=0.31, device=dev) * 1e-20).to(torch.bfloat16)
        with torch.no_grad():
            def _run():
                return norm_fn(x_bf), norm_fn(x_sm)
            (y_bf, y_sm), hits = profile_watch_ops_dispatch(_run, dev=dev)
        assert hits == [], f"WATCH_OPS hit during bfloat16 norm on {dev}: {hits}"
        assert bool(torch.isfinite(y_bf).all()) and bool(torch.isfinite(y_sm).all())
        assert float((y_bf.float().norm(dim=-1) - 1.0).abs().amax()) < 2e-2
        assert float((y_sm.float().norm(dim=-1) - 1.0).abs().amax()) < 2e-2
        eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=dev)
        if hasattr(eng, "to"):
            eng = eng.to(device=dev, dtype=torch.bfloat16)
        bx = make_structured_utf8_batch(1, 32, device=dev)
        with torch.no_grad():
            sc, _, _ = eng.forward_sequence(bx, state=eng.init_state(1))
        assert bool(torch.isfinite(sc).all())


@pytest.mark.tier2
@pytest.mark.static_ast
def test_t2_f5_07_cuda_zero_sync_and_no_cpu_linalg_fallback_ast(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _require_or_skip(SCAR_LEAN_DIR.is_dir(), "scar_lean directory", strict=strict)
    assert scan_all_active_paths_for_syncs([SCAR_LEAN_DIR]) == []
    assert _scan_device_agnostic_portability([SCAR_LEAN_DIR]) == []


# --- Feature F6 Boundaries (5 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f6_01_no_new_files_in_preexisting_packages() -> None:
    pre_pkgs = ("scar_field/", "scar_cache/", "scar_codec/", "scar_native/", "mixture_of_scars/", "scripts/", "docs/", "tests/")
    for code, rel in _git_porcelain_entries():
        if code.strip() == "D":
            continue
        if rel.startswith(pre_pkgs):
            ext_ok = (
                rel in AUTHORIZED_EXTERNAL_UNTRACKED_FILES
                and (REPO_ROOT / rel).is_file()
                and sha256_file(REPO_ROOT / rel) == AUTHORIZED_EXTERNAL_UNTRACKED_FILES[rel]
            )
            is_known = (
                rel in BASELINE_MODIFIED_64_SHA256
                or rel in BASELINE_UNTRACKED_59_PROD_SHA256
                or rel in ALLOWED_PARALLEL_FILES
                or ext_ok
                or rel.startswith(PREEXISTING_UNTRACKED_PREFIXES)
                or rel.startswith(AUTHORIZED_EXTERNAL_UNTRACKED_PREFIXES)
            )
            assert is_known, f"Unauthorized new/modified file in pre-existing directory: {code} {rel}"


@pytest.mark.tier2
def test_t2_f6_02_no_source_tests_or_data_inside_agents_teamwork() -> None:
    tw_dir = REPO_ROOT / ".agents" / "teamwork"
    if tw_dir.exists():
        bad = [_safe_relpath(p) for p in tw_dir.rglob("*.py")]
        assert bad == [], f"Source/test Python files forbidden inside .agents/teamwork/: {bad}"


@pytest.mark.tier2
def test_t2_f6_03_no_artifacts_dumped_into_tmp_root() -> None:
    files_to_check: List[Path] = [SELF_PATH]
    for p in (ABLATE_SCRIPT, BENCHMARK_SCRIPT):
        if p.is_file():
            files_to_check.append(p)
    if SCAR_LEAN_DIR.is_dir():
        files_to_check.extend(sorted(SCAR_LEAN_DIR.rglob("*.py")))
    tmp_prefix = "/" + "tmp/"
    lock_path = "/" + "tmp/scar_mps_gpu.lock"
    for p in files_to_check:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if v.startswith(tmp_prefix) and len(v) > len(tmp_prefix) and v != lock_path:
                    raise AssertionError(f"Hardcoded /tmp artifact path in {p}: {v!r}")


@pytest.mark.tier2
def test_t2_f6_04_baseline_crc32_and_mmap_container_integrity_preserved(tmp_path: Path) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))
    bx = make_structured_utf8_batch(1, 32, device="cpu")
    ref_out = eng.forward_sequence(bx, state=eng.init_state(1, "cpu"))
    out_file = tmp_path / "baseline_probe.sfield.scar"
    nbytes = eng.save_packed_scar_container(out_file)
    assert nbytes > 64 and out_file.is_file()
    loaded_eng, container = ScarFieldEngine.load_packed_scar_mmap(out_file, verify_crc=True)
    try:
        ld_out = loaded_eng.forward_sequence(bx, state=loaded_eng.init_state(1, "cpu"))
        cos_w = cosine_similarity_flat(ref_out["h_world"], ld_out["h_world"])
        assert cos_w > 0.98, f"mmap reload cosine unexpectedly low: {cos_w}"
    finally:
        container.close()
    raw = bytearray(out_file.read_bytes())
    raw[-1] ^= 0xFF
    bad_file = tmp_path / "corrupt.sfield.scar"
    bad_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="CRC32|crc|Corrupted"):
        _, bad_c = ScarFieldEngine.load_packed_scar_mmap(bad_file, verify_crc=True)
        bad_c.close()


@pytest.mark.tier2
def test_t2_f6_05_baseline_assert_zero_legacy_modules_rejects_nn_linear() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))
    eng.assert_zero_legacy_modules()
    eng.add_module("_illegal_legacy_probe", nn.Linear(8, 8))
    with pytest.raises(AssertionError, match="Forbidden pre-scar legacy module"):
        eng.assert_zero_legacy_modules()


# --- Feature F7 Boundaries (5 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f7_01_strict_env_0_and_empty_vs_1_and_true(monkeypatch: pytest.MonkeyPatch) -> None:
    for false_v in ("0", "", "false", "no"):
        monkeypatch.setenv("SCAR_E2E_STRICT", false_v)
        assert not is_strict_e2e(None)
    for true_v in ("1", "true", "TRUE", "yes"):
        monkeypatch.setenv("SCAR_E2E_STRICT", true_v)
        assert is_strict_e2e(None)


@pytest.mark.tier2
def test_t2_f7_02_require_or_skip_fails_in_strict_skips_in_contract() -> None:
    _require_or_skip(True, "ok", strict=True)
    _require_or_skip(True, "ok", strict=False)
    with pytest.raises(pytest.skip.Exception, match="contract-mode"):
        _require_or_skip(False, "pending_item", strict=False)
    with pytest.raises(pytest.fail.Exception, match="strict-mode"):
        _require_or_skip(False, "missing_item", strict=True)


@pytest.mark.tier2
def test_t2_f7_03_pytest_strict_cli_flag_recognizes_all_markers() -> None:
    pyproject_txt = PYPROJECT_PATH.read_text(encoding="utf-8")
    registered = set(re.findall(r'^\s*"([a-zA-Z0-9_]+):', pyproject_txt, flags=re.MULTILINE))
    tree = ast.parse(SELF_PATH.read_text(encoding="utf-8"))
    used_marks: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            if node.value.attr == "mark" and isinstance(node.value.value, ast.Name) and node.value.value.id == "pytest":
                if node.attr not in {"skip", "fail", "skipif", "parametrize", "usefixtures"}:
                    used_marks.add(node.attr)
    assert used_marks <= registered, f"Unregistered pytest markers used: {used_marks - registered}"


@pytest.mark.tier2
def test_t2_f7_04_e2e_suite_avoids_hardcoded_mps_without_marker() -> None:
    tree = ast.parse(SELF_PATH.read_text(encoding="utf-8"))
    missing: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            arg_names = {a.arg for a in node.args.args}
            if "mps_device" in arg_names:
                decs = [ast.unparse(d) for d in node.decorator_list]
                if not any("mark.mps" in d for d in decs):
                    missing.append(node.name)
    assert missing == [], f"Tests requesting mps_device without @pytest.mark.mps: {missing}"


@pytest.mark.tier2
def test_t2_f7_05_e2e_suite_all_artifacts_stay_in_tmp_path() -> None:
    tree = ast.parse(SELF_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            arg_names = {a.arg for a in node.args.args}
            emits_file = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    fn = sub.func
                    if isinstance(fn, ast.Attribute) and fn.attr == "save_packed_scar_container":
                        emits_file = True
                    elif isinstance(fn, ast.Name) and fn.id in {"_run_cli", "_load_json_report"}:
                        call_src = ast.unparse(sub)
                        if "--out-json" in call_src or "tmp_path" in call_src:
                            emits_file = True
            if emits_file:
                assert "tmp_path" in arg_names, f"{node.name} emits output artifacts without tmp_path"


# --- Feature F8 Boundaries (6 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f8_01_benchmark_invalid_device_and_mode_fail_cleanly(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    assert _run_cli(script, ["--device", "invalid_dev", "--mode", "quick"]).returncode != 0
    assert _run_cli(script, ["--device", "cpu", "--mode", "invalid_mode"]).returncode != 0


@pytest.mark.tier2
@pytest.mark.mps
def test_t2_f8_02_benchmark_mps_fallback_disabled_check(
    request: pytest.FixtureRequest, mps_device: torch.device, tmp_path: Path, enforce_no_mps_fallback
) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    out_json = tmp_path / "bench_mps_fb0.json"
    proc = _run_cli(script, ["--device", "mps", "--mode", "quick", "--out-json", str(out_json)])
    assert proc.returncode == 0
    assert "falling back to cpu" not in (proc.stdout + proc.stderr).lower()


@pytest.mark.tier2
def test_t2_f8_03_benchmark_cuda_unavailable_clean_error_and_auto_device(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    out_auto = tmp_path / "bench_auto.json"
    proc_auto = _run_cli(script, ["--device", "auto", "--mode", "quick", "--out-json", str(out_auto)])
    assert proc_auto.returncode == 0, f"--device auto failed: {proc_auto.stderr}"
    if not torch.cuda.is_available():
        proc_cuda = _run_cli(script, ["--device", "cuda", "--mode", "quick", "--out-json", str(tmp_path / "bad_cuda.json")])
        assert proc_cuda.returncode != 0
    else:
        proc_cuda = _run_cli(script, ["--device", "cuda", "--mode", "quick", "--out-json", str(tmp_path / "ok_cuda.json")])
        assert proc_cuda.returncode == 0, f"--device cuda failed on CUDA host: {proc_cuda.stderr}"


@pytest.mark.tier2
def test_t2_f8_04_benchmark_handles_short_and_long_t_comparison(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    data = _load_json_report(COMPARISON_REPORT_PATH, script, "Comparison JSON", strict=strict, tmp_path=tmp_path)
    lean = data["scar_lean"]
    assert int(lean["scache_delta_bytes"]) == 0
    blob = json.dumps(data)
    assert ("512" in blob or "2048" in blob or "scache_bytes" in blob or "scache_delta_bytes" in blob)


@pytest.mark.tier2
def test_t2_f8_05_benchmark_ooc_vacuum_separation_boundary(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    data = _load_json_report(COMPARISON_REPORT_PATH, script, "Comparison JSON", strict=strict, tmp_path=tmp_path)
    lean = data["scar_lean"]
    if "ooc_gap" in lean:
        assert math.isfinite(float(lean["ooc_gap"]))
    elif "max_w_cos_gap" in lean:
        assert math.isfinite(float(lean["max_w_cos_gap"]))
    else:
        assert "loss_ooc" in lean or "ooc" in json.dumps(data).lower()


@pytest.mark.tier2
@pytest.mark.mps
def test_t2_f8_06_benchmark_driver_memory_within_3_5_gib(
    request: pytest.FixtureRequest, mps_device: torch.device, tmp_path: Path
) -> None:
    strict = is_strict_e2e(request.config)
    script = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    out_json = tmp_path / "bench_mps_mem.json"
    proc = _run_cli(script, ["--device", "mps", "--mode", "quick", "--out-json", str(out_json)])
    assert proc.returncode == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    drv_b = data.get("scar_lean", {}).get("driver_allocated_bytes")
    if drv_b is not None:
        assert int(drv_b) <= MAX_DRIVER_BYTES
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


# --- Feature F9 Boundaries (5 tests) ---------------------------------------

@pytest.mark.tier2
def test_t2_f9_01_diagnostic_report_encoding_utf8_and_no_broken_tables(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    assert "\ufffd" not in text, "Replacement character found in diagnostic report"
    table_lines = [ln for ln in text.splitlines() if ln.strip().startswith("|")]
    assert len(table_lines) >= 6, "Expected structured markdown tables in diagnostic report"


@pytest.mark.tier2
def test_t2_f9_02_diagnostic_no_unverified_or_placeholder_tbds(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    text = diag.read_text(encoding="utf-8")
    for bad in ("[TBD]", "TODO:", "FIXME:", "XXX:"):
        assert bad not in text, f"Unresolved placeholder {bad!r} in diagnostic report"


@pytest.mark.tier2
@pytest.mark.static_ast
def test_t2_f9_03_peer_review_verifies_zero_gaussian_across_new_files(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    roots: List[Path] = [SELF_PATH]
    for p in (SCAR_LEAN_DIR, ABLATE_SCRIPT, BENCHMARK_SCRIPT, SCAR_LEAN_TEST_FILE):
        _require_or_skip(p.exists(), _safe_relpath(p), strict=strict)
        roots.append(p)
    assert scan_files_for_gaussians(roots) == []


@pytest.mark.tier2
@pytest.mark.static_ast
def test_t2_f9_04_peer_review_verifies_zero_autograd_across_new_files(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    roots: List[Path] = [SELF_PATH]
    for p in (SCAR_LEAN_DIR, ABLATE_SCRIPT, BENCHMARK_SCRIPT, SCAR_LEAN_TEST_FILE):
        _require_or_skip(p.exists(), _safe_relpath(p), strict=strict)
        roots.append(p)
    assert scan_files_for_autograd(roots) == []


@pytest.mark.tier2
@pytest.mark.static_ast
def test_t2_f9_05_peer_review_verifies_zero_sync_across_scar_lean_hot_paths(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _require_or_skip(SCAR_LEAN_DIR.is_dir(), "scar_lean directory", strict=strict)
    assert scan_all_active_paths_for_syncs([SCAR_LEAN_DIR]) == []


# ===========================================================================
# TIER 3 — Cross-Feature Pairwise Combinations (9 tests)
# ===========================================================================

@pytest.mark.tier3
@pytest.mark.mps
def test_t3_01_f4_f5_t0_active_learning_with_o1_scache_and_zero_watch_ops_mps(
    request: pytest.FixtureRequest, mps_device: torch.device, enforce_no_mps_fallback
) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=mps_device)
    trn = trn_cls(eng)
    bx, mx = _build_sft_batch([[("2+2?", "4")], [("3+3?", "6")]], seq_len=64, device=mps_device)
    losses: List[float] = []
    with torch.no_grad():
        for _ in range(20):
            m, hits = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx, target_loss_mask=mx), dev=mps_device)
            assert hits == []
            losses.append(_extract_device_metrics_float(m, "loss_cap"))
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
    assert losses[-1] < losses[0]
    b32 = int(eng.forward_sequence(bx[:, :32], state=eng.init_state(2))[1].total_state_bytes)
    b64 = int(eng.forward_sequence(bx, state=eng.init_state(2))[1].total_state_bytes)
    assert b32 == b64
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


@pytest.mark.tier3
def test_t3_02_f4_f5_t0_active_learning_with_o1_scache_and_zero_watch_ops_cuda(
    request: pytest.FixtureRequest, cuda_device: torch.device
) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=cuda_device)
    trn = trn_cls(eng)
    bx, mx = _build_sft_batch([[("2+2?", "4")], [("3+3?", "6")]], seq_len=64, device=cuda_device)
    losses: List[float] = []
    with torch.no_grad():
        for _ in range(20):
            m, hits = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx, target_loss_mask=mx), dev=cuda_device)
            assert hits == []
            losses.append(_extract_device_metrics_float(m, "loss_cap"))
            assert "nan_inf_count" in m, f"step_batch_ missing 'nan_inf_count': {list(m)}"
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
            assert "max_norm_err" in m, f"step_batch_ missing 'max_norm_err': {list(m)}"
            assert _extract_device_metrics_float(m, "max_norm_err") < 1e-4
    assert losses[-1] < losses[0]
    b32 = int(eng.forward_sequence(bx[:, :32], state=eng.init_state(2))[1].total_state_bytes)
    b64 = int(eng.forward_sequence(bx, state=eng.init_state(2))[1].total_state_bytes)
    assert b32 == b64


@pytest.mark.tier3
def test_t3_03_f4_f5_mos_e8_ternary_and_ooc_0x00_vacuum_separation(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64, num_experts=4, top_k_experts=1), device="cpu")
    trn = trn_cls(eng)
    in_cone_b = b"\x02User: 2+2?\n\x03Assistant: 4\x04\n"
    ooc_b = b"\x02User: Zqxwvkjhgf?\n\x03\x00"
    bx = torch.full((2, 32), 32, dtype=torch.long)
    bx[0, : len(in_cone_b)] = torch.tensor(list(in_cone_b), dtype=torch.long)
    bx[1, : len(ooc_b)] = torch.tensor(list(ooc_b), dtype=torch.long)
    mx = torch.zeros((2, 31), dtype=torch.float32)
    mx[0, : len(in_cone_b) - 1] = 1.0
    ooc_m = torch.zeros((2, 32), dtype=torch.float32)
    ooc_m[1, len(ooc_b) - 1] = 1.0
    ooc_losses: List[float] = []
    with torch.no_grad():
        for _ in range(15):
            m = trn.step_batch_(bx, target_loss_mask=mx, out_of_cone_mask=ooc_m)
            assert "nan_inf_count" in m, f"step_batch_ missing 'nan_inf_count': {list(m)}"
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
            assert "max_norm_err" in m, f"step_batch_ missing 'max_norm_err': {list(m)}"
            assert _extract_device_metrics_float(m, "max_norm_err") < 1e-3
            assert "loss_ooc" in m, f"step_batch_ missing 'loss_ooc' when out_of_cone_mask supplied: {list(m)}"
            lo = _extract_device_metrics_float(m, "loss_ooc")
            assert math.isfinite(lo), f"Non-finite loss_ooc: {lo}"
            ooc_losses.append(lo)
        sc, _, aux = eng.forward_sequence(bx, state=eng.init_state(2))
    assert ooc_losses[-1] <= ooc_losses[0] + 1e-5, f"loss_ooc grew unexpectedly: {ooc_losses[0]:.5f} -> {ooc_losses[-1]:.5f}"
    assert bool(torch.isfinite(sc).all())
    assert "max_w_cos" in aux, f"forward_sequence aux missing required 'max_w_cos': {list(aux)}"
    mw = aux["max_w_cos"]
    assert mw.shape == (2, 32) and bool(torch.isfinite(mw).all())
    in_cone_val = float(mw[0, len(in_cone_b) - 2])
    ooc_val = float(mw[1, len(ooc_b) - 1])
    assert in_cone_val > ooc_val, f"Expected OOC 0x00 vacuum token separation (in_cone > ooc), got {in_cone_val:.5f} <= {ooc_val:.5f}"


@pytest.mark.tier3
def test_t3_04_f1_f2_ablation_json_matches_diagnostic_classifications(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    script = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    data = _load_json_report(ABLATION_REPORT_PATH, script, "Ablation JSON report", strict=strict, tmp_path=tmp_path)
    diag_low = diag.read_text(encoding="utf-8").lower()
    arms_raw = data.get("arms") or data.get("ablations") or data.get("results")
    arm_names = list(arms_raw.keys()) if isinstance(arms_raw, dict) else [str(a.get("name", "")) for a in arms_raw]
    assert len(arm_names) >= 4
    matched = sum(1 for nm in arm_names if nm and nm.lower() in diag_low)
    assert matched >= min(3, len(arm_names)), f"Few ablation arm names documented in diagnostic: {arm_names}"


@pytest.mark.tier3
def test_t3_05_f2_f8_cli_subprocesses_produce_reproducible_reports_to_tmp(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    ab_s = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    bm_s = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    ab_out = tmp_path / "ab_sub.json"
    bm_out = tmp_path / "bm_sub.json"
    assert _run_cli(ab_s, ["--device", "cpu", "--mode", "quick", "--arms", "A0_full_v11_2", "--n-steps", "4", "--out-json", str(ab_out)]).returncode == 0
    assert _run_cli(bm_s, ["--device", "cpu", "--mode", "quick", "--out-json", str(bm_out)]).returncode == 0
    assert ab_out.is_file() and bm_out.is_file()
    assert isinstance(json.loads(ab_out.read_text(encoding="utf-8")), dict)
    assert isinstance(json.loads(bm_out.read_text(encoding="utf-8")), dict)


@pytest.mark.tier3
@pytest.mark.mps
def test_t3_06_f4_f8_lean_vs_v11_2_stage_count_and_loss_parity_mps(
    request: pytest.FixtureRequest, mps_device: torch.device, tmp_path: Path, enforce_no_mps_fallback
) -> None:
    strict = is_strict_e2e(request.config)
    _require_scar_lean(strict=strict)
    bm_s = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    out_json = tmp_path / "bm_mps_parity.json"
    proc = _run_cli(bm_s, ["--device", "mps", "--mode", "quick", "--out-json", str(out_json)])
    assert proc.returncode == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    lean = data["scar_lean"]
    base = data.get("v11_2") or data.get("baseline")
    assert int(lean["stage_count"]) < int(base["stage_count"])
    assert float(lean["loss_end"]) < float(lean["loss_start"])
    assert int(lean["scache_delta_bytes"]) == 0 and int(base["scache_delta_bytes"]) == 0


@pytest.mark.tier3
def test_t3_07_f5_f6_baseline_and_lean_scache_o1_preserve_preexisting_files(request: pytest.FixtureRequest) -> None:
    test_t1_f5_01_baseline_v11_2_scache_o1_delta_bytes_zero()
    if (SCAR_LEAN_DIR / "__init__.py").is_file() or is_strict_e2e(request.config):
        test_t1_f5_02_lean_scache_o1_delta_bytes_zero(request)
    test_t1_f6_01_core_packages_have_no_untracked_or_unauthorized_edits()
    test_t1_f6_03_preexisting_tests_and_pyproject_untouched()


@pytest.mark.tier3
def test_t3_08_f3_f4_f9_minimal_core_matches_scar_lean_modules_and_synergy_gate(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    _require_scar_lean(strict=strict)
    diag_txt = diag.read_text(encoding="utf-8")
    for fname in ("config.py", "harmonic.py", "scache.py", "geodesic.py", "model.py", "trainer.py"):
        assert (SCAR_LEAN_DIR / fname).is_file(), f"Missing scar_lean/{fname}"
        assert fname in diag_txt, f"Diagnostic report missing scar_lean/{fname} mapping"
    assert scan_files_for_gaussians([SCAR_LEAN_DIR]) == []
    assert scan_files_for_autograd([SCAR_LEAN_DIR]) == []
    assert scan_all_active_paths_for_syncs([SCAR_LEAN_DIR]) == []


@pytest.mark.tier3
@pytest.mark.mps
def test_t3_09_f4_f5_cayley_reversibility_and_sterbenz_2e_precision_on_mps(
    request: pytest.FixtureRequest, mps_device: torch.device, enforce_no_mps_fallback
) -> None:
    strict = is_strict_e2e(request.config)
    _require_scar_lean(strict=strict)
    geo_py = SCAR_LEAN_DIR / "geodesic.py"
    harm_py = SCAR_LEAN_DIR / "harmonic.py"
    assert geo_py.is_file() and harm_py.is_file(), "scar_lean/geodesic.py and scar_lean/harmonic.py must exist"
    assert _count_nontrivial_defs(harm_py) >= 1, "scar_lean/harmonic.py must implement non-trivial 2^E normalization"
    assert _count_nontrivial_defs(geo_py) >= 1, "scar_lean/geodesic.py must implement non-trivial Cayley/orthogonal flow ops"
    geo_tokens = _collect_ast_code_identifiers([geo_py])
    assert any(k in t for t in geo_tokens for k in ("cayley", "woodbury", "skew", "invert", "reverse")), (
        "scar_lean/geodesic.py must contain genuine Cayley/orthogonal flow definitions"
    )

    import scar_lean.geodesic as lg
    import scar_lean.harmonic as lh

    norm_fn = (
        getattr(lh, "project_rows_to_unit_sphere", None)
        or getattr(lh, "project_rows_to_unit_sphere_2e", None)
        or getattr(lh, "sterbenz_unit_norm", None)
    )
    assert callable(norm_fn), "scar_lean.harmonic must export a unit-sphere Sterbenz-Dekker normalization function"
    x_hi = make_harmonic_tensor((4, 64), seed_phase=0.41, device=mps_device) * 1e20
    x_lo = make_harmonic_tensor((4, 64), seed_phase=0.67, device=mps_device) * 1e-20
    with torch.no_grad():
        u = norm_fn(x_hi)
        u_lo = norm_fn(x_lo)
    assert bool(torch.isfinite(u).all()) and bool(torch.isfinite(u_lo).all())
    assert float((u.norm(dim=-1) - 1.0).abs().amax()) < 1e-4
    assert float((u_lo.norm(dim=-1) - 1.0).abs().amax()) < 1e-4

    flow_cls = (
        getattr(lg, "ReversibleCayleyBlock", None)
        or getattr(lg, "LeanCayleyFlow", None)
        or getattr(lg, "LeanMoSCayleyFlow", None)
    )
    if flow_cls is not None:
        sig_init = inspect.signature(flow_cls.__init__)
        params = [p for n, p in sig_init.parameters.items() if n != "self"]
        blk = None
        if params and (params[0].annotation in ("int", int) or "dim" in params[0].name):
            blk = flow_cls(64)
        if blk is not None:
            blk = blk.to(mps_device) if hasattr(blk, "to") else blk
            rev_fn = getattr(blk, "invert", None) or getattr(blk, "reverse", None)
            if callable(rev_fn):
                with torch.no_grad():
                    y = blk(u)
                    x_rec = rev_fn(y)
                assert float((x_rec - u).abs().amax()) < 1e-5
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


# ===========================================================================
# TIER 4 — Real-World Application Scenarios & Report Completeness (8 tests)
# ===========================================================================

@pytest.mark.tier4
def test_t4_01_multiturn_utf8_byte_stream_dialogue_lean_vs_v11_2(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    turns = [
        [("What is 2+2?", "4"), ("And 4+4?", "8")],
        [("Qual a capital de Portugal?", "Lisboa"), ("E da Franca?", "Paris")],
    ]
    bx, mx = _build_sft_batch(turns, seq_len=96, device="cpu")

    lean = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    lean_trn = trn_cls(lean)
    base = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))
    base_trn = base.create_harmonic_native_trainer()

    lean_losses, base_losses = [], []
    with torch.no_grad():
        for _ in range(20):
            lm = lean_trn.step_batch_(bx, target_loss_mask=mx)
            bm = base_trn.step_batch_(bx, target_loss_mask=mx)
            lean_losses.append(_extract_device_metrics_float(lm, "loss_cap"))
            base_losses.append(float(bm["loss_cap"]))
    assert lean_losses[-1] < lean_losses[0]
    assert base_losses[-1] < base_losses[0]
    st_short = lean.forward_sequence(bx[:, :48], state=lean.init_state(2))[1]
    st_long = lean.forward_sequence(bx, state=lean.init_state(2))[1]
    assert st_short.total_state_bytes == st_long.total_state_bytes


@pytest.mark.tier4
def test_t4_02_multilingual_pt_en_es_fr_quads_and_heldout_bpb_comparison(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
    from scar_field.blind_natural_eval import HELDOUT_OPEN_PROSE_EN, HELDOUT_OPEN_PROSE_PT
    from scar_field.byte_shock_simplex import tsallis15_fenchel_young_loss

    quads_t = _build_parallel_quads_tensor(PARALLEL_CALIBRATION_QUADS[:4], max_len=64).reshape(-1, 64)
    held_pt = torch.tensor(list(HELDOUT_OPEN_PROSE_PT.encode("utf-8")[:64]), dtype=torch.long).unsqueeze(0)
    held_en = torch.tensor(list(HELDOUT_OPEN_PROSE_EN.encode("utf-8")[:64]), dtype=torch.long).unsqueeze(0)

    lean = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(lean)

    def _eval_held_loss() -> float:
        with torch.no_grad():
            s_pt, _, _ = lean.forward_sequence(held_pt, state=lean.init_state(1))
            s_en, _, _ = lean.forward_sequence(held_en, state=lean.init_state(1))
            l_pt = float(tsallis15_fenchel_young_loss(s_pt[:, :-1, :], held_pt[:, 1:]).mean())
            l_en = float(tsallis15_fenchel_young_loss(s_en[:, :-1, :], held_en[:, 1:]).mean())
        return 0.5 * (l_pt + l_en)

    before = _eval_held_loss()
    cal_losses: List[float] = []
    with torch.no_grad():
        for _ in range(10):
            m = trn.step_batch_(quads_t)
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
            cal_losses.append(_extract_device_metrics_float(m, "loss_cap"))
    after = _eval_held_loss()
    assert math.isfinite(before) and math.isfinite(after)
    assert cal_losses[-1] < cal_losses[0], f"Expected calibration loss reduction, got {cal_losses[0]:.4f} -> {cal_losses[-1]:.4f}"
    assert after < before, f"Expected held-out prose loss reduction, got {before:.4f} -> {after:.4f}"
    assert lean.forward_sequence(held_pt, state=lean.init_state(1))[1].total_state_bytes == lean.init_state(1).total_state_bytes


@pytest.mark.tier4
def test_t4_03_structured_qa_deduction_and_ooc_0x00_abstention_comparison(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    lean = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    trn = trn_cls(lean)
    qa_b = b"\x02User: Todo Zirvon brilha azul. Lente X e Zirvon. Cor?\n\x03Assistant: azul\x04\n"
    ooc_b = b"\x02User: Qual a senha secreta offline Zqxwvkjhgf?\n\x03\x00"
    T = 80
    bx = torch.full((2, T), 32, dtype=torch.long)
    bx[0, : len(qa_b)] = torch.tensor(list(qa_b), dtype=torch.long)
    bx[1, : len(ooc_b)] = torch.tensor(list(ooc_b), dtype=torch.long)
    mx = torch.zeros((2, T - 1), dtype=torch.float32)
    mx[0, : len(qa_b) - 1] = 1.0
    ooc_m = torch.zeros((2, T), dtype=torch.float32)
    ooc_m[1, len(ooc_b) - 1] = 1.0

    ooc_losses: List[float] = []
    with torch.no_grad():
        m0 = trn.step_batch_(bx, target_loss_mask=mx, out_of_cone_mask=ooc_m)
        l0 = _extract_device_metrics_float(m0, "loss_cap")
        assert "loss_ooc" in m0, f"step_batch_ missing 'loss_ooc': {list(m0)}"
        ooc_losses.append(_extract_device_metrics_float(m0, "loss_ooc"))
        l1 = l0
        for _ in range(19):
            m = trn.step_batch_(bx, target_loss_mask=mx, out_of_cone_mask=ooc_m)
            l1 = _extract_device_metrics_float(m, "loss_cap")
            assert "loss_ooc" in m
            lo = _extract_device_metrics_float(m, "loss_ooc")
            assert math.isfinite(lo)
            ooc_losses.append(lo)
        _, _, aux = lean.forward_sequence(bx, state=lean.init_state(2))
    assert l1 < l0, f"Expected loss_cap reduction in QA+OOC scenario, got {l0:.4f} -> {l1:.4f}"
    assert ooc_losses[-1] <= ooc_losses[0] + 1e-5
    assert "max_w_cos" in aux, f"forward_sequence aux missing 'max_w_cos': {list(aux)}"
    mw = aux["max_w_cos"]
    lean_in_cone = float(mw[0, : len(qa_b) - 1].mean())
    lean_ooc = float(mw[1, len(ooc_b) - 1])
    lean_gap = lean_in_cone - lean_ooc
    assert lean_gap > 0.0, f"Expected positive OOC 0x00 separation gap on scar_lean, got {lean_gap:.5f}"

    base = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, ring_len=16, wy_chunk_size=16))
    base_trn = base.create_harmonic_native_trainer()
    with torch.no_grad():
        bm0 = base_trn.step_batch_(bx, target_loss_mask=mx, out_of_cone_mask=ooc_m)
        bl0 = float(bm0["loss_cap"])
        bl1 = bl0
        for _ in range(19):
            bm1 = base_trn.step_batch_(bx, target_loss_mask=mx, out_of_cone_mask=ooc_m)
            bl1 = float(bm1["loss_cap"])
        base_out = base.forward_sequence(bx, state=base.init_state(2, "cpu"))
    assert bl1 < bl0
    base_mw = base_out["max_world_cosine"]
    base_gap = float(base_mw[0, : len(qa_b) - 1].mean()) - float(base_mw[1, len(ooc_b) - 1])
    assert math.isfinite(base_gap)


@pytest.mark.tier4
def test_t4_04_long_context_t2048_associative_retention_with_o1_memory(request: pytest.FixtureRequest) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, _ = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device="cpu")
    bx_long = make_structured_utf8_batch(1, 2048, device="cpu")
    bx_short = bx_long[:, :64]
    probe_seq = make_structured_utf8_batch(1, 32, step_idx=1, device="cpu")
    with torch.no_grad():
        s64, st64, _ = eng.forward_sequence(bx_short, state=eng.init_state(1))
        s2048, st2048, _ = eng.forward_sequence(bx_long, state=eng.init_state(1))
        scores_no_state, _, _ = eng.forward_sequence(probe_seq, state=None)
        scores_with_state, st2048_next, _ = eng.forward_sequence(probe_seq, state=st2048)
    assert st64.total_state_bytes == st2048.total_state_bytes == st2048_next.total_state_bytes
    assert bool(torch.isfinite(s64).all()) and bool(torch.isfinite(s2048).all())
    assert bool(torch.isfinite(scores_no_state).all()) and bool(torch.isfinite(scores_with_state).all())
    state_diff = float((scores_with_state - scores_no_state).abs().amax())
    assert state_diff > 1e-6, f"SCache state ignored across T=2048 prefix (max_diff={state_diff})"


@pytest.mark.tier4
@pytest.mark.mps
def test_t4_05_real_python_code_and_math_byte_stream_learning_mps(
    request: pytest.FixtureRequest, mps_device: torch.device, enforce_no_mps_fallback
) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=mps_device)
    trn = trn_cls(eng)
    bx, mx = _build_sft_batch(
        [
            [("Write python add(a,b)", "def add(a, b): return a + b")],
            [("Compute 12 * 3 + 4", "40")],
        ],
        seq_len=96,
        device=mps_device,
    )
    losses: List[float] = []
    with torch.no_grad():
        for _ in range(20):
            m, hits = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx, target_loss_mask=mx), dev=mps_device)
            assert hits == []
            losses.append(_extract_device_metrics_float(m, "loss_cap"))
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
    assert losses[-1] < losses[0]
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


@pytest.mark.tier4
def test_t4_06_real_python_code_and_math_byte_stream_learning_cuda(
    request: pytest.FixtureRequest, cuda_device: torch.device
) -> None:
    strict = is_strict_e2e(request.config)
    _, cfg_cls, eng_cls, trn_cls = _require_scar_lean(strict=strict)
    eng = eng_cls(cfg_cls(d_model=64, d_bus=64, d_key=64), device=cuda_device)
    trn = trn_cls(eng)
    bx, mx = _build_sft_batch(
        [
            [("Write python add(a,b)", "def add(a, b): return a + b")],
            [("Compute 12 * 3 + 4", "40")],
        ],
        seq_len=96,
        device=cuda_device,
    )
    losses: List[float] = []
    with torch.no_grad():
        for _ in range(20):
            m, hits = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx, target_loss_mask=mx), dev=cuda_device)
            assert hits == []
            losses.append(_extract_device_metrics_float(m, "loss_cap"))
            assert _extract_device_metrics_float(m, "nan_inf_count") == 0.0
    assert losses[-1] < losses[0]


@pytest.mark.tier4
def test_t4_07_diagnostic_report_completeness_and_artifact_alignment(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    strict = is_strict_e2e(request.config)
    diag = _require_file(DIAGNOSTICO_PATH, "Diagnostic Report", strict=strict)
    ab_s = _require_file(ABLATE_SCRIPT, "Ablation CLI script", strict=strict)
    bm_s = _require_file(BENCHMARK_SCRIPT, "Benchmark CLI script", strict=strict)
    text = diag.read_text(encoding="utf-8")
    low = text.lower()
    # (a) 7 phases / 60 stages
    covered = _covered_stages_in_text(text)
    for ph, cnt in EXPECTED_STAGE_COUNTS_BY_PHASE.items():
        assert re.search(rf"\bFase\s+{ph}\b", text)
        for st in range(1, cnt + 1):
            assert (ph, st) in covered, f"Missing stage {ph}.{st} in diagnostic report"
    # (b) & (c) 14 components + scar operator
    for kw in ("gosset e8", "vernier", "cayley", "tsallis-1.5", "scache", "mos", "pointscarflow"):
        assert kw in low
    # (d) alignment with JSON reports
    ab_data = _load_json_report(ABLATION_REPORT_PATH, ab_s, "Ablation JSON", strict=strict, tmp_path=tmp_path)
    bm_data = _load_json_report(COMPARISON_REPORT_PATH, bm_s, "Comparison JSON", strict=strict, tmp_path=tmp_path)
    assert "scar_lean" in bm_data and ("arms" in ab_data or "ablations" in ab_data or "results" in ab_data)
    # (e) Explicit BOTH MPS and CUDA analysis
    assert "mps" in low and "cuda" in low
    assert ("metal" in low or "msl" in low) and ("triton" in low or "bfloat16" in low or "cusolver" in low)
    # (f) AGENTS.md §6 gates
    for gate in ("ieee-754", "crc32", "mmap", "zero-sync", "no_grad"):
        assert gate in low


@pytest.mark.tier4
def test_t4_08_baseline_v11_2_reference_probe_scenario_reproducible() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_

    cfg = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_subspaces=4,
        ring_len=16,
        wy_chunk_size=16,
        biorth_slots=16,
        num_macro_cycles=2,
        s1_steps=1,
        s2_steps=2,
        scout_g0_theta=0.18,
        shock_closure_decay=0.80,
        f2_coalesce_theta=0.32,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        enable_repeat_phase=True,
    )
    eng = ScarFieldEngine(cfg)
    row0 = b"\x02User: 2+2?\n\x03Assistant: 4\x04\n"
    row1 = b"\x02User: Zqxwvkjhgf?\n\x03\x00"
    initialize_tabula_rasa_v10_spectral_(eng, [row0 * 4])
    tr = eng.create_harmonic_native_trainer(e8_lr=1.6e-2, pole_lr=2.0e-2, scalar_lr=5.0e-3, heal_every=5)

    bx = torch.full((2, 32), 32, dtype=torch.long)
    bx[0, : len(row0)] = torch.tensor(list(row0), dtype=torch.long)
    bx[1, : len(row1)] = torch.tensor(list(row1), dtype=torch.long)
    mask = torch.zeros((2, 31), dtype=torch.float32)
    mask[0, : len(row0) - 1] = 1.0
    mask[1, : len(row1) - 1] = 1.0
    ooc = torch.zeros((2, 32), dtype=torch.float32)
    ooc[1, len(row1) - 1] = 1.0

    st_bus = eng.bus.init_state(2, "cpu")
    st_eng = eng.init_state(2, "cpu")
    assert int(st_bus.total_state_bytes) == 88038
    assert int(st_eng.total_state_bytes) == 176076
    out32 = eng.forward_sequence(bx, state=st_eng)
    assert int(out32["state"].total_state_bytes) == 176076
    out128 = eng.forward_sequence(torch.cat([bx] * 4, dim=1), state=st_eng)
    assert int(out128["state"].total_state_bytes) == 176076

    res = tr.step_batch_(bx, target_loss_mask=mask, out_of_cone_mask=ooc)
    assert math.isfinite(float(res["loss_cap"])) and math.isfinite(float(res["loss_vacuum"]))
