# Auditoria Arquitetural Integral (100%) e Revisão Científica em Pares — `ScarField` / `SCache` / `MoS` / `PointScarFlow` (`R4` & `AGENTS.md` §§1–6)

**Repositório Canônico:** `/Users/juliocesarreisfilho/Projects/scar-cache`  
**Milestone:** `M_bench_train_vis` (`SM2_r4_learning_3d_audit`, Feature #13 / `R4`)  
**Dispositivo & Runtime:** Apple M2 (16 GB Unified Memory), `mps:0`, PyTorch `2.15.0`, Python `3.13.15`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65`, `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45`, Lock `/tmp/scar_mps_gpu.lock`  
**Artefatos Empíricos Verificados:**
- `SM1` (`R3` & `R5`): `scripts/benchmark_m_bench_r3_r5_mps.py`, `/tmp/m_bench_r3_r5_mps.json`, `docs/M_BENCH_R3_MPS_BENCHMARKS_REPORT.md`, `docs/R5_LEARNING_VISUALIZATION_PLAN.md` (§6)
- `SM2` (`R4` & `3D OT` & `2^E` Hardening): `scripts/run_m_bench_r4_learning_3d_mps.py`, `/tmp/m_bench_r4_learning_3d_mps.json`, `scar_native/chunkwise_wy.py`, `tests/test_m_bench_r4_learning_3d.py`

---

## Sumário Executivo (`AGENTS.md` §§1–6 — Veredicto de Conformidade)

A auditoria estática de **100% do código ativo** (`58` arquivos `.py`, `60,734` linhas Python; mais `14` scripts/módulos em `adversarial/`, `4,549` linhas) e a bateria empírica completa em `Apple Metal / mps:0` confirmam que o repositório pós-expurgo cumpre integralmente os seis mandatos normativos de `AGENTS.md`:

| Invariante / Requisito (`AGENTS.md`) | Resultado Auditado | Evidência Direta |
|---|---|---|
| **Paridade de Governança & Higiene de Repo** | **PASS (`0` diff)** | `diff -u ~/.gemini/config/rules/AGENTS.md ./AGENTS.md` exit `0` (`14,544 B`); `0` arquivos `.agents/teamwork/` no repositório; arquivo espúrio `=` de `0 B` removido da raiz |
| **Zero Legado (`nn.Linear`/HF/WebGPU/BPE)** | **PASS (`0` ativos)** | `0` usos ativos de `nn.Linear`/`nn.LayerNorm`/`nn.RMSNorm`/`nn.Softmax`/`transformers`/`webgpu`/`.wgsl`; `ScarFieldEngine.assert_zero_legacy_modules()` ativo |
| **§5 Zero-Gaussianas desde $T=0$** | **PASS (`0` AST hits)** | `ast.walk` em `58/58` arquivos `.py` ativos + `14/14` `adversarial/*.py`: **`0`** ocorrências de `randn`/`normal_`/`erf`/`erfc`/`erfinv`/`gauss` |
| **§2 & §6f 100% Pós-Backprop (`@torch.no_grad()`)** | **PASS (`0` AST hits)** | `ast.walk` em `58/58` `.py` ativos + `14/14` `adversarial/*.py`: **`0`** `loss.backward()`, `autograd.grad`, `autograd.Function` ou `requires_grad=True` |
| **§2 & §6f Zero-Sync GPU/MPS nos Hot Paths** | **PASS (`WATCH_OPS == []`)** | `896` hits AST brutos classificados exaustivamente: **`0` violações** nos hot paths de treino/forward (`step_batch_`, `forward_sequence`, `PointScarFlow.{sample,learn_step_no_grad}`, `TelemetryCollector.record_step_`, `SCache`, `chunkwise_wy`); `_WatchDispatchMode(use_dispatch=True)` = **`[]`** |
| **§2 `SCache` Estritamente $\mathcal{O}(1)$** | **PASS (`delta_bytes == 0`)** | `KalmanBusState` (`123,558 B` em `cycles=2`; `28,771 B` V2 / `87,651 B` V1 em `1`-bus), `SCache` (`16,908 B`), `MultiSlotSCache` (`137,312 B`), `MixtureOfScarsGate` (`53,568 B`): `delta_bytes = 0` de `T=64` a `T=2048` |
| **Guardrail Anti-OOM Apple M2 16 GB** | **PASS (`<= 3.5 GiB`)** | Pico `SM1` (`T=1024`): `3.19 GiB` (`3,269.6 MiB`); pico `SM2` `R4 --mode full`: **`1.617 GiB`** (`1,655.6 MiB`); workspace temporário `<= 64 MB` |
| **R4 Aprendizado Agressivo em `mps:0`** | **PASS** | `train_probe` `loss_cap 1.6792 -> 0.6199`, `acc 0.0256 -> 0.5282` (`20.6×`); held-out `PT/EN BPB 12.73->5.98 / 13.37->6.17` (`-6.75 / -7.20 bpb`, `top1 20.9× / 22.5×`); held-out multi-hop `bpb 11.30->5.13`; `GoldenSlice P_perp_lang cos = 0.9946`; `mmap reload cos = 1.000000` |
| **R4 `PointScarFlow` Convergência 3D OT** | **PASS** | `40` passos `@torch.no_grad()` sobre `[torus, octahedron, helix]` a partir de $S^2$ de Fibonacci: `loss_ot -57.53%` (`0.2037 -> 0.0865`), `vel_cos -0.049 -> +0.932`, Chamfer L2 **`-40.77%`** (`-32.86%` pós-recozimento), `chat_vs_batch_cos = 1.000000`, `abstained_0x00=True -> geometry_3d=None` |
| **R4 Remediação `scar_native/chunkwise_wy.py`** | **PASS** | Escalonamento Sterbenz–Dekker $2^E$ (`_pow2_row_scales_2e` + `_safe_l2_norm`) em `:201` (`:152` pré-edição) e `:319` (`:270` pré-edição): `0.000e+00` diff em escala normal, finitude até `1e35`, `rel_s <= 2.5e-7`, `WATCH_OPS == []` |

---

## 1. Inventário Completo do Repositório Pós-Expurgo

*Conformidade de integridade:* Em `tests/`, foram contabilizados apenas nomes de arquivos, contagens e linhas (corpos de asserção pré-existentes não foram lidos fora de `tests/test_m_bench_r4_learning_3d.py` criado nesta rodada).

| Diretório | Arquivos Totais | `.py` | Linhas `.py` | Observações de Escopo |
|---|---:|---:|---:|---|
| `scar_field/` | 23 | 23 | 34,123 | Motor pós-Transformer/pós-backprop, `PointScarFlow`, `E8`, `Cayley`, `Bus`, `MoS`, `Telemetry`, `Evals` |
| `scar_codec/` | 11 | 7 | 9,100 | + `c_kernels.c` (1,404 L), `README.md` (124 L), `pyproject.standalone.toml` (56 L), `_scar_codec_c_v65_arm64_22c10b2ccd.dylib` (52,048 B) |
| `scar_cache/` | 9 | 9 | 6,456 | Primitivas puras `@torch.no_grad()` `O(1)`: `SCache`, `MultiSlotSCache`, `MoS`, `GoldenSlice`, `Sinkhorn`, `GhostJump`, `TritonDelta` |
| `scar_native/` | 2 | 2 | 366 | `__init__.py` (16 L) + `chunkwise_wy.py` (350 L após blindagem $2^E$ em `SM2`) |
| `mixture_of_scars/` | 1 | 1 | 9 | `__init__.py` (fachada de re-exportação canônica para `scar_cache`) |
| `scripts/` | 15 | 15 | 10,577 | Inclui `benchmark_m_bench_r3_r5_mps.py` (1,629 L) e `run_m_bench_r4_learning_3d_mps.py` (`SM2`, 1,230 L) |
| `examples/` | 1 | 1 | 103 | `04_kv_cache_replacement_demo.py` |
| **Subtotal Ativo** | **62** | **58** | **60,734** | **100% da base ativa auditada por AST** |
| `docs/` | 19 | 0 | 0 | Documentação arquitetural e relatórios (inclui este relatório `R4`) |
| `tests/` *(nomes/contagens)* | 30 | 29 | 16,838 | Inclui `tests/e2e_r1_r5/` (6 `.py`, 5,234 L + `README.md`) e `tests/test_m_bench_r4_learning_3d.py` (`SM2`, 492 L) |
| `adversarial/` | 28 | 14 | 4,549 | Artefatos e scripts adversariais preservados (`0` Gaussianas, `0` Autograd) |
| `paper_latex/` | 47 | 0 | 0 | Fontes LaTeX preservadas |
| `data/` | 20 | 0 | 0 | Datasets físicos (`public_physical_benchmarks/`) e cápsulas (`pointscar_v1_manifold_targets.*`) |

**Detalhamento por arquivo (pacotes ativos + scripts):**
- **`scar_field/` (23 `.py`, 34,123 L):** `__init__.py` (210), `anti_memorization_eval.py` (1,101), `batched_super_fleet.py` (5,929), `blind_natural_eval.py` (196), `byte_shock_simplex.py` (1,093), `cayley_geodesic.py` (1,432), `contrastive_biorth_p1.py` (283), `e8_lattice.py` (2,068), `elastic_mos.py` (2,554), `engine.py` (2,002), `geodesic_expansion.py` (1,623), `harmonic_native_learning.py` (6,116), `macro_scout_fleet.py` (1,201), `multihop_v10.py` (124), `point_scar_flow.py` (976), `proper_time_bus.py` (2,367), `riemannian_muon.py` (326), `s1_scouts.py` (462), `sovereign_v9_3_corpus.py` (736), `spectral_init_v10.py` (178), `tabula_rasa_v10_curriculum.py` (1,513), `telemetry.py` (838), `triton_kernels.py` (795).
- **`scar_codec/` (7 `.py`, 9,100 L + 4):** `__init__.py` (108), `binary_format.py` (787), `cli.py` (109), `core.py` (3,388), `nd_e8.py` (1,475), `numpy_engine.py` (2,714), `zarr_codec.py` (519).
- **`scar_cache/` (9 `.py`, 6,456 L):** `__init__.py` (88), `core.py` (2,985), `golden_slice_v4.py` (272), `mos.py` (719), `multi_slot.py` (925), `projections.py` (347), `sinkhorn_rebasin.py` (416), `speculative_ghost_jump.py` (577), `triton_delta.py` (127).
- **`scar_native/` (2 `.py`, 366 L):** `__init__.py` (16), `chunkwise_wy.py` (350).
- **`mixture_of_scars/` (1 `.py`, 9 L):** `__init__.py` (9).
- **`scripts/` (15 `.py`, 10,577 L):** `audit_scarcodec_forensic_and_scarfield_synergy.py` (306), `benchmark_m_bench_r3_r5_mps.py` (1,629), `benchmark_physics_lab_full_biorthogonal_v6_2.py` (945), `benchmark_scar_codec_biorthogonal_v6_1.py` (377), `benchmark_scar_codec_expanded_real_physics_v2_0.py` (989), `benchmark_scar_codec_modern_sota_v3_0.py` (808), `benchmark_scar_codec_physical_v4_0.py` (401), `benchmark_scar_codec_public_datasets_v1_0.py` (612), `benchmark_scar_codec_v6_3_forensic_real_data.py` (294), `benchmark_scar_codec_v6_consolidation.py` (143), `benchmark_scar_codec_zfp_fpack_minheap_v1_1.py` (472), `benchmark_scarfield_v11_2_prototypes.py` (1,513), `colab_train_scar_field_v11_harmonic_tabula_rasa.py` (780), `run_anti_memorization_eval.py` (78), `run_m_bench_r4_learning_3d_mps.py` (1,230).

---

## 2. Verificação Forense Estática & AST (`100%` dos Arquivos `.py`)

### 2.1 Auditoria Zero-Gaussian (`AGENTS.md` §5)
Varredura `ast.walk` completa sobre todos os **58** arquivos `.py` ativos (`scar_field/`, `scar_codec/`, `scar_cache/`, `scar_native/`, `mixture_of_scars/`, `scripts/`, `examples/`) e **14** arquivos `adversarial/*.py`:
- `randn`, `randn_like`, `normal_`, `standard_normal`, `erf`, `erfc`, `erfinv`, `gauss`: **`0` ocorrências** (`hits = []`).

### 2.2 Auditoria Zero-Autograd / 100% Pós-Backprop (`AGENTS.md` §2 & §6f)
Varredura `ast.walk` completa sobre todos os **58** arquivos `.py` ativos e **14** arquivos `adversarial/*.py`:
- `loss.backward()`, `.backward()`, `torch.autograd.grad`, `torch.autograd.Function`, `requires_grad=True`, `requires_grad_(True)`: **`0` ocorrências** (`hits = []`).
- Em tempo de execução (`SM2` pré-voo), `all(not p.requires_grad for p in eng.parameters()) == True` em toda a árvore `ScarFieldEngine` + `ScarFieldPointFlow3D` + `MoSGeodesicDomainBank`, e `ScarFieldEngine.assert_zero_legacy_modules()` bloqueia qualquer módulo legado (`nn.Linear`, `nn.LayerNorm`, `nn.RMSNorm`, `nn.Softmax`, etc.).

### 2.3 Classificação Exaustiva Zero-Sync & Fallback CPU (`896` Hits AST Brutos)
A inspeção estrita de `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `.synchronize()`, `.new_tensor()`, `torch.tensor()`, `bool(...)`, `.quantile()`, `.sort()` e `linalg.{svd,eigh,qr,solve,pinv,lstsq}` sobre os `57` arquivos ativos de linha de base (`SM2` antes da adição de `run_m_bench_r4_learning_3d_mps.py`) contabilizou **896 hits AST brutos** (`0` `.quantile()`, `1` `.new_tensor()` em `scar_field/geodesic_expansion.py:488` de expansão offline), todos exaustivamente classificados sem nenhuma violação ativa de hot path GPU/MPS:

| Escopo / Categoria | Hits Brutos | Evidência Verificada | Violações em Hot Path GPU/MPS? |
|---|---:|---|---|
| **`scar_codec/`** (`binary_format`, `core`, `nd_e8`, `numpy_engine`, `zarr_codec`) | `124` | Pacote CPU/NumPy/C99 SIMD e CLI de empacotamento | **0** |
| **`scripts/` & `examples/`** | `229` | Fronteiras CLI, medição de benchmarks (`_mem_stats_mb`, `_dev_sync` externo) e demo | **0** |
| **`scar_cache/`** (`multi_slot:368`, `speculative_ghost_jump`) | `19` | `1` cast `bool(use_delta_rule)` em `__init__` + `18` em decodificação interativa `GhostJumpSpeculativeEngine` (`0` hits em `core.py`, `mos.py`, `golden_slice_v4.py`, `projections.py`, `sinkhorn_rebasin.py`, `triton_delta.py`) | **0** |
| **`scar_native/`** (`chunkwise_wy.py:274`) | `1` | Cast `bool(lossless_retention)` de argumento Python | **0** |
| **`scar_field/` — 1. Init / Config `bool()`** | `94` | Casts de parâmetros em `__init__` (`0` hits em `multihop_v10`, `riemannian_muon`, `sovereign_v9_3_corpus`, `tabula_rasa_v10_curriculum`, `triton_kernels`) | **0** |
| **`scar_field/` — 2. Guardas `dev.type == "cpu"` ou `not async_mode`** | `52` | Caminhos protegidos por `device.type == "cpu"` / `not async_mode` (ex.: `cayley_geodesic.py:609,1228,1232`, `e8_lattice.py:917-923,1075`, `harmonic_native_learning.py:1336,2242,2437,2532-2539,2799,2831,3692,5201-5215`, `proper_time_bus.py:761,820,859`) | **0** em MPS/CUDA |
| **`scar_field/` — 3. Fronteiras Explícitas de Host** | `179` | `TelemetryCollector.flush_to_host`/`snapshot_dict`, `_LazyDevice*.flush_host`, `.sfield.scar`/`.scar` I/O, `eval`/`spectral_init_v10`/`geodesic_expansion` | **0** |
| **`scar_field/` — 4. Álgebra Linear GPU-Nativa, Fallbacks de Erro & `.sort()`** | `41` | `_halley_spd_inv_direct`, `_fast_skew_cayley_inv_cuda`, Jacobi-SVD, `_mps_safe_svd`/`_mps_safe_qr`, fallback `except RuntimeError:` (erro 31 Metal), `.sort()` nativo | **0** em execução finita normal MPS |
| **`scar_field/` — 5. Caminhos Não-Treino Divulgados** | `177` | (a) Decodificação interativa byte-a-byte `step_byte_raw_scores`/`step_byte_interactive`/`generate_reply` (`engine.py:1069-1559`); (b) rodadas de fusão de frotas (`macro_scout_fleet.py`, `batched_super_fleet.py:4894-5914`); (c) `s1_scouts.py` apenas se `sync_telemetry=True`; (d) `MoSGeodesicDomainBank.invert_bank` fallback LM CPU para `k_eff > 1` (`elastic_mos.py:1416-2320`) | **Divulgados** fora do hot path de treino (`WATCH_OPS == []` no treino/forward) |

---

## 3. Matriz Completa dos 14 Componentes Canônicos (`AGENTS.md` §4.2) e Sinergia Cruzada

| # | Componente Canônico (§4.2) | Arquivos, Classes & Funções Principais | Sinergia Cruzada Verificada | Status & Ressalvas Honestas |
|---:|---|---|---|---|
| **1** | **Cristal `Gosset E8` (`1.000 bpw` Conway–Sloane + `0x00` + `H_8`), `D4`, `GF(8)` MUB & `FWHT-64`** | `scar_codec/nd_e8.py`, `scar_codec/core.py`, `scar_codec/c_kernels.c`, `scar_field/e8_lattice.py`, `scar_field/triton_kernels.py` | Mesma LUT `[256, 8]` (`D8_PAIR_LUT + SPINOR + H_8`) compartilhada bit-a-bit entre `C99`, `NumPy`, `MPS` (`conway_sloane_e8_cuda_fast`, `1.000000` paridade `uint8` `14.54×` vs matmul) e `PointScarFlow` | **Ativo & Unificado.** |
| **2** | **Cicatrizes Atômicas Ternárias $C^1$ sem `STE` & Vernier Voronoi Zero-Shadow** | `scar_field/e8_lattice.py`, `scar_field/harmonic_native_learning.py` (`UnifiedVoronoiVernierE8Updater`, `Block64KalmanE8Updater`, `SphericalPoleGeodesicUpdater`), `scar_field/riemannian_muon.py` | Todas as camadas `E8SphericalLinear` em `ScarFieldEngine`, `BatchedScarFieldSuperEngine` e `ScarFieldPointFlow3D` treinam em `@torch.no_grad()` sem shadow weights `FP32` | **Ativo.** Alias `quantize_ternary_ste` (`e8_lattice.py:729`) mantido por compatibilidade delegando diretamente para `quantize_ternary_pure` (`0` STE). |
| **3** | **Splitting $2^E$ de Sterbenz–Dekker, Bitpacks `uint64`, Máscaras Zero-Bleed & Containers `mmap` + `CRC32`** | `scar_codec/{core,binary_format,zarr_codec}.py`, `scar_field/e8_lattice.py`, `scar_field/engine.py`, `scar_field/point_scar_flow.py`, `scar_native/chunkwise_wy.py` | `2^E` ativo em `scar_cache`, `scar_field` e agora `scar_native/chunkwise_wy.py`; `.sfield.scar` e `.scar` validados com `CRC32` tamper rejection e `mmap reload cos = 1.000000` | **Ativo & Blindado (`SM2`).** |
| **4** | **Fluxo Simplético Reversível `Cayley–Woodbury` ($\mathcal{O}(1)$ Ativações) & Expansão Isométrica** | `scar_field/cayley_geodesic.py`, `scar_field/harmonic_native_learning.py`, `scar_field/geodesic_expansion.py`, `scar_field/multihop_v10.py` | Acoplado em `flow_percept`, `flow`, `extra_flows`, `cycle_mixers`, `BatchedScarFieldSuperEngine` e `ScarFieldPointFlow3D`; expansão `64->128` preserva `scores_cos = 0.999765`, `h_world_cos = 1.000000` | **Ativo.** `BipartiteSphericalCapMixer` é modo alternativo (`enable_spherical_cap_mixer=True`). |
| **5** | **Tempo Próprio Relativístico, `Intuição` (`S1`) + `Juiz`, Escalonamento `S1->S2` & `Gate G0`** | `scar_field/proper_time_bus.py`, `scar_field/byte_shock_simplex.py`, `scar_field/s1_scouts.py`, `scar_field/engine.py` | Relógio próprio modula chaves do barramento e passo de Cayley; `Gate G0=0.35` acelera em `-13.95%` no estruturado mantendo `-0.69%` na alta entropia (`R3 E2`) | **Ativo.** |
| **6** | **Percepção Livre de Tokenizador (`ByteShockFrontEnd`) & Coalescência `F2`** | `scar_field/byte_shock_simplex.py`, `scar_field/triton_kernels.py` | `ByteShockFrontEnd.forward` vetorizado (`0` loops por token) alimenta `flow_percept`, `ChannelSelectiveKalmanScarBus` e `TelemetryCollector` (`f2_break_rate`) | **Ativo.** |
| **7** | **Calota Esférica `Tsallis-1.5` (`Entmax-1.5`), Abstenção `0x00` & Geometria Contrastiva `P1`** | `scar_field/byte_shock_simplex.py`, `scar_field/contrastive_biorth_p1.py`, `scar_field/point_scar_flow.py` | `tsallis15_spherical_cap_probs` rege o decodificador de bytes, memória em anel, `.uscar`, `MoS` e ressonância 3D polo-ponto (`M=16 <-> N=1024`) | **Ativo.** |
| **8** | **`SCache` $\mathcal{O}(1)$ ($\Delta\text{bytes}=0$), Surpresa, Ring, `Chunkwise WY` & Fusão Grassmanniana** | `scar_cache/{core,multi_slot,projections,triton_delta}.py`, `scar_native/chunkwise_wy.py`, `scar_field/proper_time_bus.py`, `scar_field/harmonic_native_learning.py` | `KalmanBusState`, `SCache`, `MultiSlotSCache` e `MixtureOfScarsGate` mantêm `delta_bytes == 0` (`T=64..2048`); `chunkwise_wy_widrow_hoff_forward` (`11.39×–13.61×`) e `chunkwise_wy_channel_selective_scan` (`111k tok/s`) validados | **Ativo.** `scar_native/chunkwise_wy.py` é kernel irmão testado em paralelo ao `proper_time_bus.py`; `triton_delta.py` usa kernel Triton em CUDA e fallback PyTorch vetorizado em MPS/CPU. |
| **9** | **Roda Dupla Biortogonal Multi-Bucket, Projetor Oblíquo de Behrens–Scharf & Subespaço Nulo `V1`** | `scar_codec/core.py`, `scar_codec/numpy_engine.py`, `scar_field/proper_time_bus.py`, `scar_field/harmonic_native_learning.py` | `ChannelSelectiveKalmanScarBus` instancia `BiorthogonalObliqueProjector` de `scar_codec/core.py` e persiste `oblique::*` em `.sfield.scar`; `V1` (`consolidate_continual_domain_`) consolidado entre Phase 0 e Foundation | **Ativo & Cross-Package.** |
| **10** | **`Tri-Compass` (`Delta-Origin`) & `GoldenSlice` (`P_perp_lang` / `ProcrustesLanguageNullspace`)** | `scar_cache/golden_slice_v4.py`, `scar_field/proper_time_bus.py`, `scar_field/engine.py` | `ScarFieldHarmonicNativeTrainer` calibra `ProcrustesLanguageNullspace` sobre todos os buses e projeta `h_origin` para chat 3D (`0.999998`–`1.000000` EN/PT) e quads held-out (`0.994624`) | **Ativo & Cross-Package.** |
| **11** | **Batedores de Fronteira (`System1CorpusScoutFleet`, `Ghost-Jump`, Anti-Loop Repulsivo)** | `scar_field/s1_scouts.py`, `scar_cache/speculative_ghost_jump.py`, `scar_field/engine.py` | `System1CorpusScoutFleet` (`record_curriculum=False`, `sync_telemetry=False`) adiciona apenas `+1.11%` ao passo (`R3 U3`) e eleva `epistemic_gain = 1.0526` no `R4` | **Ativo.** Syncs interativos divulgados apenas em `step_byte_interactive`/`GhostJumpSpeculativeEngine.generate`. |
| **12** | **Frotas de Especialistas, Fusão Geodésica Livre de Conflito & `Sinkhorn Re-Basin`** | `scar_field/macro_scout_fleet.py`, `scar_field/batched_super_fleet.py`, `scar_cache/sinkhorn_rebasin.py` | Frotas importam `project_sinkhorn_bijection` de `scar_cache` para realinhamento pré-fusão tangente | **Ativo.** Reduções `.tolist()`/`.item()` restritas às fronteiras de merge de rodada. |
| **13** | **`Mixture of Scars (MoS)`, Cartuchos `.uscar` & `MoSGeodesicDomainBank`** | `scar_cache/mos.py`, `scar_field/elastic_mos.py`, `scar_field/proper_time_bus.py`, `scar_field/engine.py` | 4 especialistas (`prose, reasoning, code, epistemic`) e cartuchos `.uscar` (`mint_zero_sgd_rrr` + apagamento `0x00`) acoplados ao `TelemetryCollector` e `.sfield.scar` | **Ativo com limitação divulgada:** `invert_bank` `top_k=1` (bissecção 26 passos) custa `9.54×` (`113.83 s/passo` em `bsz=16`); `top_k=2` estoura command buffer Metal em `bsz=16, T=192` e roda em `bsz <= 4`. |
| **14** | **Fluxo Retificado 3D Pós-Transformer (`PointScarFlow`) & Gêmeos Multi-Backend** | `scar_field/point_scar_flow.py`, `scar_field/engine.py`, `scar_codec/{c_kernels.c,numpy_engine.py}`, `scar_field/triton_kernels.py` | `ScarFieldPointFlow3D` acoplado ao `ScarFieldEngine` (`S_world`/`P_perp_lang`), treinado via `learn_step_no_grad` (`-57.53%` OT, `-40.77%` Chamfer L2) e persistido em `.sfield.scar` e `.scar` | **Ativo & Integrado (`SM2`).** |

---

## 4. Verificação Empírica `R4`: Aprendizado Agressivo em `mps:0` (`ScarField` `@torch.no_grad()`)

Executado integralmente em `mps:0` via `scripts/run_m_bench_r4_learning_3d_mps.py --mode full` (`/tmp/m_bench_r4_learning_3d_mps.json`, `seed=20261126`, `D=128`, `num_macro_cycles=2`, `bsz=8`, `T=192`, `UVV(4,0) -> V1/GoldenSlice[:8]/Behrens-Scharf/.uscar -> UVV(8,16) [40 passos] -> MoS(top_k=1) [4 passos, bsz=4, T=128] -> PointScarFlow [40 passos] -> anneal_to_crystal_only_(1.0) -> .sfield.scar mmap reload`):

### 4.1 Pré-Voo, Orçamento e Integridade
- **Anti-Contaminação & Corpus:** `2,000` funções Python reais colhidas via AST; `assert_zero_eval_contamination(500)` retornou `0` vazamentos nominais, `0` vazamentos de código, `0` espelhamentos estruturais (`99.8%` prompts únicos; `wikimedia_langs_loaded=0` offline -> streams A–D + Python).
- **Inicialização Espectral Tabula-Rasa:** `form_vs_world_subspace_spectral_cos = 4e-6`, `18` operadores `E8` cicatrizados, `max_offdiag_world_pole_cos = 0.8281`.
- **`SCache` $\mathcal{O}(1)$ & Memória:** `123,558 B` rigorosamente constante de `T=64` até `T=2048` (`delta_bytes == 0`) tanto na inicialização quanto após reload `mmap`; pico `driver_allocated_memory()` = **`1.617 GiB`** (`1,655.625 MiB <= 3.5 GiB`); `cur_peak = 65.283 MiB`.
- **`WATCH_OPS` & `TelemetryCollector`:** `WATCH_OPS = []` em `foundation_uvv816`, `mos_topk1`, `pointflow_learn`, `pointflow_sample`, `pointflow_chat`; `TelemetryCollector(mode="strided_async", stride=8)` gravou `14` quadros (`dropped_overflow = 0`, `max_h_world_norm_err = 2.4e-7`, `max_h_form_norm_err = 2.4e-7`, `5` registros com `point_flow_loss`/`vel_cos`).

### 4.2 Evolução do Aprendizado e Avaliação Pós-Recozimento (`mmap` Reloaded)

| Métrica Objetiva (`mps:0`, `D=128, cycles=2`) | Baseline Não-Treinado (Step 0) | Pós-Treino + `anneal_to_crystal_only_` + `mmap` Reload | Ganho / Verificação |
|---|---:|---:|---|
| **`train_probe` (`loss_cap` / `bpb_strict_1e3`)** | `1.679165` / `11.3941` | **`0.619869` / `2.6046`** | **`-63.1%`** perda / **`-8.79 bpb`** |
| **`train_probe` (`next_byte_acc` / `out_of_cap_miss`)** | `0.0256` / `0.4718` | **`0.5282` / `0.0154`** | **`20.6×`** acurácia / `-0.456` miss |
| **`HELDOUT_OPEN_PROSE_PT` (`bpb_strict_1e3`)** | `12.7309` | **`5.9835`** | **`-6.7474 bpb`** (`tsallis_fy 1.660 -> 1.077`) |
| **`HELDOUT_OPEN_PROSE_PT` (`top1` / `top5` / `miss`)** | `0.0085` / `0.2119` / `0.5565` | **`0.1780` / `0.4915` / `0.1243`** | **`20.9×`** top-1 / `-0.4322` miss |
| **`HELDOUT_OPEN_PROSE_EN` (`bpb_strict_1e3`)** | `13.3707` | **`6.1749`** | **`-7.1958 bpb`** (`tsallis_fy 1.678 -> 1.099`) |
| **`HELDOUT_OPEN_PROSE_EN` (`top1` / `top5` / `miss`)** | `0.0060` / `0.1737` / `0.5898` | **`0.1347` / `0.4551` / `0.1377`** | **`22.5×`** top-1 / `-0.4521` miss |
| **Dedução Multi-Hop Held-Out (`seed=9999001`, span)** | `1.554962` (`11.2970 bpb`, `2.54%`) | **`0.971241` (`5.1267 bpb`, `25.55%`)** | **`-6.1703 bpb`** / **`10.1×`** top-1 |
| **Preferência Target vs Distrator (16 multi-hop)** | `1.0000` (`exp_fy = 1.5540`) | `1.0000` (`exp_fy = 0.9698`) | Margem positiva em `16/16` tarefas |
| **`GoldenSlice` Held-Out (`PARALLEL_QUADS[8:]`)** | `raw=0.874054`, `P_perp=0.874054` | `raw=0.984200`, **`P_perp=0.994624`** | **`+0.1206`** vs step 0 (`+0.0104` lift) |
| **Fidelidade `anneal_to_crystal_only_` & `mmap`** | — | `pre/post = 0.993281`, **`mmap cos = 1.000000`** | `.sfield.scar = 1,531,840 B`, `CRC32` tamper rejeitado |
| **Paridade Causal CPU (`audit_step_vs_sequence_parity`)** | — | `overall = 0.999995`, **`128+ = 0.999990`** | `biorth_write_density = 5.45% <= 12%` |

- **Trajetória de Treino por Estágio:** Phase-0 (`16` passos, `59.07 s`): `1.6125 -> 0.9660`; Foundation `UVV(8,16)` (`40` passos, `319.99 s`): `1.0430 -> 0.6536` (mínimo `0.5426` no passo 24); `MoS top_k=1` (`4` passos `bsz=4, T=128`, `106.73 s`): `0.6499 -> 0.6372`; `bpw` físico = `26.59` (plástico) -> `17.68` (pós-recozimento).
- **Transparência sobre Decodificação Livre Multi-Byte (`cpu_anti_memorization` & `cpu_blind_natural`):** Após apenas `60` passos de treino em orçamento local M2 (vs `9,700` passos Colab), `evaluate_anti_memorization_intelligence(quick_mode=True)` e `evaluate_blind_natural_generalization` registram `0` falhas de splicing (`multi_source_splice_failures = 0`), paridade causal `0.999990`, mas `0.0` em geração autorregressiva gulosa de `120–260` bytes (repetições de caracteres curtos na decodificação discreta multi-token), enquanto todas as métricas contínuas/probabilísticas de predição, raciocínio multi-hop e invariância cross-lingual demonstram convergência forte e reprodutível.

---

## 5. Verificação Empírica `R4`: `PointScarFlow` 3D OT & Chamfer (`ScarFieldPointFlow3D` em `mps:0`)

Condicionado ao vivo sobre vetores latentes `S_world` / `GoldenSlice P_perp_lang` (`_extract_chat_z_world_batch`) do `ScarFieldEngine` treinado para 3 primitivas determinísticas `[torus, octahedron, helix]` (`[3, 1024, 4]`, partindo de $S^2$ de Fibonacci com `0` Gaussianas, `40` passos de `learn_step_no_grad` em `32.25 s`, `WATCH_OPS = []` em `learn`, `sample` e `synthesize_chat_3d_geometry`):

- **Convergência de Transporte Ótimo (OT Velocity):** `loss_ot` cai **`-57.53%`** (`0.203715` no passo `0` -> `0.140729` [9] -> `0.112977` [19] -> `0.096653` [29] -> **`0.086521`** [39]); alinhamento de velocidade `vel_cos` sobe de **`-0.048680` para `+0.931857`**.
- **Convergência Chamfer L2 Bidirecional:**
  - Esfera inicial $X_0$: `[0.259969, 0.295955, 0.221829]` (média `0.259251`)
  - Não-treinado (`sample` inicial): `[0.251239, 0.280075, 0.222809]` (média `0.251374`)
  - Pós-40 passos `learn_step_no_grad`: `[0.159333, 0.150911, 0.136433]` (**média `0.148892`**, **`-40.77%`** vs init)
  - Pós-`anneal_to_crystal_only_(1.0)` + `mmap` reload: `[0.179514, 0.174955, 0.151846]` (**média `0.168772`**, **`-32.86%`** vs init; `pointflow_post_anneal_vs_mmap_cos = 1.000000`, `.scar = 121,576 B`)
- **Acoplamento Chat Ao Vivo & Abstenção `0x00`:**
  - `chat_vs_batch_cos = 1.000000` (`synthesize_chat_3d_geometry` vs `point_flow_3d.sample`)
  - `crosslingual_en_pt_3d_cos = 1.000000` (`PARALLEL_CALIBRATION_QUADS[0]` EN vs PT via `GoldenSlice P_perp_lang`)
  - `generate_reply(..., require_world_support=True, generate_3d_geometry=True)`: em prompt in-cone retorna `abstained_0x00 = False` e tensor `[1, 1024, 4]` 100% finito; em prompt OOC (`vacuum_kappa=0.99`) retorna `abstained_0x00 = True` e **`geometry_3d = None`**.

---

## 6. Revisão Científica em Pares, Remediação `chunkwise_wy.py` & Verificação Pós-Edição (`AGENTS.md` §6)

### 6.1 Endurecimento `2^E` em `scar_native/chunkwise_wy.py`
Durante a auditoria numérica de extremos IEEE-754 herdada de `SM1`, identificou-se que `sequential_widrow_hoff_reference` (`:152` -> `:201`) e `chunkwise_wy_widrow_hoff_forward` (`:270` -> `:319`) calculavam `.norm(dim=-1)` sem pré-escalonamento, causando overflow para `+inf` a partir de `|v| >= 1e20` (enquanto `r_wy`, `w_wy` e `bus_wy` permaneciam finitos até `1e35`). Foi aplicada correção mínima autônoma (`_pow2_row_scales_2e` + `_safe_l2_norm` com clamp pós-`eta_b` para `fmax`) em `scar_native/chunkwise_wy.py`:
- Diferença em escala normal vs `.norm(dim=-1)`: **`0.000e+00`**;
- Finitude total em `1e-25`, `1.0`, `1e20` e `1e35` em `cpu` e `mps:0` (`rel_s <= 2.499e-7`);
- `WATCH_OPS = []` preservado.

### 6.2 Execuções Reais de Verificação em `mps:0` (Pós-Edição de Código)

| Comando Verificado (sob `/tmp/scar_mps_gpu.lock` & `PYTORCH_ENABLE_MPS_FALLBACK=0`) | Resultado | Escopo & Duração |
|---|---|---|
| `.venv/bin/python scripts/run_m_bench_r4_learning_3d_mps.py --mode full` | **Exit `0`** | `964.25 s`, `drv = 1.617 GiB`, `WATCH_OPS = []`, `/tmp/m_bench_r4_learning_3d_mps.json` |
| `.venv/bin/python -m pytest -v tests/test_m_bench_r4_learning_3d.py` | **`3 passed`** | `280.35 s` (`test_r4_aggressive_mps_learning_lifecycle`, `test_pointflow_3d_ot_chamfer_convergence_and_chat_coupling`, `test_chunkwise_wy_2e_norm_hardening`) |
| `.venv/bin/python -m pytest -v tests/test_m_bench_r3_r5.py tests/test_m_purge_r3_fixes.py` | **`13 passed`** | `577.65 s` (`R3/R5` + regressões `GhostJump`/`delta_rule 1e20`/`VectorizedMacroScoutFleet`) |
| `diff -u ~/.gemini/config/rules/AGENTS.md ./AGENTS.md` | **Exit `0`** | Paridade byte-a-byte (`0` bytes de diferença) |
| `ast.walk` + `py_compile` sobre 100% dos `.py` ativos (`58` arquivos) | **Exit `0`** | `0` Gaussianas, `0` Autograd, `0` erros de sintaxe |

Referências cruzadas dos benchmarks completos e telemetria visual: `docs/M_BENCH_R3_MPS_BENCHMARKS_REPORT.md` e `docs/R5_LEARNING_VISUALIZATION_PLAN.md` (§6).

---

## 7. Limitações Transparentes, Riscos Abertos & Handoff para `M_final_e2e`

1. **`MoSGeodesicDomainBank.invert_bank` (`scar_field/elastic_mos.py`):** Conforme medido em `R3 E5`, `top_k=1` (bissecção de 26 passos × 4 especialistas) acrescenta `9.54×` de latência em `bsz=16, T=192` (`113.83 s/passo`), e `top_k=2` estoura o pool de encoders da Metal (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) em `bsz=16, T=192` (operando limpo em `bsz <= 4`). Em `R4`, o banco `MoS(top_k=1)` foi escopado para estágio dedicado (`bsz=4, T=128`) antes do recozimento. Futuras evoluções devem substituir a bissecção/LM de 16 passos por inversa fechada `2×2` e filtragem de linhas já convergidas sem inserir `torch.mps.synchronize()`.
2. **Syncs em Caminhos Não-Treino (Fora dos Hot Paths):** `step_byte_interactive` / `generate_reply` (`scar_field/engine.py`), `GhostJumpSpeculativeEngine.generate` (`scar_cache/speculative_ghost_jump.py`) e reduções de rodada em `macro_scout_fleet.py` / `batched_super_fleet.py` mantêm `.item()`/`.tolist()`, não afetando `step_batch_`, `forward_sequence`, `PointScarFlow` nem `TelemetryCollector.record_step_`.
3. **Barreira de Coerência D2H (`post_step_first_d2h_ms` vs `warm_flush_ms`):** Na Metal, o primeiro `.cpu()` imediato pós-passo drena páginas GPU (`23–387 ms`), enquanto o custo intrínseco do anel de `132 KiB` em regime (`warm_flush_ms`) é **`0.242–0.266 ms`**.
4. **Handoff para `M_final_e2e`:** O diretório `tests/e2e_r1_r5/` (`6` `.py`, `5,234` linhas) aguarda atualização e validação integral Tiers 1–5 no próximo milestone `M_final_e2e`, já podendo incorporar integralmente `scar_native/chunkwise_wy.py` (`2^E`), `scripts/run_m_bench_r4_learning_3d_mps.py` e `tests/test_m_bench_r4_learning_3d.py`.
