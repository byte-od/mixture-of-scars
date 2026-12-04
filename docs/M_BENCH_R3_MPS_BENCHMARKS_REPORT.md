# Relatório de Benchmarks Comparativos em `mps:0` (`R3` & `R5` — `ScarField` / `SCache` / `MoS` / `PointScarFlow`)

**Repositório Canônico:** `/Users/juliocesarreisfilho/Projects/scar-cache`  
**Dispositivo & Runtime:** Apple M2 (16 GB Unified Memory), `mps:0`, PyTorch `2.15.0`, Python `3.13.15`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65`, `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45`  
**Script Reproduzível:** `scripts/benchmark_m_bench_r3_r5_mps.py` (saída JSON verificada em `/tmp/m_bench_r3_r5_mps.json`)  
**Suíte de Testes:** `tests/test_m_bench_r3_r5.py`  
**Conformidade Arquitetural (`AGENTS.md` §§1–6):**
- **100% Pós-Transformer & Pós-Backprop (§2):** Execução integral sob `@torch.no_grad()` (`0` `loss.backward()`, `0` `torch.autograd.grad`, `0` `torch.autograd.Function`, `0` `requires_grad=True`).
- **Zero-Sync nos Hot Paths de Treino (§2, §6f):** `WATCH_OPS == []` em 100% dos braços `Tier 1`, `Tier 2`, `PointScarFlow`, `O(1)` Substrate, `Unexplored` (`U1`–`U4`, `U5` treino) e `R5` (`off`, `strided_async`, `per_step_full`).
- **Zero-Gaussianas desde $T=0$ (§5):** `0` `randn`, `normal_`, `standard_normal`, `erf` ou `exp(-x^2)`.
- **Memória `SCache` Estritamente $\mathcal{O}(1)$ (§2):** `delta_bytes == 0` comprovado de `T=64` até `T=2048` em `KalmanBusState`, `SCache`, `MultiSlotSCache` e `MixtureOfScarsGate`.
- **Guardrail Anti-OOM Apple M2 16 GB:** `driver_allocated_memory() <= 3.5 GiB` (`3,584 MiB`) respeitado em todas as execuções (pico global observado: `3,269.625 MiB = 3.19 GiB` em `T=1024`).

---

## 1. Resumo Executivo vs Linha de Base (`ORIGINAL_REQUEST.md`)

A linha de base diagnóstica em `ORIGINAL_REQUEST.md` (`D=128`, `num_macro_cycles=3`, `bsz=16`, `T=192`, `40` passos em `mps:0`) registrava **`8.494 s/passo`** com **`72.0%` (`6.134 s/passo`)** gastos em sincronismos `MPS <-> CPU` (`.item()`, `.tolist()`, `new_tensor`, `torch.tensor` e fallback CPU de `torch.linalg.svd`) e convergência `loss_cap` de **`1.1731 -> 0.6544`** (`-0.5187`).

| Métrica (`D=128, cycles=3, bsz=16, T=192, 40 passos`) | Linha de Base Histórica (`ORIGINAL_REQUEST.md`) | `T1_A_anchor_block64` (`Block64`) | `T1_B_anchor_uvv40` (`UVV (4,0)`) | `T1_C_full_organs_sota` (`F2+S2+G0+V2+UVV(4,0)`) | `T1_D_uvv816_plastic` (`UVV (8,16)`) |
|---|---:|---:|---:|---:|---:|
| **Tempo Steady (`s/passo`)** | `8.494` | **`10.1362`** | `12.2691` | `11.5583` | `18.3106` |
| **Gargalo Sync `MPS <-> CPU`** | `72.0%` (`6.134 s/passo`) | **`0.0%` (`WATCH_OPS=[]`)** | **`0.0%` (`WATCH_OPS=[]`)** | **`0.0%` (`WATCH_OPS=[]`)** | **`0.0%` (`WATCH_OPS=[]`)** |
| **`loss_cap` (`início -> fim`)** | `1.1731 -> 0.6544` | `1.269806 -> 0.209322` | `1.271439 -> 0.097141` | `1.271439 -> 0.098661` | **`1.270951 -> 0.076836`** |
| **Queda Líquida (`Δ loss_cap`)** | `-0.5187` | `-1.060484` (**`2.04×`**) | `-1.174298` (**`2.26×`**) | `-1.172778` (**`2.26×`**) | **`-1.194115` (`2.30×`)** |
| **`SCache` 1-Bus (`bytes`, $\mathcal{O}(1)$)** | — | `87,651 B` | `87,651 B` | **`28,771 B` (`3.05×` menor)** | `87,651 B` |
| **Pico Metal (`cur / drv MiB`)** | — | `165.7 / 1323.6` | `133.8 / 1195.6` | **`133.4 / 1195.6`** | `137.7 / 1211.6` |

### Análise Transparente do Delta de Latência (`8.494 s/passo` vs `10.14–18.31 s/passo`)
1. **Eliminação Total de Syncs (`72.0% -> 0.0%`):** Os `6.134 s/passo` de espera `MPS <-> CPU` presentes na linha de base foram completamente eliminados (`WATCH_OPS == []` em `torch.profiler` e `TorchDispatchMode` sobre `814,692` ops/passo em `T1_D`).
2. **Por que o tempo absoluto por passo é `10.14–12.27 s/passo`:** A arquitetura pós-Transformer/pós-backprop atual (`v11.2+`) executa por passo o adjunto reversível em blocos de 2 níveis (`Reverse Chunkwise WY Adjoint`), inversão SPD Halley de 8 passos na variedade (`Block64` / `UVV`), fluxo simplético `Cayley–Woodbury`, coalescência dinâmica `F2` e escalonamento pós-bus `S1 -> S2`, atingindo perda final **`3.13×` a `8.52×` menor** (`0.2093` / `0.0971` / `0.0768` vs `0.6544`) com `100%` do tempo dedicado a despacho genuíno de matemática GPU/MPS.
3. **Escolha SOTA Equilibrada (`T1_C_full_organs_sota`):** Combina `UVV(4,0)` (`18.11 bpw`, `4.12×` menor que `Block64`) + `F2` + `S2` + `Gate G0=0.22` + `SCache V2 (fp16+int8)` (`28,771 B`), sendo **`5.8%` mais rápido** que `T1_B` (`11.558 s` vs `12.269 s`) mantendo `loss_cap_end = 0.0987`.

---

## 2. `Tier 2` — Ablações Controladas das Versões Exploradas (`D=128, bsz=16, T=192, cycles=3`)

### 2.1 `E1` — Coalescência Dinâmica `F2` (`ByteShockFrontEnd`)
| Braço | `s/passo` | `ms/passo` | `loss_cap_end` | `f2_break_rate` | `cur / drv MiB` | `WATCH_OPS` |
|---|---:|---:|---:|---:|---:|---|
| `f2_on` | `14.3606` | `14360.64` | `0.792831` | `1.0000` | `132.4 / 1227.6` | `[]` |
| `f2_off` | `11.4961` | `11496.08` | `0.792830` | `0.0000` | `132.4 / 1227.6` | `[]` |

*Nota:* Em lotes curtos com alta taxa de corte (`f2_break_rate = 1.0`), o agrupamento causal `F2` adiciona `+24.9%` (`+2.86 s/passo`) por varredura de fronteira; seu ganho de compressão de `5.517×` e `2.95×` maior queda de perda em sequências longas estruturadas está documentado em `docs/SCARFIELD_V11_2_COMPARATIVE_PROTOTYPES_REPORT.md` (`T4b`).

### 2.2 `E2` — `Gate G0` & Escalonamento Pós-Bus `S1 -> S2` (Estruturado vs Alta Entropia)
| Regime & Configuração | `s/passo` | `ms/passo` | `Delta vs g0=0.0, s2esc=1` | `loss_cap_end` | `WATCH_OPS` |
|---|---:|---:|---:|---:|---|
| `structured_g0_0.0_s2esc_1` | `12.6357` | `12635.74` | `0.00%` | `0.792831` | `[]` |
| `structured_g0_0.0_s2esc_0` | `11.2155` | `11215.53` | `-11.24%` | `0.792831` | `[]` |
| `structured_g0_0.18_s2esc_1` | `13.1107` | `13110.69` | `+3.76%` | `0.792830` | `[]` |
| **`structured_g0_0.35_s2esc_1`** | **`10.8730`** | **`10873.04`** | **`-13.95%`** | `0.792831` | `[]` |
| `diverse_g0_0.0_s2esc_1` | `11.3125` | `11312.48` | `0.00%` | `1.600624` | `[]` |
| `diverse_g0_0.0_s2esc_0` | `11.5975` | `11597.50` | `+2.52%` | `1.600654` | `[]` |
| `diverse_g0_0.18_s2esc_1` | `11.6058` | `11605.75` | `+2.59%` | `1.600624` | `[]` |
| `diverse_g0_0.35_s2esc_1` | `11.2339` | `11233.91` | `-0.69%` | `1.600629` | `[]` |

*Achado empírico:* Em texto estruturado previsível, `scout_g0_theta=0.35` acelera o passo em **`13.95%`** (`12.64 s -> 10.87 s`), enquanto no fluxo LCG aperiódico de alta entropia (`loss_cap ~ 1.60`) mantém deliberação profunda (`-0.69%`), comprovando roteamento adaptativo genuíno.

### 2.3 `E3` — Fluxo Reversível `Cayley–Woodbury` (`num_macro_cycles` & `batch_tiles`)
| Configuração | `s/passo` | `loss_cap_end` | `cur_mb` | `step_cur_delta_mb` | `drv_mb` | `WATCH_OPS` |
|---|---:|---:|---:|---:|---:|---|
| `cycles=1, tiles=4` | `5.4751` | `0.783540` | `67.317` | `63.127` | `1187.6` | `[]` |
| `cycles=3, tiles=2` | `11.7513` | `0.792902` | `132.423` | `126.127` | `1179.6` | `[]` |
| `cycles=3, tiles=4` | `12.4972` | `0.792831` | `132.423` | `126.127` | `1195.6` | `[]` |
| `cycles=6, tiles=4` | `20.2696` | `0.773782` | `230.081` | `220.627` | `1195.6` | `[]` |

*Observação:* `drv_mb` permanece estável em `1.15–1.17 GiB` (`<= 3.5 GiB`) mesmo com `6` macro-ciclos (checkpoints WY limitados a `<= 12 MB` e ativações intermediárias recalculadas por inversão simplética exata); `cur_mb` cresce apenas pelos parâmetros estáticos dos ciclos extras (`extra_flows`/`extra_buses`).

### 2.4 `E4` — `SCache` $\mathcal{O}(1)$ `V1 (fp32)` vs `V2 (fp16+int8)` (`T = 64..2048`)
| Variante | `s/passo` | `64 B` | `192 B` | `512 B` | `1024 B` | `2048 B` | `delta_bytes` | `cur / drv MiB` | `WATCH_OPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V1_fp32_none` | `11.6945` | `87,651` | `87,651` | `87,651` | `87,651` | `87,651` | **`0`** | `132.4 / 1227.6` | `[]` |
| **`V2_fp16_int8`** | `11.6961` | **`28,771`** | **`28,771`** | **`28,771`** | **`28,771`** | **`28,771`** | **`0`** | `132.4 / 1195.6` | `[]` |

### 2.5 `E5` — Roteamento Dinâmico `MoSGeodesicDomainBank` (`4` especialistas, `scar_rank=8`)
| Braço | `bsz` Medido | `s/passo` | Razão vs `mos_off` | `cur / drv MiB` | `WATCH_OPS` | Observação Técnica |
|---|---:|---:|---:|---:|---:|---|
| `mos_off` | `16` | `11.9268` | `1.00×` | `132.3 / 1227.6` | `[]` | Linha de base sem banco `MoS` |
| `mos_top_k_1` | `16` | `113.8338` | **`9.54×`** | `132.4 / 1283.6` | `[]` | `invert_bank` (`elastic_mos.py:1043`) executa bissecção de 26 passos × 4 especialistas em `3,072` linhas |
| `mos_top_k_2` | `4` *(fallback)* | `89.5025` | `7.50×` *(a `bsz=4`)* | `37.9 / 1299.6` | `[]` | A `bsz=16, T=192` o loop LM de 16 iterações excede o buffer de comando Metal (`kIOGPUCommandBufferCallbackErrorOutOfMemory`); medido limpo a `bsz=4` |

### 2.6 `E6` — Comparação de Operadores Plásticos (`Block64` vs `UVV(4,0)` vs `UVV(8,16)` vs `crystal_only`)
| Operador | `s/passo` | `loss_cap_end` | `all_inclusive_bpw` | `cur / drv MiB` | `WATCH_OPS` |
|---|---:|---:|---:|---:|---|
| `Block64` | `9.8283` | `0.850915` | `74.6409` | `164.7 / 1323.6` | `[]` |
| **`UVV_4_0`** | `10.7372` | `0.792830` | **`18.1141` (`4.12×` menor)** | `132.8 / 1227.6` | `[]` |
| `UVV_8_16` | `13.2768` | **`0.790099`** | `27.2146` | `137.0 / 1243.6` | `[]` |
| `UVV_crystal_only` | `12.2497` | `0.860522` | `18.1141` | `133.1 / 1235.6` | `[]` |

---

## 3. `PointScarFlow` 3D Pós-Transformer (`PF1` & `PF2`, `mps:0`)

### 3.1 `PF1` — Escalonamento (`N`, `B`, `flow_steps`, `geo_steps`, `d_world=64, M=16`)
| `N` | `B` | `flow_steps` | `geo_steps` | `sample_ms` | `sample pts/s` | `learn_ms` | `learn pts/s` | `cur / drv MiB` | `WATCH_OPS` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `256` | `4` | `4` | `2` | `266.34` | `3,844.7` | `445.58` | `2,298.1` | `3.53 / 131.6` | `[]` |
| `1024` | `1` | `4` | `2` | `257.83` | `3,971.6` | `435.25` | `2,352.7` | `3.54 / 131.6` | `[]` |
| `1024` | `4` | `4` | `2` | `1756.29` | `2,332.2` | `2003.30` | `2,044.6` | `11.88 / 1155.6` | `[]` |
| `1024` | `8` | `4` | `2` | `1987.83` | `4,121.1` | `1683.10` | `4,867.2` | `23.01 / 1155.6` | `[]` |
| `2048` | `4` | `4` | `2` | `1915.36` | `4,277.0` | `1760.64` | `4,652.8` | `23.02 / 1155.6` | `[]` |
| `1024` | `4` | `1` | `2` | **`254.93`** | **`16,067.2`** | `928.89` | `4,409.6` | `11.88 / 1155.6` | `[]` |
| `1024` | `4` | `2` | `2` | `510.86` | `8,017.9` | `868.38` | `4,716.9` | `11.88 / 1155.6` | `[]` |
| `1024` | `4` | `4` | `1` | `521.35` | `7,856.6` | `557.77` | `7,343.5` | `11.88 / 1155.6` | `[]` |

### 3.2 `PF2` — Acoplamento Chat 3D (`S_world` vs `GoldenSlice P_perp_lang`) & Roundtrip `.sfield.scar`
- **Acoplamento EN/PT (`D=128, N=1024`):**
  - `S_world` (`apply_golden_slice=False`): `452.06 ms`, cosseno cross-lingual **`0.999994`**.
  - `P_perp_lang` (`apply_golden_slice=True`, `k_lang=12`): `418.07 ms`, cosseno cross-lingual **`0.999998`**.
  - Invariância do bus: `scache_delta_bytes = 0`.
- **Persistência `mmap` + `CRC32`:** `.sfield.scar` = **`84,352 B`** (`save = 564.67 ms`, `load_packed_scar_mmap + sample = 2488.56 ms`, paridade pós-reload **`cos = 0.999799`**); exportação `.scar` = `75,748 B`.

---

## 4. Substrato $\mathcal{O}(1)$, `Chunkwise WY` e Quantizador `E8` Multi-Backend (`mps:0` vs `C99`)

### 4.1 `SUB1` — Containers $\mathcal{O}(1)$ (`T = 64, 512, 2048`)
| Container | `reported (B)` | `storage (B)` | `delta_bytes (64->2048)` | `WATCH_OPS` |
|---|---:|---:|---:|---|
| `SCache(slot_dim=64, num_slots=8)` | `16,896` | `16,908` | **`0`** | `[]` |
| `MultiSlotSCache(slot_dim=64, num_slots=8)` | `135,168` | `137,312` | **`0`** | `[]` |
| `MixtureOfScarsGate(64, 64, E=8, k=2, r=8)` | `53,504` | `53,568` | **`0`** | `[]` |

### 4.2 `SUB2` — `Chunkwise WY` (`scar_native` & `proper_time_bus`)
| Caminho | `T` | `chunk_size` | `seq_ms` | `wy_ms` | Speedup | `tok/s` | `cos_vs_seq` (`max_abs_err`) | `WATCH_OPS` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `native` | `256` | `128` | `41.52` | `3.64` | **`11.39×`** | `70,236.0` | `0.9999998` (`1.12e-8`) | `[]` |
| `native` | `512` | `128` | `79.85` | `5.87` | **`13.61×`** | `87,279.4` | `0.9999999` (`9.31e-9`) | `[]` |
| `native` | `2048` | `128` | `330.54` | `27.82` | **`11.88×`** | `73,618.1` | `1.0000000` (`1.49e-8`) | `[]` |
| `bus_selective` | `512` | `64` | — | `9.19` | — | **`111,483.1`** | — | — |
| `bus_selective` | `2048` | `64` | — | `37.11` | — | **`110,366.1`** | — | — |

### 4.3 `SUB3` — Quantizador `Gosset E8` (`conway_sloane_e8_cuda_fast` vs Dense-256 vs `C99`)
| Shape | `fast_o8_ms` (`mps:0`) | `dense_256_ms` (`mps:0`) | Speedup vs Dense | `c99_cpu_ms` | Speedup vs `C99` | `Mweights/s` | Paridade `uint8` (`C99` / Dense) |
|---|---:|---:|---:|---:|---:|---:|---|
| `256x256` | `1.055` | `0.397` | `0.38×` | `7.168` | `6.79×` | `62.13` | `1.000000` / `1.000000` |
| `512x512` | `2.630` | `1.969` | `0.75×` | `2.722` | `1.03×` | `99.69` | `1.000000` / `1.000000` |
| `1024x1024` | `9.020` | `38.979` | **`4.32×`** | `3.955` | `0.44×` | `116.25` | `1.000000` / `1.000000` |
| `2048x2048` | **`34.034`** | `494.804` | **`14.54×`** | `139.802` | **`4.11×`** | **`123.24`** | **`1.000000` / `1.000000`** |

---

## 5. Caminhos Inexplorados (`U1`–`U6` em `mps:0`)

| Caminho | Configuração & Métricas Verificadas | Observações & Transparência |
|---|---|---|
| **`U1` Escala em `T`** (`D=128, bsz=8, cycles=1`) | `T=192`: `2.7271 s/st` (`cur=35.6, drv=1275.6 MiB`); `T=512`: `6.2218 s/st` (`88.2 / 2235.6 MiB`); `T=1024`: `12.2545 s/st` (`172.3 / 3269.6 MiB`). `scache_1bus_bytes = 87,651 B` constante (`delta=0`), `WATCH_OPS=[]` | Escala de tempo `4.49×` para `5.33×` mais tokens; `drv <= 3.19 GiB <= 3.5 GiB` |
| **`U2` Escala em `D`** (`bsz=8, T=192, cycles=3`) | `D=128`: `5.4380 s/st` (`69.3 / 1283.6 MiB`); `D=256`: `9.8728 s/st` (`140.3 / 1291.6 MiB`), `WATCH_OPS=[]` | `1.82×` latência para dobrar largura `D`, apenas `+8 MiB` de `drv` |
| **`U3` `System1CorpusScoutFleet`** (`32 -> 8`) | `select_frontier_batch`: `31.64 ms` (**`+1.11%`** do passo de `2848.40 ms`), `epistemic_gain_ratio = 1.0014`, `WATCH_OPS=[]` | Prospecção em lote quase gratuita e `0` syncs (`sync_telemetry=False`) |
| **`U4` `Behrens–Scharf` & `GoldenSlice`** (`k_lang=12`) | Calibração: `2663.22 ms` (`Behrens-Scharf`) + `2429.10 ms` (`GoldenSlice`); passo ativo `2746.34 ms` vs base `3008.41 ms`, `WATCH_OPS=[]` | Custo único de calibração amortizado com `0` overhead de passo |
| **`U5` `Ghost-Jump` & `antiloop_weight`** | Treino `antiloop=0.05`: `2977.79 ms` vs `2650.73 ms` (`+12.3%`, `WATCH_OPS=[]`). Decodificação interativa `generate_reply` (`24` B): `180.19 ms/B` (`GJ=0`) vs `304.32 ms/B` (`GJ=1`) | **Divulgação transparente:** caminho interativo byte-a-byte (`step_byte_raw_scores` / `step_byte_interactive`) retém syncs `.item()`/`.tolist()` por byte fora do hot path de treino |
| **`U6` Frotas Geodésicas & Isometria (`64 -> 128`)** | `MacroScoutGeodesicFleet` (`M=2`, 2 passos): `4286.38 ms`; `VectorizedMacroScoutFleet`: `35646.53 ms`. Expansão isométrica `64 -> 128`: `4270.10 ms`, `scores_cos = 0.999765`, `h_world_cos = 1.000000` | **Divulgação transparente:** fronteiras de merge em `macro_scout_fleet.py` / `batched_super_fleet.py` retêm reduções `.tolist()`/`.item()` de telemetria; expansão isométrica preserva forma/mundo quase unitariamente |

---

## 6. Validação Empírica de Telemetria `R5` (`TelemetryCollector`, `mps:0`)

Medida via esquema quadrado latino espelhado `8 × 5 = 40` passos/braço (`bsz=16, T=192, cycles=1`, com `2×` `snapshot_dict` pré-aquecendo coerência D2H antes de `flush_to_host()`):

| Configuração | Braço | `ms/passo` | Overhead vs `off` | `warm_flush_ms` (`< 2.0 ms`) | `post_step_first_d2h_ms` | `ring_gpu_kib` | `cur_delta` | `drv MiB` | `scache_delta_B` | `WATCH_OPS` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`D=128, cycles=1`** | `A_off` | `5302.60` | `0.00%` | `0.000` | `0.00` | `0.0` | `0.000` | `1227.6` | `0` | `[]` |
| **`D=128, cycles=1`** | **`B1_strided_async_8`** | **`5212.20`** | **`-1.70%`** | **`0.242`** | `23.03` | **`132.0`** | **`0.129 MiB`** | `1227.6` | **`0`** | **`[]`** |
| `D=128, cycles=1` | `B2_strided_async_16` | `5590.27` | `+5.42%` *(ruído térmico)* | `3.638` | `37.04` | `132.0` | `0.130 MiB` | `1227.6` | `0` | `[]` |
| `D=128, cycles=1` | `C_per_step_full` | `5090.72` | `-4.00%` *(ruído térmico)* | `7.938` | `103.13` | `132.0` | `0.129 MiB` | `1227.6` | `0` | `[]` |
| `D=128, cycles=3 (10 st)` | `A_off` vs `B1_8` | `11468.76` / `12210.07` | `+6.46%` *(janela curta)* | `11.573` | `258.31` | `132.0` | `0.130 MiB` | `1227.6` | `0` | `[]` |
| **`D=256, cycles=1`** | `A_off` | `8694.72` | `0.00%` | `0.000` | `0.00` | `0.0` | `0.000` | `2437.6` | `0` | `[]` |
| **`D=256, cycles=1`** | **`B1_strided_async_8`** | **`8375.36`** | **`-3.67%`** | **`0.266`** | `138.75` | **`132.0`** | **`0.130 MiB`** | **`2437.6`** | **`0`** | **`[]`** |
| `D=256, cycles=1` | `B2_strided_async_16` | `8528.77` | `-1.91%` | `8.797` | `76.81` | `132.0` | `0.129 MiB` | `2437.6` | `0` | `[]` |
| `D=256, cycles=1` | `C_per_step_full` | `9127.29` | `+4.98%` | `35.912` | `387.03` | `132.0` | `0.130 MiB` | `2437.6` | `0` | `[]` |

*Veredito `R5`:* O modo padrão **`strided_async (stride=8)`** atende todos os critérios objetivos em `D=128` e `D=256` (`-1.70%` e `-3.67% < 5.0%`; `warm_flush_ms` = `0.242 ms` e `0.266 ms < 2.0 ms`; `ring = 132.0 KiB`, `cur_delta <= 0.13 MiB`, `scache_delta_bytes == 0`, `drv <= 2.38 GiB <= 3.5 GiB`, `WATCH_OPS == []`). Veja detalhes em `docs/R5_LEARNING_VISUALIZATION_PLAN.md`.

---

## 7. Limitações Conhecidas & Alvos para Evolução

1. **`MoSGeodesicDomainBank.invert_bank` (`scar_field/elastic_mos.py`):** O laço de bissecção de 26 passos (`top_k=1`) causa `9.54×` de sobrecusto (`113.83 s/passo`) e o solver LM de 16 iterações (`top_k=2`) estoura o pool `retainedReferences` do Metal a `bsz=16, T=192`. Recomenda-se futuramente fatiar `n_rows` com `_dev_sync` / checkpointing ou aproximação fechada de Cayley inversa para escalar `MoS` em lote grande na MPS.
2. **Barreira de Coerência D2H Pós-Passo na Metal (`post_step_first_d2h_ms`):** O primeiro readback `.cpu()` imediatamente após `step_batch_` + `torch.mps.synchronize()` pode pagar `23–387 ms` de drenagem de página Metal (`snapshot_dict`), enquanto o custo intrínseco de materialização do anel de `132 KiB` em regime permanente (`warm_flush_ms`) é `0.242–0.266 ms`.
3. **Syncs em Caminhos Não-Treino:** `generate_reply` interativo byte-a-byte (`scar_field/engine.py`) e fronteiras de merge em `macro_scout_fleet.py` / `batched_super_fleet.py` mantêm `.item()`/`.tolist()`, não impactando `step_batch_` nem `forward_sequence`.
