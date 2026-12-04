# Relatório Comparativo de Protótipos Pós-Transformer — `ScarField v11.2.0` (`T1`–`T4`)

**Repositório Canônico:** `/Users/juliocesarreisfilho/Projects/scar-cache`  
**Comando Reproduzível:**  
```bash
/Users/juliocesarreisfilho/Projects/scar-cache/.venv/bin/python scripts/benchmark_scarfield_v11_2_prototypes.py --mode full --device cpu
```
**Conformidade Arquitetural (`AGENTS.md` §§1–6):** Zero Fachadas (§1), `SCache` estritamente O(1) ($\mathcal{O}(1)$) em $T$ (§2), status WGSL transparente (§3), validação empírica do Operador Cicatriz e matriz completa dos 14 Componentes Proprietários (§4), `0` primitivas Gaussianas desde $T = 0$ (§5), verificação independente CPU/PyTorch/C99/MPS (§6).

---

## 1. Resumo Executivo e Alternativas Vencedoras (`T1`–`T4`)

| Trade-off | Alternativa Vencedora | Alternativas Descartadas | Impacto Mensurado vs Baseline | Locais Integrados |
|---|---|---|---|---|
| **T1** — Plasticidade Sub-Voronoi & Flush | **`a_direct_subvoronoi`** (`forward_mode="subvoronoi_vernier"`, `flush_mode="hard_zero"`) | `baseline_q1` (`crystal_only`+`hard_zero`), `b1` (`rank_preserving_residual`), `b2` (`progressive_decay`), `c_hybrid` | `0.0` cegueira em `(4,0)`; salto de flush reduzido em **`96.0%`** (`0.3747 -> 0.0149`, `cos=0.999991`); retenção de posto **`1.0005`** vs `0.2256`; menor `loss_cap` (**`0.2681`** vs `0.3342`); maior vazão (`1.49` vs `1.16 steps/s`) | `scar_field/harmonic_native_learning.py`, `scar_field/e8_lattice.py`, `scar_field/engine.py`, `scar_field/macro_scout_fleet.py` |
| **T2** — Orçamento `SCache` O(1) ($\mathcal{O}(1)$) vs Capacidade | **`V1_v11_4bus_fp32`** *(padrão paridade exata M5)* + **`V2_v11_4bus_fp16_int8`** (`2.42x` compacto, `556.01 KiB`) + `V4`/`V6` (`13.67 KiB <= 34.8 KB`) | `V3` (`336 KiB` `fp32`), `V5` (`90.82 KiB` compactado) | **`delta_bytes == 0`** em `T ∈ {64, 512, 2048}` (`B=1`); `V1` mantém `seq_vs_step_cos = 1.000000` (`max_diff < 5e-4` em Frontier `S1=2`), enquanto `V2` reduz RAM em **`2.42x`** (`1,376,268 B -> 569,356 B`) com recall `1.0000` e `1,559.6 B/s` (`T=2048`) | `scar_field/engine.py`, `scar_field/proper_time_bus.py`, `scar_field/batched_super_fleet.py` |
| **T3** — Arbitragem `bus_ctx` vs Abstenção `0x00` | **`world_gated`** (`kap=0.05`, `sat=0.35`, `world_alive * w_coh * max(0, cos_b_max)`) | `legacy_max` (`0%` abstenção com `h_world=0`), `world_only` (`0%` recall episódico moderado e `0.0` grad em `gbus`), `oblique_consensus` (`43.75%` abstenção sob ruído espúrio) | **`1.0000`** em todas as 4 métricas (`h_world==0`, ruído espúrio, recall episódico moderado, mundo forte) em `D=64` e `D=256`; gradiente `gbus` não-nulo (`0.009068` em `D=64`); diff `SuperEngine == 0.0`, mirror WGSL `0.0` (incl. `1e20` & `±FLT_MAX`); `eff_vac_kappa == 0.265625` unificado nas 3 perdas | `scar_field/byte_shock_simplex.py`, `scar_field/engine.py`, `scar_field/harmonic_native_learning.py`, `scar_field/batched_super_fleet.py`, `scar_field/webgpu/scar_field_v9.wgsl` |
| **T4** — Operador Cicatriz & 6 Alavancas `§4.2` | **Operador Cicatriz ativo** (`scar_strength` + `gamma_scar`) + **`enable_f2_coalescence=True`** e todas as **6 alavancas `§4.2` ativas** | Controle sem cicatrizes (`scar_strength=0, gamma_scar=0`), `F2=False`, `Sinkhorn=False` | Operador cicatriz reduz `loss_cap_end` (`0.4709 -> 0.4588 / 0.4623`) com **`94.13%`** de esparsidade de horizonte; `F2=True` melhora `loss_cap_delta` em **`2.95x`** (`-0.0413` vs `-0.0140`) com **`5.517x`** compressão de pulsos, paridade `T>=128` **`0.999904`** e **`0` divergências `is_break`** em `b"abcd"*64` (`T=256`, `max_diff=2.831e-6`, `chunk128=4.768e-7`) | `scar_field/engine.py`, `scar_field/byte_shock_simplex.py`, `scar_field/proper_time_bus.py`, `scar_field/macro_scout_fleet.py`, `scar_field/e8_lattice.py` |

---

## 2. Protocolo Experimental e Garantias Zero-Gaussianas (`AGENTS.md` §5)

1. **Zero Gaussianas Estrito:** Nenhuma função ou variável aleatória Gaussiana (`randn`, `normal_`, `standard_normal`, `erf`, `exp(-x^2)`) existe no script `scripts/benchmark_scarfield_v11_2_prototypes.py` ou nos módulos `scar_field/`, `scar_codec/`, `scar_cache/` e `scar_native/`. Todos os tensores de entrada, sondas e bases ortonormais utilizam quadros harmônicos determinísticos (`build_harmonic_unit_frame`), sinais Rademacher/Walsh–Hadamard (`fwht64_rademacher`) e sequências UTF-8 modulares reproduzíveis.
2. **Clonagem Idêntica e Controle Isolado:** Em `T1` e `T3-B`, todos os braços partem exatamente do mesmo `master` clonado via `clone_scarfield_engine_fast`. Em `T4a`, o controle `no_scars_base_only` mantém exatamente a mesma arquitetura e dimensões (`num_scars=16, base_rank=4`), zerando exclusivamente os ganhos dos operadores cicatriz (`scar_strength = 0`, `scar_rank = 0 / gamma_scar = 0`).
3. **Execução Pós-Integração:** Toda a telemetria apresentada nas Seções 3–6 foi coletada **após** as integrações finais no repositório (`--mode full --device cpu`), garantindo correspondência exata com o código comprometido.

---

## 3. Protótipo `T1` — Choque de Colapso de Posto no Flush e Cegueira Sub-Voronoi `(4,0)`

### 3.1 Correções Pré-Benchmark Executadas (`T1` & Notas M3 #1 / #3)
- **`UnifiedVoronoiVernierE8Updater` (`scar_field/harmonic_native_learning.py`):** Adicionada a propriedade `_uses_subvoronoi_forward` (`forward_mode == "subvoronoi_vernier" or (forward_mode == "hybrid" and fast_scar_rank == 0)`), aplicada em `_wrapped_forward`, `_wrapped_fwd_cached`, `_wrapped_acc_bwd`, `flush_fast_plasticity_`, `set_plasticity_gear_` (projeção residual em `0 -> new_r > 0`) e no ramo `if do_heal:` de `step_local_` (que antes ignorava `flush_mode`).
- **Nota M3 #1 (`mmap -> UVV=True`):** Em `_crystallize_initial_layer_state_` (`layer._frozen_packed is not None`), substituído `res_rot0 = zeros` por transformação em fatias (`tile_rows * batch_tiles`) via `fwht64_rademacher` de `S_tern` para `vor_u8_or_i8` inicializado em `0x88` (`4-bit`) / `0` (`8-bit`), com `0` alocação `[O, I]`.
- **Nota M3 #3 (`macro_scout_fleet.py` + `e8_lattice.py:2012`):** `e8_lattice.py:2012` atualizado para `upd.flush_fast_plasticity_(final_export=True)`; `clone_scarfield_engine_fast` preserva `tau_base` sob `_frozen_packed`; `broadcast_master_to_scouts` e `merge_scouts_into_master` (`L690/L715`) filtram `valid_pairs` para parâmetros presentes sob `weight_sphere=None`.

### 3.2 Telemetria Comparativa dos 5 Braços (`T1`, `D=64`, 12 passos `(4,0)` + upshift + 18 passos `(8,16)`)

| Braço (`forward_mode`, `flush_mode`) | Cegueira `(4,0)` | Salto Flush `max_abs` (`cos`) | Retenção Posto Roy–Vetterli (`antes -> depois`) | Alinhamento Residual `cos` (`antes -> depois`) | `loss_cap` (`início -> fim`) | Vazão (`steps/s`) | Export `cos` / `3x mmap` |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_q1` (`crystal_only`, `hard_zero`) | `0.0000` *(heal@5)* | `0.374685` (`0.992571`) | `0.2256` (`17.71 -> 3.99`) | `0.2050 -> 0.1640` | `1.6511 -> 0.3342` (`-1.3169`) | `1.16` | `0.999432` / `True` |
| **`a_direct_subvoronoi`** (`subvoronoi_vernier`, `hard_zero`) | **`0.0000`** | **`0.014902` (`0.999991`)** | **`1.0005` (`181.63 -> 181.73`)** | **`0.9998 -> 0.9997`** | **`1.6553 -> 0.2681` (`-1.3872`)** | **`1.49`** | `0.981910` / `True` |
| `b1_rank_preserving_flush` (`crystal_only`, `rank_preserving_residual`) | `0.0000` *(heal@5)* | `0.604882` (`0.983890`) | `1.0005` (`19.87 -> 19.88`) | `0.5253 -> 0.6064` | `1.6511 -> 0.3336` (`-1.3175`) | `1.16` | `1.000000` / `True` |
| `b2_progressive_decay_flush` (`crystal_only`, `progressive_decay`) | `0.0000` *(heal@5)* | `0.599376` (`0.987116`) | `0.9941` (`19.43 -> 19.32`) | `0.4013 -> 0.4719` | `1.6511 -> 0.3282` (`-1.3229`) | `1.17` | `1.000000` / `True` |
| `c_hybrid` (`hybrid`, `rank_preserving_residual`) | `0.0000` | `0.664980` (`0.983037`) | `1.0003` (`19.87 -> 19.88`) | `0.5249 -> 0.6039` | `1.6553 -> 0.3233` (`-1.3320`) | `1.17` | `0.982140` / `True` |

- **Sonda M3 #1 (`mmap -> UVV=True`):** `scores_cos_4bit = 0.999914`, `scores_cos_8bit = 0.999999`, `s_tern_vs_w_vor_cos_8bit = 0.999564`, `gamma_after_heal = 0.052764` (`passed = True`).
- **Sonda M3 #3 (`MacroScoutGeodesicFleet` com `weight_sphere=None`):** `total_fleet_steps = 4`, zero `KeyError` (`passed = True`).
- **Guarda `base_rank=0` (`O == 0`):** `UnifiedVoronoiVernierE8Updater.step_local_` (e `Block64KalmanE8Updater.step_local_`) protegem `O == 0 or I == 0` antes de `reshape(-1, O)`.
- **Justificativa da Escolha Vencedora:** `a_direct_subvoronoi` elimina completamente a cegueira sub-Voronoi em `(4,0)` (`phase0_subvoronoi_score_delta_rms = 0.031606`), reduz o salto de flush em **`96.0%`** (`0.014902` vs `0.374685`), preserva posto completo de plasticidade (`181.73` vs colapso para `3.99` no baseline), atinge alinhamento residual quase unitário (`0.9997`), menor `loss_cap_end` (`0.2681`) e maior vazão (`1.49 steps/s`). O delta na exportação final (`export_score_cos = 0.981910`) reflete exclusivamente a projeção intencional de posto completo (`181.73`) para o container estático `1.000 bpw` + cicatrizes `2-bit` (`scar_rank=4`) ao concluir o treinamento.

---

## 4. Protótipo `T2` — `SCache` Estritamente O(1) ($\mathcal{O}(1)$) vs Capacidade Associativa (`T ∈ {64, 512, 2048}`, `B=1`)

- **Correções Aplicadas:** Cast de `state.repulsive_ring` em `scar_field/engine.py` (`to(ww.dtype)`) e `scar_field/proper_time_bus.py` (`to(h_world_cand.dtype)`), alinhamento de `recent_wave_buf_len` em `BatchedKalmanScarBus.init_single_state` (`scar_field/batched_super_fleet.py`), e registro causal constante `f2_patch_age` (`[B] int32`, `+4 B` por bus) em `KalmanBusState`.

| Variante (`B=1`) | Buses | Bytes Totais (`KiB`) | Razão vs V1 | `delta_bytes` (`T=64/512/2048`) | Recall (`T=2048`) (`cos`) | Vazão `T=2048` (`B/s`) | `seq_vs_step_cos` | `generate_reply` `fp16+int8` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`V1_v11_4bus_fp32`** *(Padrão Paridade Exata M5)* | **4** | **`1,376,268` (`1,344.01`)** | **`1.00x`** | **`0 / 0 / 0`** | **`1.0000` (`1.0000`)** | **`1,550.4`** | **`1.000000`** | **`True`** |
| **`V2_v11_4bus_fp16_int8`** *(Compacto `2.42x`)* | 4 | `569,356` (`556.01`) | `2.42x` | `0 / 0 / 0` | `1.0000` (`1.0000`) | `1,559.6` | `0.999901` | `True` |
| `V3_v11_1bus_fp32` | 1 | `344,067` (`336.00`) | `4.00x` | `0 / 0 / 0` | `1.0000` (`1.0000`) | `2,366.5` | `1.000000` | `True` |
| `V4_v11_1bus_fp16_int8` *(Vencedor 1-Bus)* | 1 | `142,339` (`139.00`) | `9.67x` | `0 / 0 / 0` | `1.0000` (`1.0000`) | `2,075.9` | `0.999901` | `True` |
| `V5_compact_1bus_fp16_int8` | 1 | `92,995` (`90.82`) | `14.80x` | `0 / 0 / 0` | `1.0000` (`1.0000`) | `2,383.2` | `0.999901` | `True` |
| `V6_l1_d64_1bus_fp16_int8` (`<= 34.8 KB`) | 1 | `14,003` (`13.67`) | `98.28x` | `0 / 0 / 0` | `1.0000` (`1.0000`) | `2,529.4` | `0.999876` | `True` |

- **Prova Estrita O(1) (`AGENTS.md` §2):** Todas as 6 variantes apresentam crescimento de exatamente **`0 B`** de `T=64` até `T=2048`. Em M5, **`V1_v11_4bus_fp32`** (`scache_state_dtype="float32"`, `scache_w_fast_quant_mode="none"`) foi adotado como padrão em `ScarFieldConfig` para garantir paridade estrita `< 5e-4` (`cos = 1.000000`) em `step_pulse` vs `forward_sequence` sob engrenagem Frontier `S1=2`, mantendo **`V2_v11_4bus_fp16_int8`** (`2.42x` menor pegada, `569,356 B`) e **`V6`** (`13.67 KiB <= 34.8 KB`) selecionáveis por configuração.

---

## 5. Protótipo `T3` — Arbitragem `bus_ctx` vs Abstenção `0x00`, `loss_vac -> gbus`, `D=64/256` e Paridade WGSL

### 5.1 Suíte T3-A (Sondas Controladas em `D=64` & `D=256`, `eff_vac_kappa = 0.265625`, `N=32`)

| Política | `D=64` `h_world=0` `0x00` | `D=64` Ruído Espúrio `0x00` | `D=64` Recall Moderado | `D=256` `h_world=0` `0x00` | `D=256` Ruído Espúrio `0x00` | `D=256` Recall Moderado | Diff `SuperEngine` | Diff WGSL Mirror |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `legacy_max` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0` | `0.0` |
| `world_only` | `1.0000` | `1.0000` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0` | `0.0` |
| **`world_gated`** *(Vencedor)* | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.0`** | **`0.0`** |
| `oblique_consensus` | `1.0000` | `0.4375` | `1.0000` | `1.0000` | `0.4375` | `1.0000` | `0.0` | `0.0` |

*(Todas as políticas obtiveram `1.0000` em `answerable_world_nonabstain_acc`, `extreme_scale_finite_ok=True` em `1e20`, `(1e20, 1e20)`, `1e-25`, `±FLT_MAX * unit`, e `full(±FLT_MAX)` com `confidence`/`max_world_cosine` finitos em `SphericalCapSimplexHead`, `SuperEngine` e mirror WGSL, e `decide_vs_wgsl_match=True`.)*

### 5.2 Suíte T3-B (`step_batch_` Episódico + `OOC` por 15 passos) & Nota M3 #2
- **`D=64`:** `world_only` apresenta `gbus_vac_grad_norm_mean = 0.0` (sem sinal para `gbus`); `legacy_max` falha no teste pós-treino `h_world == 0 -> 0x00` (`False`); `world_gated` entrega `gbus_vac_grad_norm_mean = 0.009068`, `ooc_max_w_cos`: `0.455 -> 0.3157`, `max_w_sens = 3.2745` (derivada $C^1$ limitada, sem singularidade $c_w^{-1/2}$) e `post_train_h_world_zero_0x00 = True`.
- **`D=256`:** `world_gated` mantém `gbus_vac_grad_norm_mean = 0.001072`, `max_w_sens = 2.8953`, e `post_train_h_world_zero_0x00 = True` (contra `False` no `legacy_max`).
- **Nota M3 #2 Integrada nas 3 Rotas de Perda:** `eff_vac_train_target(0.05)` (`0.215625` para `D=64` e `D=256` quando `vacuum_kappa=0.18`; `0.0` quando `vacuum_kappa<=0.0`) unificado em `SphericalCapSimplexHead`, `ScarFieldEngine.compute_loss` (com broadcast `[B]`/`[B, T-1]`/`[B, T]`), `ScarFieldHarmonicNativeTrainer.step_batch_`, e `BatchedScarFieldSuperEngine.compute_loss_batched` (com `_safe_l2_norm` $2^E$ em `_compute_head_scores_and_vac` e sincronização de `vac_bus_*` em `broadcast_master_to_bank`).

---

## 6. Protótipo `T4` — Validação Empírica do Operador Cicatriz (`T4a`) e 6 Alavancas `§4.2` (`T4b`)

### 6.1 `T4a` — Ablação Controlada do Operador Cicatriz (`D=64`, 24 passos `crystal_only`, arquitetura idêntica)

| Braço | `loss_cap_start` | `loss_cap_end` | `loss_cap_delta` | `next_byte_acc` | Esparsidade Horizonte | Desvio Norma Max (`||h||_2 - 1`) | `bpw` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_scars_base_only` (`scar_strength=0, gamma_scar=0`) | `1.6498` | `0.4709` | `-1.1789` | `0.7778` | `0.9617` | `2.38e-7` | `19.676` |
| `symplectic_scars_only` (`scar_strength` ativo) | `1.6497` | **`0.4588`** | **`-1.1909`** | **`0.7917`** | `0.9407` | `2.38e-7` | `19.676` |
| **`full_scar_operator`** (`scar_strength` + `gamma_scar` 2-bit) | `1.6524` | `0.4623` | `-1.1901` | `0.7778` | **`0.9413`** | `2.38e-7` | `19.750` |

**Conclusão Empírica (`T4a`):** A ativação do operador cicatriz reduz `loss_cap_end` (`0.4709 -> 0.4588 / 0.4623`, ganho líquido de `-0.0121 / -0.0086` na convergência em 24 passos) ativando apenas **`5.87%`** das cicatrizes por token (`94.13%` de esparsidade real de horizonte), mantendo isometria esférica exata (`2.38e-7`) a um custo marginal de apenas `+0.074 bpw`.

### 6.2 `T4b` — Ablações Controladas das 6 Alavancas Desconectadas de `AGENTS.md` §4.2

| Alavanca `§4.2` | Controle (`OFF`) | Ativo (`ON`) | Ganho / Paridade Mensurada | Decisão M4/M5 |
|---|---|---|---|---|
| **1. `F2` Coalescência** (`enable_f2_coalescence` + `coalesce_byte_stream`) | `loss_cap`: `0.1784 -> 0.1644` (`-0.0140`), `T>=128 cos = 0.999417`, `b"abcd"*64`: `0` `is_break` mismatches (`max_diff=2.98e-6`, `chunk128_diff=4.768e-7`) | `loss_cap`: `0.1837 -> 0.1424` (**`-0.0413`**), `T>=128 cos = 0.999904`, compressão **`5.517x`**, `b"abcd"*64` `T=256`: **`0` `is_break` mismatches** (`step_diff=2.831e-6`, `chunk128_diff=4.768e-7` sob `fp32 SCache`) | **`2.95x`** maior queda de perda com paridade causal `T>=128` **`0.999904`** e **`0` deriva >64B** via `f2_patch_age` | **Promovido para `True`** em `ScarFieldConfig` e roteado em `ByteShockFrontEnd.forward` |
| **2. Escalonamento Pós-Bus `S1 -> S2`** (`enable_post_bus_s2_escalation`) | `s2_frac = 0.5000`, `mean_eff_surprise = 0.3720` | `s2_frac = 1.0000`, `mean_eff_surprise = 0.8673` | Escalonamento adaptativo por margem epistêmica ativo em `100%` dos tokens incertos | **Mantido padrão `True`** |
| **3. `Tri-Compass` (`Delta-Origin`) + `GoldenSlice` (`P_perp_lang`)** | Alinhamento cross-lingual bruto `cos = 0.6418` | `GoldenSlice` `cos = 0.9996`; reset `0x02` `origin_cos = 0.1895` | **`+0.3579`** de invariância cross-lingual e desacoplamento real de turno | **Ativo** (`calibrate_golden_slice_nullspace` sob demanda) |
| **4. Projetor Oblíquo Behrens–Scharf** (`BiorthogonalObliqueProjector`) | Recall sob interferência oblíqua `cos = 0.4779` | Recall com projetor oblíquo **`cos = 0.6480`** | **`+0.1700`** de ganho direto de recall sob jammer correlacionado | **Ativo** via `calibrate_behrens_scharf_oblique_` |
| **5. `Sinkhorn Re-Basin` + Frotas `weight_sphere=None`** | `0` permutações, erro corda pós-permutação `0.56611` | **`6`** permutações, ganho afinidade **`+1.488567`**, erro corda **`0.0000`**, `weight_sphere=None` | Recuperação exata de simetria entre batedores sem peso sombra | **Ativo padrão** (`enable_sinkhorn_rebasin=True` + fix M3 #3) |
| **6. Sterbenz–Dekker $2^E$ + C99 `scar_conway_sloane_e8_encode_f32`** | Referência PyTorch CPU | Erro homogeneidade `1e-7`: **`1.293e-7`**; erro norma `1e20`: **`5.96e-8`**; match C99: **`1.000000`**, speedup **`5.89x`** | Paridade exata bit-a-bit em E8 CPU com aceleração SIMD C99 | **Ativo padrão** no substrato E8 |

---

## 7. Matriz Completa dos 14 Componentes Proprietários (`AGENTS.md` §4.2 #1–#14)

| # | Componente Proprietário (`AGENTS.md` §4.2) | Arquivos & Símbolos Canônicos | Status no `ScarField v11.2.0` | Evidência / Justificativa Técnica |
|---|---|---|---|---|
| **1** | Cristal `Gosset E8` (`1.000 bpw` + `0x00` + `H_8`), `D4 VQ4`, `GF(8)` MUB & `FWHT-64` | `scar_codec/nd_e8.py`, `scar_codec/c_kernels.c` (`scar_conway_sloane_e8_encode_f32`), `scar_field/e8_lattice.py` (`E8SphericalLinear`, `fwht64_rademacher`, `_get_gf8_bent_mub_blocks64`), `scar_cache/vq4_scar_mos.py` | **Ativo Padrão** (`E8`+`GF(8)`+`FWHT-64` em `ScarField`; `D4 VQ4` atende LLM externo em `scar_cache`) | Match C99 **`1.000000`** e **`5.89x`** speedup em `T4b`; `E8` atinge ótimo de Viazovska (`1.000 bpw`), dispensando `D4` no `ScarField`. |
| **2** | Cicatrizes Ternárias $C^1$ sem `STE`, Vernier Zero-Shadow & `ASVD`/`d_eq` | `scar_field/e8_lattice.py` (`rational_c1_ternary_riemannian_pullback`), `scar_field/harmonic_native_learning.py` (`UnifiedVoronoiVernierE8Updater`), `scar_cache/sub2bit_mos.py`, `scar_cache/calibration.py` | **Ativo Padrão** (`C^1` + `UVV` `subvoronoi_vernier`; `d_eq` dispensado por Kashin `FWHT-64` desde $T=0$) | `T1` valida `subvoronoi_vernier` (`flush_max=0.014902`, `eff_rank_ret=1.0005`); rotação `FWHT-64` + esfera unitária elimina outliers de ativação, dispensando `ASVD/d_eq`. |
| **3** | Splitting Sterbenz–Dekker ($2^E$), Bitpacks `uint64`, Máscaras Zero-Bleed & Containers `mmap`+`CRC32` | `scar_codec/core.py`, `scar_codec/binary_format.py` (`ScarFieldMmapContainer`), `scar_codec/zarr_codec.py`, `scar_field/e8_lattice.py` (`_pow2_row_scales_2e`), `scar_field/engine.py` | **Ativo Padrão** ($2^E$ + `.sfield.scar` `mmap`+`CRC32`; Zarr v3 / máscaras costeiras em `scar_codec`) | `T4b` comprova `1.293e-7` (`1e-7`) e `5.96e-8` (`1e20`); `T1` comprova **`3x mmap` idêntico bit-a-bit**. |
| **4** | Fluxo Geodésico Simplético Reversível Cayley–Woodbury & Expansão Isométrica (`Edge -> Core`) | `scar_field/cayley_geodesic.py` (`cayley_woodbury_step`, `HorizonCulledSymplecticGenerator`, `ReversibleSymplecticCayleyFlow`), `scar_field/geodesic_expansion.py` (`expand_scarfield_geodesic_isometry`), `scar_field/harmonic_native_learning.py` (`ReversibleBlockCayleyHarmonicMixer`) | **Ativo Padrão** | `T4a` valida o operador cicatriz dentro de `HorizonCulledSymplecticGenerator` (`loss_cap_end` `0.4709 -> 0.4588 / 0.4623`, desvio norma `2.38e-7`). |
| **5** | Tempo Próprio Relativístico, `Intuição` (`S1`) + `Juiz`, Escalonamento `S1 -> S2` & `Gate G0` | `scar_field/proper_time_bus.py` (`compute_proper_time`, `apply_relativistic_proper_time_phase`), `scar_field/byte_shock_simplex.py` (`ScarFieldReflexDecision`, `value_judge`), `scar_field/engine.py` (`_effective_s2_surprise`), `scar_field/s1_scouts.py` (`build_scout_g0_step_mask`) | **Ativo Padrão** (`enable_post_bus_s2_escalation=True`) | `T4b` Lever 2 valida escalonamento `0.50 -> 1.00` sob margem baixa; `Gate G0` ativo quando `scout_g0_theta > 0`. |
| **6** | Percepção Livre de Tokenizador (`ByteShockFrontEnd`) & Coalescência `F2` (`coalesce_byte_stream`) | `scar_field/byte_shock_simplex.py` (`ByteShockFrontEnd`, `compute_causal_pulse_boundaries`, `causal_coalesce_wave_pool`, `coalesce_byte_stream`) | **Ativo Padrão** (`enable_f2_coalescence=True` promovido em M4) | `T4b` Lever 1 valida compressão **`5.517x`**, queda **`2.95x`** maior em `loss_cap` e paridade `T>=128` **`0.999904`**. |
| **7** | Calota Esférica `Tsallis-1.5` (Zero-Softmax), Abstenção `0x00` & Geometria `Pull-Push` (`P1`) | `scar_field/byte_shock_simplex.py` (`tsallis15_spherical_cap_probs`, `SphericalCapSimplexHead`, `eff_vac_kappa`, `eff_vac_train_target`), `scar_field/contrastive_biorth_p1.py` | **Ativo Padrão** (`vac_bus_arbitration="world_gated"` promovido em M4) | `T3` valida **`1.0000`** em todos os regimes `D=64/256` + alinhamento `eff_vac_train_target`; `P1` ativo quando `p1_meta` é fornecido. |
| **8** | `SCache` Associativo O(1) ($\mathcal{O}(1)$), Mecanismo de Surpresa, Ring Deslizante, `Chunkwise WY` & Fusão Grassmanniana | `scar_field/proper_time_bus.py` (`ChannelSelectiveKalmanScarBus`, `KalmanBusState`, `chunkwise_wy_channel_selective_scan`, `sliding_ring_spherical_cap_read`), `scar_cache/core.py`, `scar_codec/numpy_engine.py` (`_select_slot_grassmannian`) | **Ativo Padrão** (`scache_state_dtype="float32"`, `scache_w_fast_quant_mode="none"` padrão; `float16+int8` `V2` selecionável) | `T2` comprova **`delta_bytes == 0`** (`T=64..2048`), paridade exata `1.000000` no padrão `fp32` e redução **`2.42x`** de RAM no modo `fp16+int8`. |
| **9** | Roda Dupla Biortogonal Multi-Bucket, Projetor Oblíquo Behrens–Scharf & Subespaço Nulo `Block-64` (`V1`) | `scar_field/proper_time_bus.py` (`biorthogonal_shock_bank_read`, `calibrate_behrens_scharf_oblique_`), `scar_codec/core.py` (`BiorthogonalObliqueProjector`), `scar_field/harmonic_native_learning.py` (`consolidate_domain_precision_`) | **Ativo Padrão / Calibrável** | `T4b` Lever 4 valida **`+0.1700`** ganho de recall sob jammer correlacionado (`0.4779 -> 0.6480`). |
| **10** | `Tri-Compass` Perceptual (`Delta-Origin`) + `GoldenSlice` (`P_perp_lang`) | `scar_field/proper_time_bus.py` (`compute_causal_origin_sequence`, `_compute_tri_compass`, `project_lang_free`, `calibrate_golden_slice_nullspace`), `scar_cache/golden_slice_v4.py` | **Ativo (`Tri-Compass`) / Calibrável (`GoldenSlice`)** | `T4b` Lever 3 valida **`+0.3579`** alinhamento cross-lingual (`0.6418 -> 0.9996`) e reset `0x02` (`0.1895`). |
| **11** | Batedores de Fronteira (`System1CorpusScoutFleet`, `Ghost-Jump` Lookahead & Anti-Loop Repulsivo) | `scar_field/s1_scouts.py`, `scar_field/engine.py` (`ghost_jump_lookahead_step`, `repulsive_ring` + repeat damper), `scar_cache/speculative_ghost_jump.py` | **Ativo Padrão** (fix de dtype `repulsive_ring` em `float16` aplicado em M4) | `T2` verifica `generate_reply(..., apply_repulsive_anti_loop=True)` com `0` erros sob `float16+int8`. |
| **12** | Frotas de Especialistas, Fusão Geodésica Livre de Conflito (`MacroScoutGeodesicFleet`, `BatchedScarFieldSuperEngine`) & `Sinkhorn Re-Basin` | `scar_field/macro_scout_fleet.py`, `scar_field/batched_super_fleet.py`, `scar_cache/sinkhorn_rebasin.py` | **Ativo Padrão** (`enable_sinkhorn_rebasin=True`, suporte `weight_sphere=None` + fix M3 #3) | `T4b` Lever 5 comprova **`6`** permutações corrigidas, **`+1.488567`** afinidade e **`0.0000`** erro de corda sob `weight_sphere=None`. |
| **13** | `MoS` Dinâmico, `ScarStore v2`, Enxerto `AlphaEdit/Woodbury`, `Dual-Depth`, `HeadExpanded` & Sono Artificial | `scar_field/elastic_mos.py` (`MoSGeodesicDomainBank`, `invert_bank`), `scar_field/proper_time_bus.py` (`UniversalScarCartridgeStore` `.uscar`), `scar_cache/mos.py`, `scar_cache/scar_grafting.py` | **Ativo Padrão (`MoSGeodesicDomainBank` + `.uscar`)** | `ScarField` opera nativamente na variedade `S^{D-1}` via `MoSGeodesicDomainBank` reversível (`< 2e-5`) e cartuchos `.uscar` Zero-SGD, dispensando enxertos de Transformer (`Dual-Depth`/`HeadExpanded`). |
| **14** | `PointScarFlow` 3D & Gêmeos Físicos Multi-Backend (`C99 SIMD`, `NumPy`, `PyTorch`, `Triton`, `WebGPU WGSL 1.0`) | `scar_native/point_scar_flow.py`, `scar_codec/c_kernels.c`, `scar_field/triton_kernels.py`, `scar_field/webgpu/scar_field_v9.wgsl`, `scar_cache/webgpu_engine.py` | **Ativo (`C99`/`NumPy`/`PyTorch`/`Triton`) + WGSL Estático Atualizado** | Paridade `C99` validada (`1.0`); `scar_field_v9.wgsl:916` atualizado para `"world_gated"` + $2^E$ `world_alive` mantendo ABI `48 B`. |

---

## 8. Status Transparente de Verificação WebGPU WGSL (`AGENTS.md` §3)

1. **Correções Aplicadas em `scar_field/webgpu/scar_field_v9.wgsl`:**
   - As 4 correções de SRAM/normalização da Fase M1 em `sf_e8_ternary_gemv`, `sf_biorth_multibucket_alpha`, `sf_stiefel_wfast_lift` e `sf_sliding_ring_spherical_cap_read` foram preservadas integralmente.
   - Em `sf_head_scores_and_tsallis15` (`L886+`, antigo `L658` / pré-M4 `L916`), a antiga heurística `sh_wcos[v] = max(cw, cb);` foi substituída por: (i) redução global $2^E$ (`frexp`/`ldexp`) sobre `(hd_h_form, hd_h_world, hd_bus_ctx)` com pré-escalonamento dos produtos internos acima de `1e20` e combinação/escore escalonada acima de `1e25` (imune a `±FLT_MAX` e `NaN`), (ii) inicialização `cos_w_max = sh_wcos[0]` / `cos_b_max = sh_bcos[0]` e redução global independente (`5,144 B = 5.02 KB < 16 KB` SRAM total), (iii) seleção de política de arbitragem via bits `[3:1]` de `hd_cfg.apply_repulsive` (`0u` = `"world_gated"` padrão, `1u` = `"world_only"`, `2u` = `"oblique_consensus"` com split `sqrt(cw_pos) * sqrt(cb_pos)` para `> 1e15`, `3u` = `"legacy_max"`), e (iv) projeção `Tsallis-1.5` invariante a deslocamento (`sh_scores[idx] - z_max`), preservando integralmente a ABI de **48 bytes** de `HeadSimplexParams` (`bit 0` mantém controle de anel repulsivo).
2. **Escopo de Execução GPU (`AGENTS.md` §3 & Requisito R3):** Em conformidade com `ORIGINAL_REQUEST.md` (R3), a verificação desta rodada é restrita à execução local **CPU / PyTorch / C99 / MPS**. Os shaders WGSL foram verificados por inspeção estática de ABI/SRAM e por modelo espelho escalar em PyTorch dentro da suíte `T3-A` (diferença máxima `0.0` incl. `1e20` & `±FLT_MAX`), ficando a execução em dispositivo WebGPU (`wgpu` Metal/Vulkan) explicitamente deferida para rodada dedicada em GPU.
