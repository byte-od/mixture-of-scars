# Revisão Adversarial por Pares de `blindagem_scarfield_v11_2_relatorio.md` & `ScarField v11.2.0`

> **Protocolo Científico Estrito (`AGENTS.md` §§1–6):** Zero especulação, zero modificações fora de `adversarial/` e `0` funções Gaussianas (`randn`, `normal_`, `standard_normal`, `erf`, `exp(-x^2)`). Toda afirmação abaixo é provada matematicamente e verificada de modo determinístico por [`audit_scar_field_v11_2.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/adversarial/audit_scar_field_v11_2.py) e [`test_adversarial_scar_field_v11_2.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/adversarial/test_adversarial_scar_field_v11_2.py), com telemetria salva em [`scar_field_v11_2_adversarial_telemetry.json`](file:///Users/juliocesarreisfilho/Projects/scar-cache/adversarial/results/scar_field_v11_2_adversarial_telemetry.json).

---

## 1. Veredito Executivo sobre [`blindagem_scarfield_v11_2_relatorio.md`](file:///Users/juliocesarreisfilho/.gemini/antigravity/brain/2b3990be-2635-4b7d-98c1-2d81f1cbd3e0/blindagem_scarfield_v11_2_relatorio.md)

1. **Controles Positivos Confirmados (`6` Avanços Reais Verificados no Build `20:09`):**
   - **Zero Gaussianas & Determinismo Estrito $T=0$:** `0` chamadas AST Gaussianas em `scar_field/`, `scar_codec/`, `mixture_of_scars/`, `scar_cache/`, `scar_native/`, `scripts/` e `huggingface_space/`; paridade byte-exata em `huggingface_space/scar_field`; `max_abs_diff == 0.0` em $T=0$ sob sementes globais distintas.
   - **Reversibilidade 4-Hop sob `adaptive_depth=True` e `Gate G0`:** erro máximo `5.4e-7 < 2e-5` (quando `mos_domain_bank` está desligado), e eliminação de `cycle_records` em `step_batch_`.
   - **Paridade `"eco"` / `"balanced"` / `"frontier"` / `(3, 8)` & `Ghost-Jump` Passos 1–2:** erro `< 5e-4` sem mutar o estado do chamador; `test_v11_1_tabula_rasa_dry_run_end_to_end` (`1/1`) e `test_scar_field_v11_2_hardening.py` (`12/12`) passam.
   - **Ativação no Passo 1 em `(8, r > 0)` + Reload de Mesma Config (`sc == cfg_work`):** `_fast_plasticity_ba` move o forward já no Passo 1, `to_packed()` executa auto-flush via `weakref`, e `resolved_tensors()` evita flips de codewords quando `sc == cfg_work`.
   - **Sandbox Rodadas 1–2:** bloqueia `gi_frame.f_builtins`, `SystemExit(0)`, shadowing de builtins e mutação in-place `xs.clear()`.

2. **Veredito da Revisão Independente por Pares (`AGENTS.md` §6): REPROVADO — O veredito `"APPROVED (0 defeitos bloqueantes)"` de `blindagem_scarfield_v11_2_relatorio.md` é REFUTADO por `10` Quebras Matemáticas, Sistêmicas, de Segurança e de Sinergia.**
   - Várias alegações numéricas centrais do relatório (`"0.0 choque pós-heal"` / `"0.0 export drift"`, `"9.927 bpw"` sem reportar o custo real da marcha `(8, 16)`, `"0 flips"` em `geodesic_expansion.py`, `"suporte episódico max(cw, cb)"` no Gate 6, `"rational_c1_ternary_riemannian_pullback invariante à escala"`, paridade WebGPU WGSL e conformidade integral `AGENTS.md` §§1–6) **falham sob teste adversarial direto**.

---

## 2. As `10` Refutações Empíricas de `blindagem_scarfield_v11_2_relatorio.md`

### Quebra 1 (CRÍTICA — Refuta §1 `"0.0 choque pós-heal"` / `"0.0 export drift"` & `"9.927 bpw"`): Choque de Colapso de Posto `0.9466` em `flush_fast_plasticity_()`, Cegueira Sub-Voronoi na Fase 0 `(4, 0)`, `3x` Newton-Schulz Redundante e `24.60 bpw` Omitido
- **Onde o relatório erra:** O diagrama de §1 (`L20–21`) e [`harmonic_native_learning.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/harmonic_native_learning.py#L916-L921) afirmam `"0.0 choque pós-heal"` / `"0.0 export drift"`. Em [`test_scar_field_v11_2_hardening.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/tests/test_scar_field_v11_2_hardening.py#L352-L356) (`e L505–510`), o teste mediu `sc_before` **somente depois** de rodar o passo `heal_every` ou `flush_fast_plasticity_()` — escondendo o choque do próprio flush!
- **Prova Matemática e Telemetria:**
  1. **Choque `0.94662` em `flush_fast_plasticity_()`:** Nos passos `1..14` da marcha `(8, 16)`, [`E8SphericalLinear.forward`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/e8_lattice.py#L1233-L1242) opera com posto `4 + 16 = 20` (`2-bit` ternário + `FP16` `_fast_plasticity_ba`) e **jamais lê `vor_u8_or_i8`**. Quando `flush_fast_plasticity_()` roda (a cada `log_every=100` em [`colab_train_scar_field_v11_harmonic_tabula_rasa.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scripts/colab_train_scar_field_v11_harmonic_tabula_rasa.py#L378), em `set_plasticity_gear_(4, 0)` e em `to_packed()`), ele despeja `bp_f16 @ ap_f16` (`rank 16` `FP16`) dentro do invisível `vor_u8_or_i8`, zera `bp_f16 = 0` e comprime tudo para `scar_rank = 4` ternário `2-bit`, causando um **salto imediato de `0.94662` nos scores de saída (`!= 0.0`)**!
  2. **Cegueira Sub-Voronoi na Fase 0 `(4, 0)`:** Na marcha `(4, 0)` (`fast_scar_rank = 0`), `_fast_plasticity_ba` é `None` e `vor_u8_or_i8` é invisível ao `forward()`: passos sub-Voronoi dentro da célula `E_8` alteram centenas de nibbles em `vor_u8_or_i8` e movem `reconstruct_w_u()`, enquanto **`layer(x)` muda exatamente `0.0` até o próximo `heal_every`**.
  3. **`3x` Custo Redundante + `row_act_ema_f16` Morto + `24.60 bpw` Real:** Em `(8, 16)`, `step_local_` (`L1229, 1242, 1261`) ainda chama `_compute_chunk_step_and_mom` **3 vezes redundantes por chunk** (`15` iterações de Newton-Schulz em vez de `5`); `row_act_ema_f16` nunca é lido em `heal_ternary_scars_only_`; e após `V1` na marcha `(8, 16)` (`81%` do treino!), `all_inclusive_physical_bpw()` sobe para **`24.60 bpw`** — além de omitir **`860,672 B`** dos `pole_updaters` em `FP32` (`64 bpw`!).

---

### Quebra 2 (CRÍTICA — Refuta §1 & Quebra 7 `.sfield.scar` `mmap` / Expansão): Destruição de `100%` dos Pesos (`0 Bytes`) ao Re-Salvar de `mmap`, `256` Flips `Spinor -> H8` na Expansão Real e `5` Crashes Zero-Shadow
- **Localização:** [`engine.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/engine.py#L1285-L1297), [`geodesic_expansion.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/geodesic_expansion.py#L57-L78), [`geodesic_expansion.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/geodesic_expansion.py#L574-L620) e [`batched_super_fleet.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/batched_super_fleet.py#L261).
- **Prova e Telemetria:**
  1. **Destruição `0 Bytes` em Re-Save de `mmap` (`AGENTS.md` §6d):** Em `mm_live, ct = ScarFieldEngine.load_packed_scar_mmap(p_orig)`, `pk.codes_u8` é `torch.empty((0,))` (os pesos vivem em `pk._mmap_views`). Chamar `mm_live.save_packed_scar_container(p_resaved)` (`engine.py:1290`) ignora `pk.resolved_tensors(...)` e grava **`0` bytes para todas as matrizes `E8` (`310,720 B -> 226,816 B`, `resaved_e8_codes_nbytes == 0`)**, causando crash `ValueError: codes_u8 shape (0,) incompatible with in_features=192` ao recarregar!
  2. **Expansão Real (`sc != cfg_work`) Continua Sofrendo `256` Flips `Spinor -> H_8` (`1.4735x` Inflação):** O atalho `resolved_tensors()` adicionado em `geodesic_expansion.py:574` **só executa quando `sc == cfg_work` (clone identidade)**! Em qualquer expansão real (`Edge -> Core`, ex. `num_macro_cycles: 2 -> 3` ou `d_form: 64 -> 128`), `_extract_effective_e8_components` (`L71`) re-normaliza linhas esparsas com blocos em vácuo `0x00`, **convertendo `256` codewords Spinor (`||u||^2=8`) em casca externa `H_8` (`241`, `||u||^2=18`), inflando o ganho da linha em `1.473493x` (`+47.3%`)** e alterando os scores (`diff = 0.004377`).
  3. **`5` Subsistemas Quebram sob `weight_sphere = None`:** `heal_all_e8_scars`, `MacroScoutGeodesicFleet`, `SharedCrystalMacroSwarm`, `clone_scarfield_engine_fast` e `evaluate_anti_memorization_intelligence` (em qualquer `ScarFieldConfig` com `enable_multihop_buses=False`) sofrem crash imediato!

---

### Quebra 3 (ALTA — Refuta Quebra 8 Gate 6 `"suporte episódico max(cw, cb)"`): `bus_ctx` Derrota `100%` da Abstenção `0x00` com `h_world == 0` + Gradiente `0.0` em `gbus`
- **Localização:** [`byte_shock_simplex.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/byte_shock_simplex.py#L408-L450), [`engine.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/engine.py#L1084-L1090) e [`harmonic_native_learning.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/harmonic_native_learning.py#L2050-L2056).
- **Prova Matemática e Telemetria:**
  1. Ao definir `max_w_cos = torch.maximum(cos_w.amax(), cos_b.amax())` (`byte_shock_simplex.py:411`) enquanto o prefill injeta `v_shock_hint = out_bus_anchors[byte_id]` no `bus`, basta **1 único polo de byte do prompt retido em `bus_ctx`** para produzir **`max_w_cos = 1.000000 >> 0.265625`** (`D=256`) mesmo quando **`h_world == 0` (`0` conhecimento de mundo)** — **anulando completamente a abstenção `0x00`**!
  2. Pior: no treino OOC (`out_of_cone_mask`), `loss_vac` (`harmonic_native_learning.py:2051–2056`) mede `excess` sobre `max(cw, cb)`, mas **aplica gradiente `0.0` a `gbus` (`trainer_loss_vac_updates_gbus == False`)**, empurrando apenas `hw_cur` indefinidamente sem jamais conseguir reduzir `cos_b`!
  3. Em `D=64` ($T=0$), `eff_vac_kappa = 4.25 / 8 = 0.53125` causa **`100%` (`1.0`) de falsa abstenção em perguntas respondíveis**, enquanto `SphericalCapSimplexHead.decide` (`L448`) ainda usa `0.18` (`False` vs `True` no mesmo estado).

---

### Quebra 4 (ALTA — Refuta Quebra 8 Sandbox & Gate 2): Bypass de Dunders/`mro` via `str.format` em C, Ausência de `RLIMIT_AS` e Ponto Cego de Stitch `3`-Fontes no Gate 2
- **Localização:** [`anti_memorization_eval.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/anti_memorization_eval.py#L137-L347).
- **Prova e Telemetria:**
  1. **Bypass AST via `str.format` em CPython:** `_FORBIDDEN_SANDBOX_ATTRS` bloqueia `"_*"` e `"mro"` na AST (`L156, 238`), mas `"{0.__class__.__mro__}".format(xs)` resolve atributos dunder e `mro` **dentro do formatador C do CPython (`0` nós `ast.Attribute`)**, executando com sucesso (`str_format_dunder_mro_bypass_allowed == True`). Além disso, `_SUBPROCESS_SANDBOX_HARNESS` não configura `resource.RLIMIT_AS` (`sandbox_sets_rlimit_as_memory_cap == False`), expondo o avaliador a bombas de alocação `[0] * 10**9`.
  2. **Ponto Cego do Gate 2 (`detect_memorization_and_stitching`):** Como `eff_min_sub = 18` (`L278`), uma resposta de `51` caracteres colada `100%` literalmente de **3 respostas distintas do treino** (`17 + 17 + 17` caracteres) retorna `is_multi_source_splice == False` e `is_memorized_copy == False`!

---

### Quebra 5 (CRÍTICA): Morte Permanente de Ciclos Expandidos (`E1`), `26.15%` de `bus.qkv_e8` Sem Gradiente, `7+` Famílias de Escalares Congeladas e Quebra de `invert_reasoning_cycles` (`55x` acima do limite) com `MoS`
- **Localização:** [`geodesic_expansion.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/geodesic_expansion.py#L509-L511), [`harmonic_native_learning.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/harmonic_native_learning.py#L1740-L1827) e [`engine.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/engine.py#L690-L766).
- **Prova e Telemetria:**
  - Ciclos expandidos via `expand_scarfield_geodesic_isometry` nascem com `tau_base = 0.0, gamma_scar = 0.0` e **permanecem eternamente em `0.0` (`output_max == 0.0`)** porque o Trainer não atualiza `tau_base`.
  - **`26.15%` (`136 / 520`)** das linhas de `bus.qkv_e8` (`k_raw` e `chan_gate`) recebem **gradiente exato `0.0`** (`grad_ema_max == 0.0`) em todos os passos.
  - Montar `MoSGeodesicDomainBank` quebra a garantia `< 2e-5` de `invert_reasoning_cycles` da Quebra 2 em **`55x` (`err = 0.001109`)**, e tanto `mos_domain_bank` quanto `uscar_store.cartridges` são **descartados** ao salvar `.sfield.scar`.

---

### Quebra 6 (ALTA — Refuta Quebra 10 WebGPU `scar_field_v9.wgsl`): `4` Divergências e Overflows de SRAM Provados em GPU Apple Metal (`AGENTS.md` §6a)
- **Localização:** [`scar_field_v9.wgsl`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/webgpu/scar_field_v9.wgsl#L155-L1085).
- **Telemetria Medida no Hardware Metal (`wgpu 0.33.0`):**
  1. `sf_sliding_ring_spherical_cap_read`: normaliza `sring_q` indevidamente -> WGSL retorna **`0.111236`** onde PyTorch retorna **`0.000000`**.
  2. `sf_biorth_multibucket_alpha`: trunca `m_sub = 64` em `32` (`sh_gram32`) -> recall **`0.000000`** no WGSL vs **`0.961538`** no PyTorch no slot `45`.
  3. `sf_e8_ternary_gemv`: estoura `sh_xa_vec: array<f32, 32>` em `scar_rank = 64` -> erro máximo **`0.132942`** vs PyTorch.
  4. `sf_stiefel_wfast_lift`: hardcoda `var tmp_k: array<f32, 128>` (`< d_key = 256` do `ScarField-Core 302M`).

---

### Quebra 7 (ALTA — Refuta Quebra 7 `"rational_c1_ternary_riemannian_pullback invariante à escala"` & Extremos IEEE-754, `AGENTS.md` §6b)
- **Localização:** [`e8_lattice.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/e8_lattice.py#L86-L91), [`e8_lattice.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/e8_lattice.py#L245-L257) e [`scar_field_v9.wgsl`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/webgpu/scar_field_v9.wgsl#L235-L254).
- **Prova Algébrica e Telemetria:**
  - A invariância exata de escala de $\tilde{q}(\alpha w) = \tilde{q}(w)$ exige homogeneidade de grau $-1$ no pullback: $\text{pb}(g, \alpha w) = \alpha^{-1} \text{pb}(g, w)$. Porém, `clamp(min=1e-12)` e `rms.clamp(min=1e-6)` em `rational_c1_ternary_riemannian_pullback` quebram essa identidade já em `alpha = 1e-7` (`float32` normal válido!): a razão de norma cai para **`0.000026`** (`38,000x` menor que o homogêneo!) e o cosseno direcional cai para **`0.5685`** (`!= 1.0`), enquanto `quantize_ternary_pure` zera **`176 -> 0`** trits!
  - Em `|x| = 1e20` (`<< FLT_MAX`), `x * x` estoura para `+inf`: PyTorch `project_rows_to_unit_sphere` colapsa para norma **`0.0`**, WGSL `sf_unit_sphere_project` gera **`NaN`** (`inf * 0.0`), e `c1_pullback` colapsa para `0.0`/`NaN` (falta o pré-escalonamento exato Sterbenz–Dekker $2^E$ do `ScarCodec`!).

---

### Quebra 8 (MÉDIO-ALTA): Degenerescência `h_origin === 0x02` do `Tri-Compass` & `42` Linhas de Código Inalcançável (`AGENTS.md` §4.2 #10 & §6c)
- Em [`proper_time_bus.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/proper_time_bus.py#L1253-L1381), `h_origin` permanece travado no byte `0x02` (`STX`): `unrelated_prompts_h_origin_max_abs_diff == 0.0` e `multiturn_h_origin_turn2_change == 0.0`.
- Em [`proper_time_bus.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/proper_time_bus.py#L1057-L1231), como `b_stride = self._eff_biorth_sync_stride >= 1`, a cadeia `if b_stride >= 2: ... elif b_stride == 1: ... else:` torna as `42` linhas do `else:` (`L1190–1231`) **100% código morto inalcançável**.

---

### Quebras 9 e 10 (ARQUITETURA & DIRETRIZES `AGENTS.md` §§1, 2, 4.1, 4.2, 6d, 6e): Violação de `39.53x` do Orçamento `SCache 34.8 KB`, Fallback Sequencial do `SuperEngine` e Omissão da Matriz Obrigatória dos `14` Componentes Proprietários
- **Orçamento `SCache` Violado em `39.53x`:** `make_v11_harmonic_multihop_cfg()` aloca **`1,376,216 bytes` (`1,343.96 KiB`)** em `B=1` (`39.53x` acima dos `34.8 KB = 34,816 B` de `AGENTS.md` §§1–2), e `BatchedScarFieldSuperEngine` em `v11` (`enable_multihop_buses=True`) cai em um fallback sequencial `nn.ModuleList` ([`batched_super_fleet.py`](file:///Users/juliocesarreisfilho/Projects/scar-cache/scar_field/batched_super_fleet.py#L1187-L1197)).
- **Violação de `AGENTS.md` §§4.1, 4.2 e 6e:** `blindagem_scarfield_v11_2_relatorio.md` não executa a análise obrigatória de melhor proveito dos **14 componentes proprietários**, deixando ociosas ou desconectadas 6 alavancas já validadas no monorepo:
  1. **Coalescência Dinâmica `F2` (`coalesce_byte_stream`):** `0` call sites;
  2. **Escalonamento Epistêmico Pós-Bus `S1 -> S2` ($p_{(1)} - p_{(2)} < \theta$):** hoje usa apenas surpresa ortográfica pré-bus;
  3. **`Tri-Compass` Centrado no Prompt + `GoldenSlice` (`P_perp_lang`):** ausente em `proper_time_bus`;
  4. **Projetor Oblíquo Livre de Jammer de Behrens–Scharf (`scar_codec`):** ausente na leitura associativa sob subespaços oblíquos;
  5. **`Sinkhorn Re-Basin` (`scar_cache`) + Frotas `MacroScout` / `SharedCrystal` compatíveis com Zero-Shadow:** hoje ausentes/quebradas sob `weight_sphere = None`;
  6. **Splitting Sterbenz–Dekker $2^E$ + Kernel C99 `scar_conway_sloane_e8_encode_f32` (`scar_codec`):** ausentes na projeção esférica/ternária e no cristalizador CPU do `UnifiedVoronoiVernierE8Updater`.

---

## 3. Reprodução Determinística

```bash
uv run pytest adversarial/test_adversarial_scar_field_v11_2.py tests/test_scar_field_v11_2_hardening.py -v
```
