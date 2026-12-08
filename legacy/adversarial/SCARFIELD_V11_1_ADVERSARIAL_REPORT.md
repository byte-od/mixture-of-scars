# Relatório Científico Adversarial — `ScarField v11.1.0` (`ScarField v11.1-Harmonic`)

> **Escopo & Protocolo Científico (`AGENTS.md` §1–§6):**
> - **Alvo Auditado:** `scar_field.__version__ == "11.1.0"` (`ScarField v11.1-Harmonic`), incluindo todos os motores geodésicos (`engine.py`, `cayley_geodesic.py`, `proper_time_bus.py`, `harmonic_native_learning.py`, `e8_lattice.py`, `geodesic_expansion.py`, `elastic_mos.py`, `s1_scouts.py`, `anti_memorization_eval.py`, `blind_natural_eval.py`), artefatos on-disk (`scarfield_v11_1_harmonic.sfield.scar`), kernel WebGPU (`scar_field_v9.wgsl`) e manuscritos (`paper_latex/main.tex`, `zenodo_deposit_v9_0/`).
> - **Fronteira Estrita:** **Zero modificações** em qualquer arquivo do projeto fora de `adversarial/`.
> - **Zero Especulação & Zero Gaussianas:** Todas as asserções abaixo são provadas algebricamente e reproduzidas deterministicamente em [`audit_scar_field_v11_1.py`](audit_scar_field_v11_1.py) e [`test_adversarial_scar_field_v11_1.py`](test_adversarial_scar_field_v11_1.py) com **`0` chamadas AST Gaussianas** (`randn`, `standard_normal`, `normal_`, `erf`).

---

## 1. Controles Positivos: As `7/7` Classes de Falhas Pré-`v11.1` Genuinamente Corrigidas

Antes de atacar novas hipóteses, a auditoria confirma que **todas as `7` classes de quebras documentadas na baseline `v9.0–v11.0`** foram genuinamente remediadas em `ScarField v11.1.0` (verificadas tanto em [`tests/test_scar_field_v11_1_hardening.py`](../tests/test_scar_field_v11_1_hardening.py) quanto em `test_positive_controls_v11_1_remediations`):

1. **Quadro Harmônico Determinístico `GF(8)` Bent/Kerdock (`Zero Gaussianas` em `scar_field/`):**
   - `0` chamadas a `randn`/`normal_`/`erf` em `scar_field/*.py`, `scar_codec/*.py` e `mixture_of_scars/*.py`.
   - `build_harmonic_unit_frame(256, 64)` em [`e8_lattice.py`](../scar_field/e8_lattice.py#L134-L243) atinge quadro apertado de Parseval (`||F^T F - 4 I||_max = 2.0e-6`) e limite ótimo de Welch para `9` MUBs reais em $\mathbb{R}^{64}$ (`max_{i \neq j} |\langle f_i, f_j \rangle| = 0.125 = 1/\sqrt{64}$).
2. **Leitura Deslizante Estritamente Linear $\mathcal{O}(T \cdot R_{\text{ring}})$ e Ponteiro Circular de `repulsive_ring`:**
   - `sliding_ring_spherical_cap_read` em [`proper_time_bus.py`](../scar_field/proper_time_bus.py#L677-L748) eliminou a matriz quadrática `[B, T, T]` (`sim_all`), preservando paridade com `step_pulse` e igualando `repulsive_ptr` entre execuções monolíticas (`9` bytes) e em blocos (`6 + 3` bytes).
3. **Inversão de Cayley em `MPS` via Halley de `10` Passos com Cota Espectral Apertada:**
   - `_fast_skew_cayley_inv_cuda` em [`cayley_geodesic.py`](../scar_field/cayley_geodesic.py#L55-L84) converge no backend Apple `MPS` com erro `max_diff = 0.0` frente à CPU e norma unitária exata `||h||_2 = 1.0`.
4. **Expansão Geodésica Isométrica Multi-Hop (`extra_buses` + `cycle_mixers` + `extra_states`):**
   - `expand_scarfield_geodesic_isometry` em [`geodesic_expansion.py`](../scar_field/geodesic_expansion.py#L522-L645) preserva cosseno de scores `> 0.98` ao expandir `d_world, d_bus` com `enable_multihop_buses=True` e `enable_reversible_harmonic_mixer=True`.
5. **Paridade Exata no Passo 1 do `Ghost-Jump` (`sc_1`):**
   - `ghost_jump_lookahead_step` em [`engine.py`](../scar_field/engine.py#L770-L832) atinge `cos = 1.000000` frente a `step_byte_raw_scores` no primeiro passo especulativo.
6. **Fusão Tangente Livre de Conflito Ativa + Polos Autônomos `T3` + Limiar `1.15 / sqrt(d_bus)`:**
   - `ScarFieldHarmonicNativeTrainer.step_batch_` invoca `biorthogonal_conflict_free_tangent_merge` em [`harmonic_native_learning.py`](../scar_field/harmonic_native_learning.py#L1189-L1196), e `BiorthogonalDualWheelAssociativeBus` recorda autonomamente em `T3` (`cos > 0.90`) com surpresa externa nula (`0.0`).
7. **Empacotamento `pyproject.toml`, Sincronia `huggingface_space/` e Escopo Explícito do `WGSL`:**
   - `scar_field_v9.wgsl` incluído no pacote, constantes repulsivas alinhadas (`0.96`, `1.0`), `torch>=2.4.0` + `huggingface_hub>=0.23.0` declarados e `0` arquivos divergentes em `huggingface_space/`.

---

## 2. As `10` Quebras Provadas na Versão `ScarField v11.1.0`

### Quebra 1 (Crítica — Evidência Empírica & Esquecimento Catastrófico): Checkpoint `v11.1` Incompleto, Colapso `S_world` (`world_neg_max_cos = 1.0`) e `0%` de Inteligência
- **Localização:** [`scarfield_v11_1_harmonic.sfield.scar`](../artifacts/scarfield_v11_1_harmonic_tabula_rasa/scarfield_v11_1_harmonic.sfield.scar) (`5.126 MiB`, `31.42M` parâmetros) e [`status_v11_1.json`](../artifacts/scarfield_v11_1_harmonic_tabula_rasa/status_v11_1.json).
- **Prova Empírica:**
  - Não existe `DONE.flag` nem [`scar_field_v11_1_harmonic_tabula_rasa_audit.json`](../scripts/colab_train_scar_field_v11_harmonic_tabula_rasa.py#L163) (`"phase": "foundation", "step": 1000 / 6500`).
  - **Regressão de prosa pós-consolidação `V1` + Colapso de `S_world`:** No fim da Fase 0 (`pretrain_step = 1200`), o checkpoint apresentava `EN BPB = 3.6447 (strict = 3.7635)` e `PT BPB = 3.5479 (strict = 3.5678)`. Após `1000` passos da Fase 1 (`foundation`, logo após `consolidate_continual_domain_`), a prosa aberta **regrediu para `EN BPB = 4.9782 (strict = 5.5731)` e `PT BPB = 4.9750 (strict = 5.5463)`**, enquanto [`status_v11_1.json`](../artifacts/scarfield_v11_1_harmonic_tabula_rasa/status_v11_1.json#L9-L10) registra **`"world_pos_cos": 0.969` vs `"world_neg_max_cos": 1.0`** (colapso de pares negativos não-relacionados sobre `S_world`!).
  - Em raciocínio e generalização cega, o checkpoint obtém **`0%`** (`genuine_intelligence_score = 0.0`, `blind_natural_passed = 0/6`, ex.: `'Por pertencer a Beldok, vera produz carrest ra r'`).

### Quebra 2 (Crítica — Matemática / Reversibilidade): `invert_reasoning_cycles` Quebrado em `> 20.000x` na Arquitetura Multi-Hop `v11.1` + Memória $\mathcal{O}(M \cdot B \cdot T \cdot D)$
- **Localização:** [`engine.py`](../scar_field/engine.py#L493-L510) vs [`engine.py`](../scar_field/engine.py#L644-L674), [`colab_train_scar_field_v11_harmonic_tabula_rasa.py`](../scripts/colab_train_scar_field_v11_harmonic_tabula_rasa.py#L7-L8) e [`harmonic_native_learning.py`](../scar_field/harmonic_native_learning.py#L1034-L1079).
- **Prova Algébrica e Numérica:**
  - O cabeçalho de `v11.1` reivindica inversão fechada exata `invert_reasoning_cycles` (`< 2e-5`) sobre os `4` ciclos `[Joint O(1) Bus -> Cayley -> ReversibleBlockCayleyHarmonicMixer]`.
  - No `forward_sequence` com `enable_multihop_buses=True` (configuração canônica `v11.1`), cada ciclo extra `m_idx` aplica a rotação de fase de tempo próprio de `extra_buses[m_idx]` sobre `hf_out` **e** substitui `cur_bus_ctx` (`L495`). Já `invert_reasoning_cycles` (`L659–674`) passa o **último `bus_ctx`** para todos os ciclos anteriores e **jamais inverte as rotações de fase de `extra_buses`**!
  - Resultado medido: enquanto o controle `enable_multihop_buses=False` inverte com erro `2.68e-7`, a arquitetura `v11.1` (`enable_multihop_buses=True`, `4` ciclos) apresenta **`err_hf = 0.717717` (`cos = 0.394713`)** — uma violação de **`35.885,8x`** sobre o limite `< 2e-5`!
  - Além disso, `ScarFieldHarmonicNativeTrainer.step_batch_` (`L1034, 1073`) armazena `cycle_records` com `6` tensores densos `[B, T, D]` por ciclo ($\mathcal{O}(M \cdot B \cdot T \cdot D)$ em memória de ativação, não $\mathcal{O}(1)$ em $M$).

### Quebra 3 (Alta — Paridade Causal Treino/Inferência): `ElasticCapacityGear("frontier")` (`s1_steps = 2`) Rompe a Paridade `forward_sequence` vs `step_byte`
- **Localização:** [`elastic_mos.py`](../scar_field/elastic_mos.py#L81-L89), [`s1_scouts.py`](../scar_field/s1_scouts.py#L41-L68) e [`engine.py`](../scar_field/engine.py#L457-L466) vs [`engine.py`](../scar_field/engine.py#L710-L725).
- **Prova:**
  - A marcha `"frontier"` define `s1_steps = 2, s2_steps = 12`. Em `step_byte_raw_scores` (`L710`), tokens `S1` (`surprise < s2_surprise_theta`) executam `k_steps = self.cfg.s1_steps = 2` sub-passos de `dt = 0.5`.
  - Contudo, `build_scout_g0_step_mask` (`s1_scouts.py:41`) nem sequer aceita `s1_steps` e fixa incondicionalmente **`1` passo grosso de `dt = 1.0`** em `forward_sequence` (inclusive no prefill do prompt dentro de `generate_reply`, `engine.py:856`)!
  - Resultado medido no próprio checkpoint `v11.1`: enquanto a marcha padrão tem **`max_abs_score_diff = 0.0`**, ativar `"frontier"` salta para **`max_abs_score_diff = 0.11518`** entre `forward_sequence` e `step_byte`!

### Quebra 4 (Alta — Batedores de Fronteira): Passo 2 do `Ghost-Jump` (`hw_o2`) Usa Estado Congelado em `t = 0`
- **Localização:** [`engine.py`](../scar_field/engine.py#L947-L956).
- **Prova:**
  - Embora o Passo 1 (`sc_1`) tenha sido corrigido (`step1_score_cosine = 1.000000`), no Passo 2 (`L949–951`) `generate_reply` constrói `virt_st = self._expand_bus_state_view(state, n_b)` e passa apenas `virtual_deltas = deltas_1` (`Delta w_fast`), deixando `k_prev`, `ring_keys`, `ring_vals`, `proper_time`, `h_prev` e `biorth_keys` congelados em `t = 0` em vez de `t = 1`.
  - Resultado medido frente ao rollout sequencial verdadeiro de 2 passos: **`step2_score_cosine = 0.928741`** e **`max_abs_score_diff = 0.52822`**.

### Quebra 5 (Crítica — Aprendizado Nativo Harmônico): Auto-Associação no Índice Temporal Errado em `_credit_bus_joint_o1_` + Colapso de Passo `2.35x` na Consolidação `V1`
- **Localização:** [`harmonic_native_learning.py`](../scar_field/harmonic_native_learning.py#L905-L915) vs [`proper_time_bus.py`](../scar_field/proper_time_bus.py#L997-L1045), e [`harmonic_native_learning.py`](../scar_field/harmonic_native_learning.py#L509-L520).
- **Prova (5a — Erro Causal de Índice Temporal):**
  - No `ChannelSelectiveKalmanScarBus`, a transição causal 1-hop grava `k_bind[t] = k_ctx[t - 1]` associado a `v[t]` (ex.: em `"PIN=7"`, no byte `'7'` em `t = 5`, vincula-se `k_ctx[4]` de `'='` ao valor `v[5]` de `'7'`).
  - Já `_credit_bus_joint_o1_` (`harmonic_native_learning.py:905–906`) coleta `kt_s = k_ctx.gather(1, idx_t...)` e `vt_s = v_unit.gather(1, idx_t...)` no **mesmo instante `idx_t`**! Na sequência `"\x02PIN=7PIN=7"`, na consulta `'='` (`t = 9`), `q[9]` tem cosseno **`+0.859647`** com a chave causal real `k_ctx[4]` (`'='`), mas **`-0.292643`** com `k_ctx[5]` (`'7'`) que o treinador reforça! Além disso, `_credit_bus_joint_o1_` ignora `bus.biorth_buckets` e `bus.biorth_write_thresh` ao fixar `num_buckets=1, write_thresh=0.18`.
- **Prova (5b — Colapso `V1` Pós-Fase 0):**
  - Em `Block64KalmanE8Updater.step_local_`, o ramo pré-consolidação (`L518–519`) normaliza cada linha de `u_orth` para norma unitária (`step_norm = 0.016000 rad`). Assim que `consolidate_domain_precision_` é chamado na transição `Phase 0 -> 1`, o ramo `if self.cum_cov_blocks is not None:` (`L509–515`) **omite a normalização por linha**, derrubando o passo geodésico em **`2.358x`** (`0.006785 rad`) mesmo sobre subespaços `100%` inéditos!

### Quebra 6 (Alta — Memória Associativa `O(1)`): Assimetria Escrita/Leitura Multi-Bucket quando `biorth_slots <= d_key` (`64 <= 128`)
- **Localização:** [`proper_time_bus.py`](../scar_field/proper_time_bus.py#L548) vs [`proper_time_bus.py`](../scar_field/proper_time_bus.py#L615) e [`colab_train_scar_field_v11_harmonic_tabula_rasa.py`](../scripts/colab_train_scar_field_v11_harmonic_tabula_rasa.py#L61-L75).
- **Prova:**
  - Na configuração principal `v11.1` (`biorth_slots = 64, d_key = 128, biorth_buckets = 8`), `biorthogonal_shock_bank_insert_step_` (`L615`: `if num_buckets > 1:`) divide os `64` slots em `8` buckets de `8` slots: ao inserir `12` choques no bucket `0`, apenas **`8/64` slots** ficam ativos (`4` memórias válidas são ejetadas enquanto **`87.5%` (`56/64`)** do banco permanece vazio!).
  - Simultaneamente, `biorthogonal_shock_bank_read` (`L548`: `if num_buckets > 1 and m_slots > d_k:`) avalia `64 > 128 == False` e **ignora completamente os buckets na leitura**, resolvendo um Gram global `64 x 64` com um único `hor_gate` global! Isso vaza **`+0.29368`** de valor de um bucket não-ressonante (`cos(q, k_1) = 0.599 < \kappa = 0.65`), contra **`0.00000` exato** quando `m_slots = 136 > d_key`.

### Quebra 7 (Média-Alta — Conformidade `AGENTS.md` §1 & §5): `_TernaryAdjointAutograd` é `100%` Idêntico ao `STE` + Estado Sombra `FP32` de `64 bpw`
- **Localização:** [`e8_lattice.py`](../scar_field/e8_lattice.py#L245-L279) e [`harmonic_native_learning.py`](../scar_field/harmonic_native_learning.py#L469-L535).
- **Prova:**
  - `_TernaryAdjointAutograd` (`forward -> q`, `backward -> grad_out`) produz gradiente **bit-a-bit idêntico (`max_grad_diff = 0.00e+00`)** ao Straight-Through Estimator clássico `w + (q - w).detach()` (vedado por `AGENTS.md` §5), permanecendo ativo em `ScarFieldEngine.compute_loss`, `BatchedScarFieldSuperEngine`, `MacroScoutGeodesicFleet` e `MoSSymplecticDomainSpecialist`.
  - Mesmo no `ScarFieldHarmonicNativeTrainer` (`torch.no_grad()`), enquanto a inferência empacotada opera em `1.250 bpw` (`1.000 bpw` `E_8` + cicatrizes `2-bit`), o treinamento exige **`64.0 bpw` de estado sombra `FP32` contínuo** (`weight_sphere` `32 bpw` + `mom_buf` `32 bpw`) para acumular passos sub-Voronoi (`0.016 rad < ~0.12 rad`).

### Quebra 8 (Alta — Validade Científica e Segurança das Gates de Avaliação): `Gate 2` com Falso-Positivo em Fonte Única, `Gate 6` com `0x00` Desativado, `exec()` Sem Sandbox e Suavização `0.05` na `Gate 7`
- **Localização:** [`anti_memorization_eval.py`](../scar_field/anti_memorization_eval.py#L151-L165), [`anti_memorization_eval.py`](../scar_field/anti_memorization_eval.py#L471-L545) e [`blind_natural_eval.py`](../scar_field/blind_natural_eval.py#L122-L185).
- **Prova:**
  1. **`Gate 2` (`detect_memorization_and_stitching`):** Não verifica se uma única fonte já explica `100%` da resposta. Ao testar as primeiras `40` respostas de fonte única de `build_sovereign_v9_3_qa_pool`, **`28/40` (`70.0%`; e `49/100` no pool combinado `v9.3 + v10`)** são **falsamente classificadas como `is_multi_source_splice = True`** apenas por compartilhar frases padronizadas de `>= 24` caracteres com outra resposta! Em contrapartida, uma colagem mosaico real de `2` fontes com cláusulas de `22 + 22` caracteres (`< 24`) passa despercebida (`is_multi_source_splice == False`).
  2. **`Gate 6` (`0x00` Vácuo Físico Inalcançável):** `evaluate_anti_memorization_intelligence` invoca `generate_reply` com o padrão `require_world_support=False` (`engine.py:916`), tornando `abstained_0x00` geometricamente inalcançável (`False`) e reduzindo a auditoria a casamento léxico de strings (`"unknown"`, `"não foi informad"`).
  3. **`Gates 3/4` (`exec()` Sem Sandbox/Timeout):** `exec(rep, ns, ns)` executa código gerado pelo modelo diretamente no interpretador Python hospedeiro sem isolamento nem timeout (`while True: pass` trava a avaliação indefinidamente).
  4. **`Gate 7` (`escape_eps = 0.05`):** Misturar `5%` de distribuição uniforme limita artificialmente até `100%` de erro fora da calota em `12.32 BPB`, razão pela qual `bpb_strict_1e3` continua indispensável para auditoria rigorosa.

### Quebra 9 (Média — Integridade do Monorepo `AGENTS.md` §5): `124` Chamadas Gaussianas Remanescentes Fora de `scar_field/` e `scar_codec/`
- **Localização:** `scar_cache/` (`13`), `scar_native/` (`9`) e `scripts/` (`102`).
- **Prova AST:** Embora `scar_field/`, `scar_codec/` e `mixture_of_scars/` tenham atingido `0` chamadas Gaussianas, a varredura AST determinística do monorepo identifica **`124` chamadas ativas** a `randn`, `standard_normal`, `normal_` ou `erf` nos pacotes irmãos e scripts de treino/benchmark.

### Quebra 10 (Média — Paridade WebGPU & Publicações): `scar_field_v9.wgsl` Sem Órgãos `v11.1` / Sem Testes Executáveis e Manuscritos Estacionados em `v8.2` / `v9.1`
- **Localização:** [`scar_field_v9.wgsl`](../scar_field/webgpu/scar_field_v9.wgsl#L1-L40), [`paper_latex/main.tex`](../paper_latex/main.tex#L1-L60) e [`ZENODO_METADATA_v9.1.json`](../zenodo_deposit_v9_0/ZENODO_METADATA_v9.1.json).
- **Prova:**
  - `scar_field_v9.wgsl` documenta honestamente seu escopo `v9` (`AGENTS.md` §3), mas ainda não implementa `ReversibleBlockCayleyHarmonicMixer`, `extra_buses` multi-hop nem `sliding_ring_spherical_cap_read`, e possui **`0` testes de execução WebGPU (`wgpu`)** em `tests/`.
  - Os manuscritos `paper_latex/main.tex` (`v8.2`) e `zenodo_deposit_v9_0/` (`9.1.0`) permanecem ancorados nas gerações pré-`v10` que [`SCARFIELD_V10_FRONTIER_RESEARCH_ROADMAP.md`](../docs/SCARFIELD_V10_FRONTIER_RESEARCH_ROADMAP.md#L8-L18) diagnosticou como memorização/splicing.

---

## 3. Reprodução Determinística

```bash
uv run pytest adversarial/test_adversarial_scar_field_v11_1.py -v
uv run python adversarial/audit_scar_field_v11_1.py
```
