# Plano Técnico v1 (Spec Travada + Pós-Auditoria 4 Papéis): PoC Rota 1 `Qwen4-35B-SCache` — Transplante Cirúrgico `10× QSA → SCache O(1)` + `E8-MultiShell` no MacBook Pro M2 Pro 16 GB

> [!IMPORTANT]
> **Status — Marco 0a Concluído (Spec Real Verificada via Headers `safetensors` de `Qwen/Qwen4-35B-A3B` + Auditoria 4 Papéis):**
> Este plano incorpora 100% dos achados da auditoria pré-execução pelos 4 papéis independentes (**Revisor em Pares Arch/ABI**, **Desafiante Engenheiro & Matemático**, **Auditor DRY-First & Soberania `AGENTS.md §§1–6` / `SKILL.md Leis 1–10`** e **Analista de Qualidade, Risco & Planejamento**) e trava os shapes/dtypes reais extraídos diretamente de `config.json` e `model.safetensors.index.json` de `Qwen/Qwen4-35B-A3B` (`Apache 2.0`, `113,65 GB` `BF16` / `~58 GB` `FP8`).
>
> **Transparência Arquitetural Inviolável (`AGENTS.md §1` & `§3`):**
> `Qwen4-35B-SCache` **não** é apresentado como um modelo `MoS + SCache` treinado do zero (esse papel é do **`Titan-1024-MH4`**, `Paper 2a`). Esta PoC (`Paper 2b`) demonstra publicamente, em stack **100% nativa C11 + CUDA + Apple Metal Zero-Copy** (zero Python, PyTorch ou JSON no runtime e na calibração):
> 1. **Substituição cirúrgica real de 100% das 10 camadas de atenção Transformer (`QSA` $\mathcal{O}(T)$)** pelo nosso **`SCache MH` $\mathcal{O}(1)$ (`H=32 × 64`, `SlidingRing Tsallis-1.5`, `BiorthogonalDualWheel`, `Behrens–Scharf` e `.uscar v2`)**, eliminando **100% do KV-Cache $\mathcal{O}(T)$** (`delta_bytes == 0` de `512` até `1M+` tokens);
> 2. **Compressão nativa soberana** do tronco `35B` em **`Gosset E8-MultiShell` (`1,50 bpw`)** + `D4 VQ4` (`2,25 bpw`) + cicatrizes `INT4 Block-64` + `COL_SPIKE_FP16` e da tabela **Engram/PLE `20,48B`** (`41 GB` → **`3,20 GB`** em container 64-bit `"SCARENG1"` `E8 1,25 bpw`, lendo `320 B/token` via `mmap` `O(1)`!);
> 3. **Readout 100% pós-Transformer** (`Tsallis-1.5` + `Noble-8 QMC` + abstenção `0x00` + `P_⊥CJK` Zero-Sync + anti-loop `Suffix Automaton LCS`) + **wipe GDPR `0x00` `< 100 µs`** em `.uscar v2` nativo (`D = 2048`), rodando a **`~55–75 tok/s` constantes sem swap no MacBook Pro M2 Pro 16 GB**!

---

## 1. Especificação Empírica Travada (`Qwen/Qwen4-35B-A3B`, Apache 2.0)

Extraída diretamente de `config.json` e dos headers binários `safetensors` (`33` shards, `1.466` tensores, `113.646.523.896` bytes `BF16`):

| Grupo / Componente Real | Shapes & Dtypes Verificados nos Shards `safetensors` | Observação Cirúrgica na Rota 1 |
| :--- | :--- | :--- |
| **Backbone Textual** | `num_hidden_layers = 40`, `hidden_size = 2048`, `vocab_size = 248320`, `tie_word_embeddings = false`, `rms_norm_eps = 1e-6` | `D = 2048` encaixa exatamente em `SCAR_METAL_MAX_MODEL_DIM = 2048u` e `k_uscar_v2_query_o1` (fast path `<= 4096`). |
| **Hyper-Connections (`hc_count=4`, `hc_lowrank=256`)** | Raiz + `{attn,mlp}_hyper_connection.{hc_norm [8192], input_mix_weight_down [256, 8192], input_mix_weight_up [8192, 256], block_inject_weight [4, 8192]}` | **Descoberta do Marco 0a:** fluxo residual de `4` correntes (`4 × 2048 = 8192`); porém cada subcamada `attn`/`mlp` entra `[2048]` e sai `[2048]` — `SCache MH` pluga 1:1 sem alterar as Hyper-Connections! |
| **30× Gated DeltaNet (`linear_attention`)** | `in_proj_qkv [8192, 2048]`, `in_proj_z [4096, 2048]`, `in_proj_{a,b} [32, 2048]`, `conv1d [8192, 1, 4]`, `A_log/dt_bias [32]`, `norm [128]`, `out_proj [2048, 4096]` | Herdadas e quantizadas em `INT4_BLK64` (gates/norms/conv1d em `FP16/FP32`); já são $\mathcal{O}(1)$ (`31,5 MiB` totais em `FP16`). |
| **10× QSA (`full_attention` em `L3,7,11,15,19,23,27,31,35,39`)** | `q_proj [8192, 2048]` (Q `4096` + sigmoid gate `4096`), `k/v_proj [512, 2048]`, `o_proj [2048, 4096]`, `q/k_norm [256]`, `partial_rotary_factor = 0.25` (**75% NoPE!**), `indexer.{index_qk_proj [640, 2048], q/k_layernorm [128]}` | **ALVO DO TRANSPLANTE:** `indexer` e KV-Cache $\mathcal{O}(T)$ são **100% eliminados** e substituídos por **`SCache MH (H=32 × 64, D=2048)` + `SlidingRing Tsallis-1.5` + `BiorthogonalDualWheel` + `o_proj [2048, 2048]` fora do `sat`**. `75%` NoPE favorece muito o warm-start! |
| **40× MoE (`256` routed `top_k=8` + `1` shared)** | `experts.gate_up_proj [256, 1024, 2048]`, `experts.down_proj [256, 2048, 512]`, `gate.weight [256, 2048]`, `shared_expert.{gate/up [512, 2048], down [2048, 512]}`, `shared_expert_gate [1, 2048]` | Já vêm fundidos como tensores 3D! Empacotados em **1 `LayerMoESlab` contíguo/camada** (`~170–245 MB << 2 GiB`) → `1` único `MTLBuffer` por camada, **MoE Top-8 100% GPU-only Zero-Sync**! |
| **PLE / Engram (`layers.1.ple.*`, Camada 1 0-indexed)** | `128` shards `ngram_embedding.shard_0..127.weight` `BF16 [1250028, 128]` (`160.003.584 × 128 = 20,48B`), `layer_multipliers [3] I64`, `ngram_heads_{offsets,vocab_sizes} [16] I64`, `key_proj [8192, 2048]`, `value_proj [2048, 2048]`, `conv1d [8192, 1, 4]`, `norm_{key,query,conv} [8192]` | **`128` dims = exatamente `2` blocos Block-64 (`20 B/linha` em `E8 1,25 bpw`)!** Total = **`3,200 GB`** em `"SCARENG1"` 64-bit; cada token lê **`16 × 20 B = 320 BYTES`** na CPU via `mmap(MADV_RANDOM)` em `< 2 µs` (`0` pinning GPU)! |
| **`embed_tokens` & `lm_head`** | `BF16 [248320, 2048]` cada (`1,017B` total, `untied`) | `INT4_BLK64` (`0,54 GB` total); `lm_head` usa `SCAR_METAL_GEMM_MAX_O_TILES = 65535u` (`970` tiles). |
| **MTP & Vision Tower (`model.visual.*`, `mtp.*`)** | Descartados na v1 (economia imediata de `~5 GB`) | Reativáveis na v2 sem quebrar o formato `SCARQW41`. |

---

## 2. Contrato DRY-First (Etapa 1 Obrigatória — 10 Correções P0 Integradas)

### 2.1 Reuso Obrigatório do Que Já Existe em `native/` (Zero Bypass)
- `ScarMetalZeroCopyFile` multi-janela `<= min(maxBufferLength/2, 2 GiB)` (`scar_metal_loader.h:374-759`)
- `scar_metal_encode_oblique_proj_into` Zero-Sync (`scar_metal_loader.h:287-367`)
- `E8-MultiShell` `{0.50, 0.8125, 1.125, 1.625}` (`scar_math_2e_core.inc:68-88, 1545-1964`) e `scar_op_e8_shells_offset` / `scar_e8_ms_validate_codes_le240` (`scar_operator_core.h:360-407`)
- `cuda_wy_{fwd,bwd}_scan(..., is_mh=1)` (`scache_uscar_rrr.cu:1165, 2425`) e `k_uscar_v2_query_o1` (`scar_infer_shaders.metal:3708`, `D=2048` fast path)
- `msl_tsallis15_bisect_tau_generic` + `msl_tg_tsallis15_select_qmc_u32` (`scar_infer_shaders.metal:956-1169`), `scar_forensic_longest_common_substring_c99` (`scar_api.h:737`), `scar_build_harmonic_unit_frame_f32` (`scar_model_layout.h:432`), `scar_equilibrate_amax_2e_f16` (`scar_operator_core.h:123`)
- Lei 1 (`scar_spans64_verify_disjoint`, `scar_seal_header64_crc32`, `scar_ld_*`) e Lei 10 (`scar_open_unique_tmp_fd`, `scar_write_buffer_atomic`, `scar_file_is_absent_enoent`, `scar_paths_may_alias`).

### 2.2 Extensões Canônicas da Etapa 1 (Sem Colisões e Respeitando Teto `44 KiB` de `cat_d1`)
1. **`native/include/scar_math_2e_core.inc` (`cat_d2_sci2d_nd_codecs.md` — NUNCA inflar `cat_d1`!):**
   - `SCAR_SCI2D_CODEC_INT4_BLK64        = 2u` (`code_stride = 32 B` por Block-64)
   - `SCAR_SCI2D_SUBFLAG_FP16_SCALES     = 0x0400u` *(0x0200u já é `BLOCK_MEAN_F16`!)*
   - `SCAR_SCI2D_SUBFLAG_E8_MULTISHELL   = 0x0800u` (`shells_u16` co-locado em `codes_offset + align64`)
   - `SCAR_SCI2D_SUBFLAG_INT4_SCAR       = 0x1000u` (`INT4-B64` + `FP16` scales co-locados em `ta`/`tb`; `TB` transposto `[r_s, rows]`)
   - `SCAR_SCI2D_SUBFLAG_FWHT_WIDE       = 0x2000u` (`1024` se `cols % 1024 == 0`, `512` se `cols % 512 == 0`; falha se `cols % 512 != 0`)
   - `SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16  = 0x4000u` (mutuamente exclusivo com `ROW_SPIKE_CSR`, reutilizando `reserved[5]` + `num_spikes = K`)
   - `SCAR_SCI2D_SUBFLAG_KNOWN_MASK      = 0x7FFFu`
   - `SCAR_MOE_MAX_TOPK                  = 8u` *(mantém `SCAR_MOS_MAX_TOPK = 4u` intacto!)*
   - `SCAR_QW4_VACUUM_TOKEN_SENTINEL     = 0xFFFFFFFFu`
   - Helpers compartilhados `scar_core_sci2d_code_stride`, `scar_core_sci2d_fwht_wide_width`, `scar_core_int4_blk64_row_bytes`, `scar_core_engram_ngram_hash_u64`.
2. **`native/include/scar_containers.h` + `native/src/c99/` (`cat_f_containers_law1.md`):**
   - `"SCARQW41"` (`ScarQw4HeaderV1` 64B + `ScarQw4TensorDescV1` 64B + `ScarMoeExpertEntry` 16B dentro de `LayerMoESlab`, padding final `16 KiB` para Zero-Copy Metal, `uint32_t vocab_size/tensor_id`, `uint64_t` offsets).
   - `"SCARENG1"` (`ScarEngramHeaderV1` 64B, 100% `uint64_t` counts/offsets para `160M × 128` em `E8 1,25 bpw`, `20 B/linha` = `3,200 GB`).
   - `"SCARBPE1"` (`ScarBpeHeaderV1` 64B, IDs estritamente `uint32_t`, vocabulário + tabela de merges `64B-aligned` + `CRC32`).
   - Leitor `safetensors` C11 puro (`scar_safetensors.c`, `mmap`, parser rígido sem lib JSON, validação Lei 1 via `scar_spans64_verify_disjoint` + `BF16 -> FP32` exato).
   - `scar_scientific_2d.c`: atualizar `scar_block_view_v6_bind` (`spans[16]`, branching `FP16_SCALES`, `E8_MULTISHELL`, `INT4_SCAR`, `COL_SPIKE_FP16`, `CODEC_INT4_BLK64`) + `scar_sci2d_pack_precomputed_to_buf`.
3. **`native/include/scar_gpu_abi_structs.inc` (`cat_e2_gpu_abi_cuda_engines.md`):**
   - `ScarGpuBlockGemvParams`, `ScarGpuMoeRouteParams`, `ScarGpuDeltaNetStepParams`, `ScarGpuEngramFuseParams`, `ScarGpuQw4SampleParams` (todos alinhados a 16B com `static_assert`).

---

## 3. Matemática do Transplante `10× QSA → SCache O(1)` (Correções P0 do Desafiante)

1. **Geometria & Norma:** `d_bus = d_key = 2048, H = 32 × 64`, **`W_O [2048, 2048]` fora de `zero_preserving_sat`** com escala irrestrita (`INT4_BLK64`/`FP16`) para casar com $\|y_{\text{QSA}}\|_2 \approx 45,25$.
2. **Sinal `surp` por Inovação + `w_sal [2048]`:** derivado do resíduo WY $e_t = \|v_t - \gamma W_{t-1} k_t\|_2$ + gate linear `w_sal`, acionando `BiorthogonalDualWheel` apenas nos `~5–15%` de tokens informativos.
3. **`SlidingRing` com `Tsallis-1.5` (`Entmax-1.5`) + `sal_decay >= 0.9995f` + $\alpha_{t,g}$ desacoplado de $\beta_{t,g}$:** elimina afogamento `60:1` de agulhas sob chaves anisotrópicas e preserva fatos em `128k`.
4. **Warm-Start `RoPE` + `NoPE` (`75%` NoPE!):** reagrupar pares `RoPE` (`64` dims) de alta → baixa frequência nas cabeças rápidas $\tau_g \in [4..18]$ e mapear as `192` dims `NoPE` nas cabeças semânticas lentas $\tau_g \in [1024..8192]$ + SVD de `W_O` + quebra de simetria via `scar_build_harmonic_unit_frame_f32` (Zero-Gaussiana).
5. **Cascata *Quantize-As-You-Go* (`L0 → L39`) + *Residual Trajectory Pulling*:** quantizar `E8-MS` **antes** de cada estágio `SCache`, treinando em 2 fases CUDA (`15M` tok `WY` puro `~35 min` + `2M` tok `Ring+Biorth` `B=32..64` `~45 min`, streaming camada-a-camada sobre `Qwen4-35B-A3B-FP8` em `< 10 GB` VRAM na A100 40GB!) com alvo $\text{QSA}_{\ell_i}(X^{\text{teach}}) - \lambda_{\text{pull}}\delta_{\ell_i}$ + âncora local do roteador MoE (`0,52M` params), 100% Zero-Autograd / Zero-STE.
6. **Metal M2 Pro 16 GB:** `grid = (H=32)` no MH-WY + `simdgroup`-por-slot coalescido + Ring/Biorth `FP16` + `1 MTLCommandBuffer`/token + `LayerMoESlab` GPU-only + pré-fetch Engram CPU (`320 B/tok`) → **`~55–75 tok/s` constantes até `1M+` tokens**, **`8,4–10,5 GiB` RSS**, **`0 B` swap**, **`delta_bytes == 0`**, **GDPR `< 100 µs`**.

---

## 4. Marcos Fail-Fast, QA Gates & Planos B

| Marco | Entregável Principal | Critério **GO** | Plano B / Contingência |
| :--- | :--- | :--- | :--- |
| **Marco 0a** *(Feito)* | Spec real `config.json` + headers `safetensors` + plano auditado 4 papéis | 100% dos shapes, `hc_count=4`, `PLE` `L1`, `75% NoPE` travados | — |
| **Marco 1** *(Local, 0 GPU)* | Fundação DRY-First (`SC2DSCAR v2` `0x0400..0x4000`, `"SCARENG1"`, `"SCARQW41"`, `"SCARBPE1"`, `safetensors` C11) + testes adversariais Lei 1/8/10 | `verify_native_gates.sh --full` 100% PASS, `3/3 CLEAN_ZERO_BUGS`, `.scarbpe` bit-exato | Subir top-10% n-grams quentes de `engram_l2` para `INT4_BLK64` se cos `< 0.94` |
| **Marco 0b** *(Colab A100 2–3h)* | Prova de Vida do transplante em **1 camada QSA (`L19`)** | `ΔPPL <= +0.25`, `KL <= 0.08`, cos `>= 0.96`, mini-NIAH `16k >= 90%` | Acionar **B1** (`8+2` âncoras `K4/V2` = `52 MB` a `128k`) ou **B2** (`biorth 256` + `.uscar v2` inline) |
| **Marco 2** *(Colab A100)* | Paridade `BF16/FP8` 1:1 + calibrador CUDA `E8-MS` (`Top-64` rápido → `256 Full`) | `cos >= 0.9999` (`BF16`); `E8-MS` `ΔPPL <= +0.35`, `Core <= 8.2 GiB` | **B3:** MVP `Top-128`/`Top-64` se orçamento de tempo/RAM apertar |
| **Marco 3** *(Colab A100)* | Transplante progressivo `1 → 3 → 6 → 10` camadas `QSA → SCache O(1)` | `10/10` `delta_bytes == 0`, `ΔPPL <= +0.95`, `NIAH 4k/32k/128k >= 95/85/75%`, `GSM8K >= 85%` ref | **B2** ou **B1** conforme curva de NIAH `k=1..10` |
| **Marco 4** *(Local M2 Pro)* | Runner `scar_qwen4_metal` Zero-Sync + Demo GDPR `.uscar v2` + Placar QA | `>= 25 tok/s` (alvo `55–75`), `Peak Dirty RAM < 12 GiB`, `0%` CJK bleed, GDPR `< 100 µs`, `3/3 CLEAN_ZERO_BUGS` | `madvise(MADV_DONTNEED)` no Engram frio ou variante *Lite* |
