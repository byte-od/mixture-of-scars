# Reavaliação Científica Adversarial — `ScarCodec v6.4.0`

- **Alvo Auditado:** `scar_codec` (`__version__ == "6.4.0"`)
- **Suíte Reprodutível (`0` Gaussianas, `AGENTS.md` §5):**
  - Motor de auditoria: [`audit_scar_codec_v6_4.py`](audit_scar_codec_v6_4.py)
  - Suíte `pytest` (`11/11` provas determinísticas em `~1.7s`): [`test_adversarial_scar_codec_v6_4.py`](test_adversarial_scar_codec_v6_4.py)
  - Telemetria JSON verificada: [`results/scar_codec_v6_4_adversarial_telemetry.json`](results/scar_codec_v6_4_adversarial_telemetry.json)

---

## 1. Controles Positivos: O Que o `ScarCodec v6.4.0` Realmente Corrigiu (`13/14` Falhas do `v6.3.0`)

A execução direta da suíte antiga ([`test_adversarial_scar_codec_v6_3.py`](test_adversarial_scar_codec_v6_3.py)) contra a `v6.4.0` derrubou `13` das `14` provas de falha anteriores, confirmando engenharia real (sem fachadas):

1. **Conformidade `AGENTS.md` §5 (`0` Gaussianas):** Varredura AST em `scar_codec/*.py` confirma `0` chamadas a `randn`, `standard_normal`, `normal_` ou `erf` (projeção harmônica quadrática determinística em [`numpy_engine.py`](../scar_codec/numpy_engine.py) e [`core.py`](../scar_codec/core.py)).
2. **Escala `2^E` em `float64` + Spikes `float32` em Faixas Moderadas:** Clamping do expoente em `[-126, 126]` eliminou o `NaN` em `1e-36` (`0` `NaN`s); `FLAG_F32_SPIKES` resolveu o contraste intra-bloco `200–220 dB` (`array_equal == True` em `0-ULP`), `29` décadas `[1.5e8, 1e-21]` e a não-associatividade em `+273.15 K`; índices `int64` (`FLAG_SPIKE_IDX_I64`) suportam malhas `> 2GV`.
3. **Máscaras `NaN` Lossless em FITS & `zero_fiber_u64` Estático em 3D:** `spitzer_irac.fits` (`3` `NaN`s) e `gc_bolocam_gps.fits` (`20,399` `NaN`s) codificam diretamente com preservação exata de `NaN` (`FLAG_HAS_NAN_MASK`); `zero_fiber_u64` zerou `100%` dos continentes estáticos no cubo 3D `NOAA OISST` (`0.0000 °C`, `ocean RMSE = 0.2255 °C`); `Gate G0` zerou os `43` blocos interiores puros de `64` pixels na Eurásia em 2D.
4. **Paridade Bit-a-Bit C99/NumPy, `pthreads` POSIX e Segurança de Containers:** `-ffp-contract=off` + acumulação sequencial `INT4` atingiram `max_diff = 0.0` entre C99 e NumPy e `0.0` de divergência em empates Conway–Sloane $E_8$; pool `pthread.h` adicionado para Linux; guarda `(uint64_t)off < 64ULL` + `_validate_spike_indices` bloquearam corrupção de pilha; `verify_crc=True` por padrão em `ScarMmapFile`, header+body `CRC32` em `.sfield.scar` `v8` e wrapper `SZR6` autenticado; kit Zenodo `v3.0` íntegro em `SHA-256`.
5. **`SCache` (`34,816 B`) Sem RAM Morta (`0.0%`) e Cholesky C99:** `slot_keys_f16` (subespaço SVD com shrinkage) e `recent_ring_f16` passaram a operar ativamente, warmup de Welford em `step=0` suporta `+273.15 K`, `slot_vals_f16` normalizado evita overflow `FP16` em choques `10^5`, a consulta caiu para `~12.4–13.2 µs` (vs. `31.2 µs` `FD`), e as tautologias sintéticas de mistura de slots foram removidas do benchmark.

---

## 2. Dez Novas Quebras Adversariais e Contradições Provadas no `ScarCodec v6.4.0`

### Prova 1 — Crash Determinístico de `CRC32` no `ScarZarrCodec` para `float64` (`_ZFLAG_F64_PATCH`)
- **Localização:** [`scar_codec/zarr_codec.py:164-168, 209-210`](../scar_codec/zarr_codec.py#L164-L210) e [`scar_codec/binary_format.py:248-251`](../scar_codec/binary_format.py#L248-L251).
- **Causa-raiz:** Quando `arr.dtype == np.float64`, `abs_tolerance` exige patch residual `<u8 + <f8` (`_ZFLAG_F64_PATCH`) e o chunk é compressível (`len(scar_blob + extra_patch) <= len(raw_bytes)`), `encode()` concatena `body = scar_blob + extra_patch`. No `decode()`, `body_mv` inteiro é passado a `deserialize_scar_buffer(body_mv, verify_crc=True)`, que calcula `zlib.crc32(mv[64:])` **incluindo `extra_patch`**. O teste oficial (`test_scar_codec_v6_4_hardening.py:55`) usou `[1, 64]` (`512 B`), caindo em `_ZFLAG_RAW_CHUNK` e deixando o ramo `_ZFLAG_F64_PATCH` (`L221–245`) como código morto jamais testado.
- **Prova empírica:** Em `[32, 64]` `float64` (`16,384 B` brutos -> `3,460 B` comprimidos) com `abs_tolerance=1e-12`, `zc.decode(zc.encode(z_f64))` **quebra em 100% das execuções** com `ValueError: .scar CRC32 mismatch: expected 0x562b1391, got 0x2e93c189`.

### Prova 2 — Violação Catastrófica de `5.0 × 10^38` no Modo `0-ULP` (`abs_tolerance=1e-30`) nos 4 Codecs
- **Localização:** [`scar_codec/numpy_engine.py:986-990`](../scar_codec/numpy_engine.py#L986-L990), [`scar_codec/nd_e8.py:445-449, 869-873`](../scar_codec/nd_e8.py#L445-L449), [`scar_codec/core.py:557-560`](../scar_codec/core.py#L557-L560).
- **Causa-raiz matemática:** A diferença entre dois `float32` finitos válidos de sinais opostos com $|x| > \frac{1}{2}\text{FLT\_MAX} \approx 1.7014\times 10^{38}$ (ex.: `-2.5e38` e `+2.5e38`) vale `-5.0e38`, que excede `FLT_MAX = 3.4028235e38`. Como o estágio `pre_spike` substitui `-2.5e38` pela mediana do bloco (`+2.5e38`), `rem_f64.astype(np.float32)` sofre overflow para `-inf`; o filtro `np.isfinite(v_f32)` descarta o spike e executa `break` em vez de saturar em `[-FLT_MAX, +FLT_MAX]` ao longo de 2 passos Sterbenz–Dekker.
- **Prova empírica (`abs_tolerance = 1.0e-30`, `raw_bypass_f32 == None`):**
  - `NumPyVQ4ScarCodec`: erro $L_\infty = \mathbf{5.0011 \times 10^{38}}$
  - `ScarCodecE8`: erro $L_\infty = \mathbf{5.0044 \times 10^{38}}$
  - `PhysicalVQ4ScarCodec` (PyTorch): erro $L_\infty = \mathbf{5.0000 \times 10^{38}}$
  - `ScarCodecND` (3D): erro $L_\infty = \mathbf{4.9992 \times 10^{38}}$
  Refuta diretamente a garantia de `0-ULP` nas `45` décadas de `float32` (`CHANGELOG.md:18`, `scar_codec/README.md:69`).

### Prova 3 — Corrupção Silenciosa de Inteiros Largos (`int32`/`int64`) e Complexos (`complex64`) no `ScarZarrCodec`
- **Localização:** [`scar_codec/zarr_codec.py:107-108`](../scar_codec/zarr_codec.py#L107-L108).
- **Causa-raiz:** `is_f64_exact` só protege `np.float64`; arrays `int32`, `uint32`, `int64`, `uint64` e `complex64`/`complex128` são convertidos silenciosamente para `float32` (`24` bits de mantissa).
- **Prova empírica (`abs_tolerance = 0.5`):** Contagens esparsas `[64, 64]` `int32` (`100,000,003`) comprimem para `4,240 B` e decodificam como `100,000,000` (**erro `3` = `6×` acima da tolerância**); `int64` (`2^40 + 777`) apresenta **erro `777` (`1,554×` acima da tolerância)**; `complex64` (`1 + 50j`) apaga silenciosamente `100%` da parte imaginária (`1 + 0j`, **erro `50.0`**).

### Prova 4 — Expansão de Tamanho (`2.78×` Abaixo de `1,024` Floats e `> 64 B` em `.scar` Acima de `1,024` Floats)
- **Localização:** [`scar_codec/numpy_engine.py:1060`](../scar_codec/numpy_engine.py#L1060), [`scar_codec/nd_e8.py:507, 944`](../scar_codec/nd_e8.py#L507), [`scar_codec/core.py:627`](../scar_codec/core.py#L627).
- **Prova empírica:**
  1. Para tensores `< 1,024` elementos (`[15, 64] = 960` floats = `3,840 B`), o bypass é desabilitado e `.scar` infla para **`10,688 B` (`2.783×` de bloat, razão `0.3593×`)**.
  2. Mesmo em `>= 1,024` elementos (`[32, 64] = 8,192 B`), o teste `pkg.physical_bytes() > raw_fp32_bytes` (`8,152 <= 8,192`) ignora o alinhamento de `64 B` das seções `.scar`, gerando `8,292 B` (**`+100 B` > `64 B`** prometidos em `CHANGELOG.md:18`). No modo padrão (`abs_tolerance=None`), `[16, 65]` (`4,160 B`) infla para **`7,296 B` (`1.75×` bloat)**.

### Prova 5 — Rotação de Subespaço no `BiorthogonalObliqueProjector` Quando Sinal-Alvo e Jammer Oblíquo Coexistem na Calibração (`101.09%` de Vazamento)
- **Localização:** [`scar_codec/numpy_engine.py:1438-1449`](../scar_codec/numpy_engine.py#L1438-L1449) e [`scar_codec/core.py:905-917`](../scar_codec/core.py#L905-L917).
- **Prova matemática e empírica:** Calcular `svd(calib_matrix)` *antes* de separar $\mathbf{U}_S$ força ortogonalidade entre os vetores singulares ($\mathbf{v}_1 \approx \mathbf{u}_S \implies \mathbf{v}_2 \perp \mathbf{u}_S$). Na geometria oblíqua canônica de `31.8°` ($\langle \mathbf{u}_S, \mathbf{u}_J\rangle = 0.85$), quando o sinal-alvo (`100×`) está presente junto ao jammer (`20×`) na calibração, `fit_from_interference_calibration` escolhe $\mathbf{v}_2 \perp \mathbf{u}_S$, resultando em $\mathbf{P}_{\text{biorth}}\mathbf{u}_J = \cos\theta\,\mathbf{u}_S = 0.85\,\mathbf{u}_S$: de `850.0` de jammer incidente em $\mathbf{u}_S$, saem **`859.267` (`101.09%` — amplificação líquida do jammer, `0%` de cancelamento)** tanto em NumPy quanto em PyTorch.

### Prova 6 — Agravamento do Vazamento Costeiro 2D (`14.73 °C` em `E8`, `83.08%` da Terra Contaminada) e Falha 3D em Máscaras Sazonais (`99.99%` Contaminado)
- **Prova empírica:**
  - No `NOAA OISST` 2D (`[180, 360]`), o isolamento `Gate G0` dos blocos interiores concentrou energia nos blocos costeiros mistos, elevando o vazamento térmico continental de `11.83 °C` (`v6.3.0`) para **`14.72788 °C`** em `ScarCodecE8` (**`83.08%`** dos pixels terrestres fora da Antártida diferentes de zero) e para **`5.0432 °C`** em `VQ4`.
  - No `ScarCodecND` 3D ([`scar_codec/nd_e8.py:731`](../scar_codec/nd_e8.py#L731)), `zero_fiber_u64` exige zero em *todas* as fatias temporais. Em uma faixa sazonal de gelo marinho (`0.0 °C` em `11/12` meses e `+1.2 °C` no verão), `zero_fiber` falha e corrompe **`99.99%`** das células zero nos `11` meses de inverno (`max_bleed = 0.55316 °C`).

### Prova 7 — Três Falhas Estruturais no `SurpriseGatedAnomalySCacheNumPy` (`v6.4.0`): Tempestade de Variância, Lockout Ortogonal e `32` `NaN`s no C99
- **Localização:** [`scar_codec/numpy_engine.py:1572-1592, 1625-1651, 1696`](../scar_codec/numpy_engine.py#L1572-L1696) e [`scar_codec/c_kernels.c:1186-1211`](../scar_codec/c_kernels.c#L1186-L1211).
- **Provas empíricas:**
  1. **Congelamento eterno de `ema_var_f32` sob aumento estacionário de ruído (`99.67%` falsos positivos):** Um degrau estacionário de ruído (`6.5×` sem mudança de média DC) mantém `surprise > 4.2` (nunca atualiza `ema_var_f32`) e `ac_rms > 2.2` (`0` re-ancoragens DC), disparando **`299/300` (`99.67%`) falsos choques permanentes**.
  2. **Derrota do anti-lockout Grassmanniano (`0%` de captura de falhas ortogonais inéditas):** Quando `48` modos distintos (`cos < 0.90`) ocupam os slots, uma falha inédita (`surprise = 9.185`) em um canal 100% ortogonal (`canal 55`) recebe `slot_idx = -1` (**`captured = False`**).
  3. **Divergência C99 vs. NumPy com `32` `NaN`s (`ridge_lambda <= 0.0` não validado):** `recall_from_partial_cue` não valida `ridge_lambda > 0.0`; com `ridge_lambda = 0.0`, o clamp `1.0e-7` da decomposição de Cholesky em C99 estoura `(float)rhs[i]` para `±Inf` e gera **`32` `NaN`s**, enquanto `use_c_accel=False` retorna `0` `NaN`s.

### Prova 8 — Regressões Reais de `biorthogonal=True` Dentro do Próprio JSON Oficial `v6.4.0`
Extraído diretamente de [`results/scar_codec_full_biorthogonal_physics_v6_2_audit.json`](../results/scar_codec_full_biorthogonal_physics_v6_2_audit.json):
- **`PhysioNet 64-Ch` (`N=27` anomalias reais):** `1-Slot Min-Heap` (**`0.99454`**) **supera** `Biorthogonal Dual SCache` (`0.98827`).
- **`MIT-BIH 119` (`N=321` PVCs reais):** `Frequent Directions` (**`0.98721`**) **supera** `Biorthogonal Dual SCache` (`0.98707`).
- **`NASA Space Shuttle` (`N=6` falhas raras `Class 6/7 BPV`):** `Frequent Directions` (**`0.68675`**) **supera** `Biorthogonal Dual SCache` (`0.62225`) por `+0.0645`.
- **`IRIS Tohoku` (`N=860` quadros sísmicos reais):** `Biorthogonal Dual SCache` cai para `cos = 0.06088` (abaixo do `Orthogonal SCache` `0.06425`) com erro relativo $L_2 = \mathbf{2.3376}$ (`1.96×` pior que `Orthogonal` `1.1932` e `2.34×` pior que prever zeros).
- **Degradação de pico e fusão LIGO com `biorthogonal=True`:** Piora o erro de pico top-32 em **`3.66×`** no `FCRAO 3D` (`0.1552 K -> 0.5687 K`, perdendo para `3D ZFP` `0.4555 K`), em **`2.03×`** no `MIT-BIH E8` (`1.0474 -> 2.1273 mV`), e reduz o cosseno do merger `LIGO GW150914` de **`0.78659` (`orth`) para `0.74173` (`biorth`)**.

### Prova 9 — Latência Unitária `ScarMmapFile.read_block_o1` (`4.97 µs`) é `11.85×` Maior que o Batch Gather (`0.419 µs`) e `2.75×` Mais Lenta que `ZFP` `4×64` (`1.81 µs`)
- Embora `scar_codec/README.md` passe a informar `4.7 µs` (1-call) e `0.42 µs` (batched), uma leitura aleatória unitária via `ScarMmapFile.read_block_o1` permanece **`2.75×` mais lenta** que `ZFP` em blocos justos `4×64` (`1.807 µs`), enquanto os manuscritos (`paper/paper.md`, `main.tex` e o PDF Zenodo `v3.0`) continuam anunciando `0.376 µs` (`25,991×` sobre `SPERR` monolítico) como leitura unitária.

### Prova 10 — Auto-Contradição Textual no PDF Zenodo `v3.0` Recompilado em `20/11` e Manuscritos JOSS/LaTeX Defasados (`v6.3.0`)
- [`paper/paper.md`](../paper/paper.md) e [`paper_latex/public_data_paper/main.tex`](../paper_latex/public_data_paper/main.tex) permanecem congelados na `v6.3.0`, citando splitting `FP16` (substituído por `float32`), `0.376 µs` unitário, `"guaranteeing zero mask bleed"` e os números sintéticos retratados (`0.99994`, `159x lower L2 error`).
- [`zenodo_deposit_scarcodec_v3_0/ScarCodec_v6_3_Biorthogonal_10Archives_Preprint_v3.0.pdf`](../zenodo_deposit_scarcodec_v3_0/ScarCodec_v6_3_Biorthogonal_10Archives_Preprint_v3.0.pdf), recompilado em `20/11/2026 03:16` por [`build_zenodo_scarcodec_v3_0_kit.py`](../scripts/build_zenodo_scarcodec_v3_0_kit.py#L202), injeta o novo JSON real no template textual da `v6.3`, imprimindo literalmente no Abstract:
  > *"lifts ... and NASA Space Shuttle fault recall from 0.7258 to **0.65170** (159x lower L2 error)"* — declarando uma **queda** de `0.7258` para `0.65170` como ganho de `159×`!
