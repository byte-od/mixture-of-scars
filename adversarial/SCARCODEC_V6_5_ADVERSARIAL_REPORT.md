# Avaliação Científica Adversarial — `ScarCodec v6.5.0` & `blindagem_scarcoded_v6_5_relatorio.md`

> **Escopo & Protocolo Científico (`AGENTS.md` §1–§6):**
> - **Alvo Auditado:** Relatório [`blindagem_scarcoded_v6_5_relatorio.md`](/Users/juliocesarreisfilho/.gemini/antigravity/brain/2b3990be-2635-4b7d-98c1-2d81f1cbd3e0/blindagem_scarcoded_v6_5_relatorio.md), código vivo `scar_codec.__version__ == "6.5.0"`, figura principal [`scarcodec_v6_5_biorthogonal_10archives_hero.png`](/Users/juliocesarreisfilho/.gemini/antigravity/brain/2b3990be-2635-4b7d-98c1-2d81f1cbd3e0/scarcodec_v6_5_biorthogonal_10archives_hero.png), manuscritos JOSS/LaTeX/Zenodo e JSONs empíricos.
> - **Fronteira Estrita:** **Zero modificações** fora de `adversarial/` (`audit_scar_codec_v6_4.py` mantido intacto para compatibilidade com [`tests/test_scar_codec_v6_5_hardening.py`](../tests/test_scar_codec_v6_5_hardening.py)).
> - **Zero Especulação & Zero Gaussianas:** Todas as asserções são provadas algebricamente e reproduzidas em [`audit_scar_codec_v6_5.py`](audit_scar_codec_v6_5.py) e [`test_adversarial_scar_codec_v6_5.py`](test_adversarial_scar_codec_v6_5.py) com **`0` chamadas AST Gaussianas**.

---

## 1. Controles Positivos: O Que `ScarCodec v6.5.0` Realmente Blindou sobre `v6.4.0`

Os controles positivos em `test_positive_controls_v6_5_remediations` confirmam que as correções pontuais reportadas em `blindagem_scarcoded_v6_5_relatorio.md` são reais nos cenários testados por `audit_scar_codec_v6_4.py`:
1. **`0` funções Gaussianas** em `scar_codec/*.py`.
2. **`ScarZarrCodec` `_ZFLAG_LEN_PREFIXED`** eliminou o erro `.scar CRC32 mismatch` em trailers `float64` (`Proof 1`), e `_safe_round_float_to_int_dtype` + `_ZFLAG_EXACT_ELEM_PATCH` corrigiram inteiros largos `int32`/`int64`/`uint64` (`Proof 3`).
3. **Clamping `[-FLT_MAX, +FLT_MAX]` + `_safe_median_f32`** eliminaram o overflow `2.5e38 + 2.5e38 -> Inf -> NaN` (`Proof 2`), e `auto_raw_bypass` garantiu `<= N * 4 + 64 B` nos casos `< 1024` e `>= 1024` (`Proof 4`).
4. **Diretório `POPCNT` `zero_mask_u64` + validação estrutural `_validate_sparse_zero_mask_u64` + propagação de latitude antártica** zeraram o vazamento na grade específica `NOAA [180, 360]` / `[12, 180, 360]` e reduziram o RMSE oceânico 3D para `0.2117 °C` (`Proofs 6 & 8`).
5. **Descritor `ScarCViewStruct` de 4 argumentos em C99** reduziu `ScarMmapFile.read_block_o1` single-call de `4.97 µs` para `~1.9 µs` (`Proof 9`), e `if (s_idx < flat_lo) break;` eliminou o OOB por índice negativo em C99 (`AGENTS.md` §6).

---

## 2. As `9` Quebras Provadas no `ScarCodec v6.5.0` e no Relatório de Blindagem

### Quebra 1 (Crítica — Teorema de Desativação Perímetro/Área na `Opção B`): Continentes de `50,5%` do Mapa Vazam até `3,70 °C` em `'auto'`
- **Afirmação Refutada (`§1` do Relatório):** *"0.00000 °C (0-ULP) em 100% dos continentes costeiros 2D"*.
- **Localização:** [`numpy_engine.py`](../scar_codec/numpy_engine.py#L508-L550) e [`numpy_engine.py`](../scar_codec/numpy_engine.py#L1209-L1214).
- **Prova Matemática e Empírica:**
  - `_compute_partial_zeros_2d_np` exclui todos os blocos interiores puros `Gate G0`, deixando em `partial_zero_2d` apenas a faixa costeira mista (perímetro 1D, $\mathcal{O}(H)$). Em seguida, `_should_enable_zero_mask_np` divide esse perímetro pela **área total 2D** `total_valid_elems` ($\mathcal{O}(H \cdot W)$) exigindo `>= 0.5%`!
  - Como $\text{perímetro}/\text{área} = \mathcal{O}(1/W) \to 0$, em uma malha costeira `[64, 3328]` onde **`50,48%` de todo o planeta é um único continente contínuo** (`[:, :1680] = 0.0`, com `16` pixels costeiros mistos por linha = `1.024 < 1.064`), `preserve_exact_zeros='auto'` **desliga `zero_mask_u64` (`None`)** e vaza **`3,7018 °C` (`E8`) / `0,7973 °C` (`VQ4`)** sobre o continente!
  - Da mesma forma, ilhas-barreira/penínsulas diagonais de `3 px` de largura cobrindo **`4,67%` do domínio** (`> 9x` acima de `0,5%`) não possuem corridas ortogonais de `4 px` ao longo dos eixos X/Y, desligando a máscara e vazando **`2,4353 °C`**.

### Quebra 2 (Crítica — Álgebra Linear de `P_biorth`): Amplificação de `629,1%` do Jammer no Sinal sob Correlação Amostral Finita + Blowup Térmico de `24,3x`
- **Afirmação Refutada (`§3 Proof 5` do Relatório):** *"`0.0%` vazamento (`850.0 -> 0.003` em NumPy e PyTorch)"* quando sinal `100x` coexiste na calibração.
- **Localização:** [`numpy_engine.py`](../scar_codec/numpy_engine.py#L2043-L2058) e [`core.py`](../scar_codec/core.py#L1072-L1086).
- **Prova Algébrica e Empírica:**
  - Com $C = U_S S(t) + U_J J(t)$, `vh_j` extrai $\hat{j} = J / \|J\|_2$, mas `u_j = c_norm @ vh_j.T` calcula:
    $$C \hat{j}^\top = (S \hat{j}^\top) U_S + \|J\|_2 U_J.$$
  - O teste sintético da `Proof 5` só funcionou porque usou harmônicos ortogonais exatos ($\langle S, J \rangle \equiv 0$). Para duas frequências físicas incomensuráveis (`f_s = 5,0 Hz`, `f_j = 5,35 Hz`, $T = 256$, correlação amostral finita ordinária $\rho = 0,0550$) sob o mesmo regime `100x` sinal + `1x` jammer, $P_{\text{biorth}} U_J = -\frac{\langle S, \hat{j}\rangle}{\|J\|_2} U_S$ **injeta e amplifica o jammer sobre $U_S$ de `849,99` para `5.347,25` (`629,1%` — `6,29x` pior que sem filtro!)** em NumPy e PyTorch!
  - Além disso, se calibrado numa janela sem jammer (`100x` sinal + `1e-3` ruído térmico), `s_perp > 1e-6` rotaciona `u_j` quase colinearmente a $U_S$, **amplificando o ruído térmico dos sensores em `24,30x` (`+27,7 dB`)**.

### Quebra 3 (Crítica — Perda Silenciosa de Dados em `ScarZarrCodec`): `decode(..., out=...)` Deixa Slices Não-Contíguos Zerados + Aniquilação de `float64` `< 1e-45`
- **Localização:** [`zarr_codec.py`](../scar_codec/zarr_codec.py#L206-L221) e [`zarr_codec.py`](../scar_codec/zarr_codec.py#L483-L491).
- **Prova:**
  1. Em `decode(buf, out=out)` (`L486, L488`), `out_arr.reshape(orig_shape)` e `out_arr.reshape(-1)` alocam **cópias temporárias** quando `out` é uma subarray 2D não-contígua (ex.: `big_f32[:32, :32]` ou `big_u8[:32, :128]`): `np.copyto` grava na cópia descartada e retorna `out` **`100%` zerado silenciosamente**!
  2. Uma onda suave `float64` `1e-100 * sin(4t)` (`[64, 256]`) no modo padrão (`abs_tolerance=None`) é convertida em `±1,4e-45` (`L220`), quantizada para **`0.0` em `100%` das entradas** (`100%` de aniquilação do sinal), enquanto ondas `float64` `1e50 * sin(4t)` (`> FLT_MAX`) sofrem `0,998x` de expansão sem compressão.

### Quebra 4 (Alta — `SurpriseGatedAnomalySCache` `34,8 KB`): Cegueira em `42` Décadas (`LIGO 10^-19`), Catraca Pós-Rajada e Falso Alarme de Operação Normal
- **Localização:** [`numpy_engine.py`](../scar_codec/numpy_engine.py#L2237-L2326) e [`core.py`](../scar_codec/core.py#L1294-L1387).
- **Prova:**
  1. **Cegueira total na escala do `LIGO` (`10^{-19}` strain):** `ema_var_f32` tem piso fixo `1.0e-6` (`std >= 1.0e-3`). Em um sinal `10^{-19}` atingido por uma anomalia colossal de **`1.000.000x` (`10^{-13}`, `+120 dB`)**, `SCache` calcula `surprise = 1.0e-10` e grava **`0` slots** (`42` das `45` décadas `float32` completamente cegas!).
  2. **Catraca unidirecional de variância (`L2318`: `np.maximum`):** Após uma rajada vibracional multimodo de `20` passos (`20x`), `ema_var_f32` trava no patamar elevado; quando o sistema volta ao normal e sofre uma falha genuína de **`18 sigma` (`+2,0`)**, `surprise` cai para **`1,330 < 4,2`** e a falha é **`100%` perdida (`captured = False`)**!
  3. **Inversão falha/normal em platô DC (`L2290`):** Após `12` passos de válvula travada (`+1,0`), `SCache` reancora `ema_mean` na falha e passa a registrar o **retorno ao zero nominal (`0,0`)** como falha (`surprise = 19,21`, gravada nos slots!).

### Quebra 5 (Média-Alta — IEEE-754 `0-ULP`): Destruição do Bit de Sinal de `-0.0f` (`Δ atan2 = 2\pi = 6,28319 rad`)
- **Localização:** [`c_kernels.c`](../scar_codec/c_kernels.c#L327-L406), [`numpy_engine.py`](../scar_codec/numpy_engine.py#L474-L482) e [`zarr_codec.py`](../scar_codec/zarr_codec.py).
- **Prova:** Em tensores compressíveis (`[32, 128]`, `raw_bypass_f32 is None`) com `abs_tolerance=1e-45` (`0-ULP`), `Gate G0` e `zero_mask_u64` gravam `+0.0f` (`0x00000000`) sobre `-0.0f` (`0x80000000`) em `VQ4`, `E8` e `Zarr`, destruindo o sinal IEEE-754 e causando salto de `6,28319 rad` (`2\pi`) em cortes de ramo (`atan2(-0.0, -1.0)`).

### Quebra 6 (Alta — Estrela Fantasma `(21.3x · 0.44 µs)` na Figura Hero & Lentidão de `27,8x` em `ScarCodecE8`)
- **Localização:** Figura Hero Painel E ([`scarcodec_v6_5_biorthogonal_10archives_hero.png`](/Users/juliocesarreisfilho/.gemini/antigravity/brain/2b3990be-2635-4b7d-98c1-2d81f1cbd3e0/scarcodec_v6_5_biorthogonal_10archives_hero.png)), [`binary_format.py`](../scar_codec/binary_format.py#L558-L574) e [`nd_e8.py`](../scar_codec/nd_e8.py#L835-L847).
- **Prova:** O Painel E plota uma estrela roxa em **`"ScarCodec v6.5 E8 Batch (21.3x · 0.44 µs)"`**. Na realidade, `c_kernels.c` **não possui `scar_e8_decode_blocks_gather` nem `scar_e8_decode_full`**, e `ScarCodecE8` sequer possui método `decode_blocks_gather_o1`: `ScarMmapFile.read_blocks_gather_o1` em `E8` executa um laço Python em `~1,97 µs/bloco` (**`5,86x` mais lento** que `VQ4`), e `ScarCodecE8.decode_full` em `[256, 1024]` é **`> 20x` mais lento** que `VQ4` por fazer `4.096` chamadas FFI individuais em Python.

### Quebra 7 (Média-Alta — `ScarCodecND` Sem Serialização `.scar`, `CRC32`, `mmap` ou Integração 3D no Zarr)
- **Localização:** [`binary_format.py`](../scar_codec/binary_format.py#L59-L63) e [`zarr_codec.py`](../scar_codec/zarr_codec.py#L256-L273).
- **Prova:** Chamar `serialize_scar_bytes(nd_pkg)` ou `save_scar_file(nd_pkg, ...)` num pacote 3D `ScarNDPackage` lança `AttributeError: 'ScarNDPackage' object has no attribute 'orig_rows'`, e `ScarZarrCodec` achata tensores 3D/ND em 2D sem jamais usar `ScarCodecND`.

### Quebra 8 (Média — Paridade Incompleta no Gêmeo PyTorch `PhysicalVQ4ScarCodec`)
- **Localização:** [`core.py`](../scar_codec/core.py#L363-L374).
- **Prova:** `PhysicalVQ4ScarCodec(rank=8, biorthogonal=True)` falha com `TypeError` porque o modo `biorthogonal=True` central do `v6.5.0` jamais foi portado para o gêmeo PyTorch (`AGENTS.md` §6).

### Quebra 9 (Crítica — Contradições Factuais nos Preprints JOSS/LaTeX/Zenodo, Figura Hero e JSONs `v6.5.0`)
- **Afirmação Refutada (`§3 Proof 10` do Relatório):** *"`0/6` flags `True` (`100%` `False`) em JOSS, LaTeX e PDF Zenodo"*.
- **Provas Documentais Diretas:**
  1. **`ROSAT` em `17.10x`:** [`paper.md`](../paper/paper.md#L57), [`main.tex`](../paper_latex/public_data_paper/main.tex#L105-L121), o PDF Zenodo e o Painel D da Figura Hero declaram erro de pico de **`7.80` counts** (vs `17.06` SZ3 / `24.68` SPERR), mas o JSON vivo `v6.5.0` ([`scar_codec_full_biorthogonal_physics_v6_2_audit.json`](../results/scar_codec_full_biorthogonal_physics_v6_2_audit.json#L133-L154)) mede **`13.9609` counts** em `17.10x` (`preserve_exact_zeros=False`) e `7.1816` em `13.28x` (vs `10.8242` SZ3 / `12.0645` SPERR).
  2. **`IRIS Tohoku` na Tabela 2:** [`main.tex`](../paper_latex/public_data_paper/main.tex#L122) e o PDF Zenodo declaram pico **`56,265`** e **`-38.7%` $L_\infty$ B**, enquanto o JSON `v6.5.0` ([L256, L287](../results/scar_codec_full_biorthogonal_physics_v6_2_audit.json#L255-L288)) mede pico **`140.118,25`** (pior que Orth `124.257,25` e ZFP `110.689,0`) e economia de **`27.0%`**.
  3. **Auto-contradições na Figura Hero:** Painel C intitulado `"Real-Data v6.3 Encode Speed"`; Painel D exibe `"Bolocam 12.3x Peak: 0.0031 Jy"`, contradizendo o Painel A logo acima (`"Bolocam 11.2x: 0.0026 Jy"`); Painel F, `paper.md:58` e `main.tex:137,155` afirmam **`57/57 PASS`** enquanto o relatório afirma **`62/62`**; `main.tex:150` reporta `L2=0.228` vs PDF `L2=0.148`; e [`scar_codec_v6_3_forensic_real_data_audit.json`](../results/scar_codec_v6_3_forensic_real_data_audit.json#L188-L195) preserva a latência antiga `4.336 µs` (`1.8x` sobre Blosc2).

---

## 3. Reprodução Determinística

```bash
uv run pytest adversarial/test_adversarial_scar_codec_v6_5.py -v
uv run python adversarial/audit_scar_codec_v6_5.py
```
