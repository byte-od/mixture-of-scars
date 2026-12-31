# Runbook Colab — Reconversão Soberana `Qwen4-35B-A3B` (`Compact v3.1` Full-ZC Mac 16 GB, Zero-ABI)

> **Alvo Principal (`--preset compact-v3` — Padrão `Compact v3.1`, `--fresq` ativo por padrão):** gera em fluxo fechado camada-a-camada (*On-Policy `FreSQ`*) os dois containers **`Full-ZC` (`100%` residentes em RAM no Mac M2 16 GB, `0` swaps, `0` misses SSD, `~15,3–16,9 tok/s` `B=1` warm / pico `17,86 tok/s`!)** com `1.245 GiB` de backbone wired (`embed_tokens` `970 MiB` em `RAW_FP16` via `embed_host_pread` = `0 B` wired) e **100% Zero-Softmax / Zero-SiLU / Zero-Autograd / Zero-Gaussiana (`SCAR_ENABLE_V1=0`)**:
> - **`Vitória #1` (`qwen4_35b_compact_v3_vitoria1.qw4.scar`, `8.50 GiB` wired / `9.45 GiB` disco):** `Reverse Water-Filling` convexo 3-tier por slot individual com **Bug `B3` corrigido** (ledger exato `remaining_routed_bytes` camada-a-camada + `border_boost=1.25` em `L0..3, L38..39`, `E8H_12B` frio `<=25%`, `E8H_14B_PURE` base, `JOINT_RACE4_E8` com `CD-1` ativo em `gate_up` e `down_proj`!).
> - **`Vitória #2B-Pure` (`qwen4_35b_compact_v3_vitoria2b_pure.qw4.scar`, `8.14 GiB` wired / `9.09 GiB` disco):** `100% E8H_14B_PURE + SCALE_TILE512` (compartilha a mesma passada Mode-9 da `Vitória #1` com **zero retrabalho GPU**!).
>
> **Suporte Automático a Hardware (`--mode auto --expert-batch 0`):**
> - **Compact v3.1 (`--preset compact-v3` com `--fresq` ativo por padrão — A100 40 GB, A100 80 GB & G4 96 GB):** `--mode auto` seleciona automaticamente `--mode streaming` (`131.072` tokens, `seq_len=1024`, split 80/20 **por documento inteiro** em WikiText + GSM8K/MetaMath CoT + CodeFeedback/Python + 10 seeds C11/Rust/TS/SQL/TOML/JSON/PT-BR/`<tool_call>`/`<think>`) com **On-Policy `FreSQ`** (Pass 1 coleta Hessianas do aluno + âncoras do professor $\to$ empacota + **1-DOF `SRA` soberano via `Tsallis-1.5`** no roteador `MOE_GATE` do alvo primário $\to$ Pass 2 propaga `captured_h` via fechamento MLP quantizado sem mutar Dense/HC/PLE) e salva `final_head_tsallis15.pt` na Camada 39 para o Estágio 2B (`FINAL_NORM [2048]`)! Na A100 40 GB (`VRAM < 48 GiB`), `captured_h` (`~2.0 GiB`) fica em RAM CPU BF16 (`< 12 GiB` pico VRAM, Zero-OOM).
> - **Modo `full` sem `FreSQ` (`--no-fresq --mode full`, apenas A100 80 GB / G4 96 GB):** calibração teacher-forcing de 1 passada (`262.144` tokens, `seq_len=2048`).
> - **100% Selado em Lei 1 + CRC32 por `libscar_qw4.so` (`libscar_core` + `libscar_codec` + `libscar_qw4`, `SCAR_ENABLE_V1=0` fail-closed)** (estritamente fora de `native/`) e pareamento direto com seus `qwen4_35b_int4.eng.scar` (`3.58 GiB`) e `qwen4_35b.bpe.scar` já baixados no Mac!
>
> | Preset (`stage1_convert_apex.py`) | Status | Calibração Sensível ao Observador (`Qwen/Qwen4-35B-A3B`) | Alvo no Mac 16 GB |
> | :--- | :--- | :--- | :--- |
> | **`--preset compact-v3`** *(padrão v3.1)* | **Ativo (v3.1)** | **On-Policy `FreSQ`** (`131K` tokens doc-disjoint) + **Bug `B3` RWF Ledger** (`border_boost=1.25`) + **`CD-1` em Modes `{6, 7, 9}`** + **1-DOF `SRA` (`Tsallis-1.5`, zero Softmax)** + `H-5A/B/C-Schur/D` (`r=0, sp=0`) + **Stage-2B `FINAL_NORM [2048]` (`Tsallis-1.5` Fenchel–Young convexo)** | **`8.14–8.50 GiB` wired Full-ZC** (`0` swaps) |
> | **`--preset apex`** *(legado v2)* | **Arquivado** | `TWISTED_TRIPLE_E8` (`15.74 GiB`, modo `5` sob `V1=0`) — mantido apenas para auditoria comparativa | Parcial (LRU/streaming) |

---

## Célula 1A — Diagnóstico de Hardware & Dependências (`~45 s`, Bash)

```bash
%%bash
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv
free -h
df -h /content

pip install -q --upgrade xgrammar tiktoken safetensors accelerate datasets
pip install -q --upgrade git+https://github.com/huggingface/transformers.git
```

## Célula 1B — Montar Google Drive & Checar Cota Livre Pré-Voo (Python)

```python
import shutil
from google.colab import drive
drive.mount('/content/drive')

# Pré-voo obrigatório: >= 20 GiB para 1 alvo, >= 38 GiB para vitoria1 + vitoria2b-pure + destilados + cache!
du = shutil.disk_usage('/content/drive/MyDrive')
free_gib = du.free / (1024 ** 3)
print(f"[Drive] Espaço livre em MyDrive: {free_gib:.2f} GiB")
assert free_gib >= 20.0, f"Espaço insuficiente no Google Drive ({free_gib:.2f} GiB < 20 GiB mínimo)!"
if free_gib < 38.0:
    print("[Drive] AVISO: < 38 GiB livres; rode apenas 1 alvo (--codecs vitoria1) ou libere espaço antes do Estágio 2A!")
```

---

## Célula 2 — Clonar/Atualizar `mixture-of-scars`, Compilar `libscar_{core,codec,qw4}.so` (`CC=gcc`) e Rodar `--self-test` (`~15 s`, Bash)

```bash
%%bash
set -euo pipefail
cd /content
if [ ! -d mixture-of-scars ]; then
  git clone https://github.com/byte-od/mixture-of-scars.git
else
  git -C mixture-of-scars pull --ff-only origin main
fi

make -C /content/mixture-of-scars/native CC=gcc -j4 build/libscar_qw4.so

# Verificação obrigatória: paridade Triton FWHT-8 E8H + tf32x3 <-> C11 (< 5e-5), LDLQ Schur (< 2e-4),
# Cauchy-Schwarz CS(0.5,0.5)/(0.75,0.25), Spectral OAS, CD-1 monotônico, Schur-Hadamard SPD Cholesky 1e20,
# Onda 5 H-5A/B/C-Schur/D (r=0,sp=0) + ADV-1/2/3 + QO-5 + RWF 3-tier e Law-1 CRC32!
python3 /content/mixture-of-scars/colab/qwen4_apex/scar_codec_bridge.py
python3 /content/mixture-of-scars/colab/qwen4_apex/stage1_convert_apex.py --self-test
python3 /content/mixture-of-scars/colab/qwen4_apex/stage2a_distill_apex.py --self-test
```

---

## Célula 3 — Estágio 1 Analítico (`Compact v3` Onda 5): Gerar **`Vitória #1` (`8.50 GiB` wired)** + **`Vitória #2B-Pure` (`8.14 GiB` wired)** (Bash)

> **Arsenal Matemático Validado em Pesos Reais (C11, Zero-Gaussiano, Zero-STE, Zero-Softmax, Zero-SiLU):**
> 1. **`lm_head [248320×2048]` (`258.6 MiB`, `ADV-2` `dm["lm_head"]="cpu"` quando untied -> `+0.95 GiB` VRAM A100):** GPU `CS(0.75, 0.25)` + Pass-1 RMS-capped `INT4_BLK64` LDLQ (`damp=0.10, fb=off`, `row_chunk=16384` `ADV-3`) + Polimento Bilateral Schur–Hadamard SPD Cholesky (`+2.81 dB` ID / `+2.20 dB` OOD35 / `W-SNR=19.09 > 18.80` RTN / `p01_cos=0.99286`).
> 2. **Backbone Blindado & Onda 5 (`H-5A / H-5B / H-5D`, `1.245 GiB` wired, `-13.74 MiB` vs Onda 4 -> `~110` slots Mode-6 extras no RWF):**
>    - `embed_tokens` `RAW_FP16` (`0 B` wired via `embed_host_pread`); `FINAL_HC_{DOWN,UP}` + `L0 HC_{ATTN,MLP}_UP` blindados em `RAW_FP16` (`16 MiB`); `L1..39 HC_*_UP` (`cols=256`) em `coupled-2 INT4_SCAR r=8 + sp=8` com hooks `diag(H_hc)` (encodados em `dense_pool` sobrepostos à GPU);
>    - **`H-5A` (`Dense 40L`, `112` matrizes):** `81` Hessianas completas treino-only + GPU `CS(0.75, 0.25) INT4_BLK64 LDLQ (fb<=0.50) + OAS + Schur` (`r=0, sp=0`, **`+3.61 dB` ID / `+3.28 dB` OOD35 / `+1.90 dB` W-SNR**, `-11.76 MiB` wired, `-112 prep_scar/tok`);
>    - **`H-5B` (`HC_*_DOWN`, `80` matrizes `[256×8192]`):** GPU batched `Tile-Diag FWHT-1024 LDLQ` + `DiagLS` FP64 por coluna (`r=0, sp=0`, `0 B` RAM calib extra, **`+3.14 Hdiag / +3.12 OOD35 / +2.03 W-SNR`**, `-0.32 MiB` wired, `-80 spikes/tok`);
>    - **`H-5D` (`shared_expert.{gate,up,down}`, `120` matrizes):** `S_sh = c1_swiglu_2e_gpu * c1_logistic_2e_gpu` 100% soberano (zero HF SiLU/sigmoid!) + `SwiGLU D_e` exato em `H_sh_dn` + GPU `CS(0.75, 0.25) INT4_BLK64 LDLQ (fb<=0.50) + Schur` (`r=0, sp=0` nas 3 projeções; `shared.down` **`+7.53 dB` ID / `+6.14 dB` OOD35 / `+3.64 dB` W-SNR**, `-1.67 MiB` wired, `-40 prep_scar/tok` em `shared.down` / `-120` no total de `shared.*`).
> 3. **10.240 Experts Roteados (`r=0, sp=0`, 100% Zero-Softmax `Tsallis-1.5`):** `ADV-1` Firewall Frio unificado (`n_eff < 4 -> 0` + `~(n_eff >= 16) -> h_dn = s_med * I` antes de `SwiGLU D_e` & `CS-Ruiz` + `lam_eff = 1e6`) + `SwiGLU D_e` (`h_beta=-0.5`, Identidade — `P_π`/`S_σ` podados) + Equilibração Cauchy–Schwarz `CS(0.50, 0.50)` + `H_gu` destravado (`--damp-gu-frac 0.05`) sob **guarda dimensionalmente invariante `fb_mean <= 0.50` + teto por coluna escalado por `C/512`** + **Spectral OAS** + diagonal fria (`16 <= n_eff < 64`) + **Estágio 1.5A `Damped Block-8 CD-1` (`L->R`, `cd_damp=max(0.15, lam_eff)`, kernel Triton FWHT-8 `30×` em `gate_up_proj` + `down_proj`)** + **Estágio 1.5B Schur–Hadamard SPD Cholesky (`ridge=1e-2`, `damp_h=max(max(0.15, cd1_damp), lam_eff_gu)` em `gate_up_proj` e `damp_h=lam_eff_dn` em `down_proj`, guarda queda `W-SNR <= 0.15 dB`) em AMBOS `gate_up_proj` (`H-5C-Schur` `G_pol=8`, `+0.15/+0.16/+0.23 dB` em `66.7%` do modelo!) e `down_proj`** + **Deduplicação Mode-9 e fatiamento `sub_g` por codec** entre `vitoria1` e `vitoria2b-pure`!
> 4. **Checagem Obrigatória na Camada 0 (abortar cedo se houver anomalia):** confira na linha `[Stage 1] Layer  0/39 sealed` que **`gu[lam=... fbm<=0.500 iso=0]`**, **`dn[lam=... fbm<=0.500 iso=... diag=...]`**, **`CD1=gu:>0/dn:>0`** e **`Schur=gu:>0/dn:>0`** estão ativos e sem o alerta `WARNING L00: ... H_gu experts fell back to isotropic L=I!`.

```bash
%%bash
set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 /content/mixture-of-scars/colab/qwen4_apex/stage1_convert_apex.py \
  --preset compact-v3 \
  --codecs vitoria1,vitoria2b-pure \
  --rwf-target-wired-gib 8.50 \
  --drive-dir /content/drive/MyDrive/qwen4_compact_v3 \
  --purge-hf-cache

ls -lh /content/apex_out /content/drive/MyDrive/qwen4_compact_v3
```

---

## Célula 4 — Estágio 2A + Estágio 2B (`~2–4 min` na GPU, Zero Professor BF16): `FINAL_NORM [2048]` `Tsallis-1.5` Fenchel–Young + Pass 2A (`QO-5` `w_e^2` + `TILE512` `row_scale` 22-bit) + Pass 2B (`H-5D` `shared_expert.down_proj` Thin-SVD GCV + GPU LDLQ) (Bash)

> - Honra os limites exatos `val_start_idx` 100% disjuntos por documento do Estágio 1 (`0` vazamento treino/val!).
> - **Stage-2B (`FINAL_NORM [2048]`, `8 KiB` `RAW_FP32`, `100%` Zero-Softmax / Zero-Autograd):** otimizador analítico estritamente convexo `Tsallis-1.5` Fenchel–Young com curvatura exata $J_p = \operatorname{diag}(s) - \frac{s s^\top}{S}$ ($s = \sqrt{p_s}$) + temperatura escalar `beta` dobrada em `1 + w_fn` + gate estrito 3-vias `(base, scalar_beta, beta_plus_norm)` em `L_FY` *held-out* não visto!
> - **Pass 2A (`QO-5`):** ponderação `w_e^2` normalizada a RMS unitário + guarda Kish `n_eff_2a` (`+95%` queda de MSE não visto!).
> - **Pass 2B (`H-5D`):** absorção GCV FP64 thin-SVD re-encodada via GPU `quantize_int4_blk64_ldlq_gpu` sobre `H_sh_tr` treino-only + Kish `n_eff` para checkpoints `r=0, sp=0` (preservando fallback C11 `r=8` em checkpoints legados).
> - Avalia **todas as 4 combinações `(Estágio-1, 2A, 2B, 2A+2B)` após re-encode/decode C11 real** nos tokens *held-out* não vistos e só aplica se o MSE cair estritamente (`< 0.9999 × base`).

```bash
%%bash
set -euo pipefail
for target in vitoria1 vitoria2b_pure; do
  python3 /content/mixture-of-scars/colab/qwen4_apex/stage2a_distill_apex.py \
    --in-qw4 "/content/apex_out/qwen4_35b_compact_v3_${target}.qw4.scar" \
    --out-qw4 "/content/apex_out/qwen4_35b_compact_v3_${target}_distilled.qw4.scar" \
    --cache-dir /content/stage1_distill_cache \
    --drive-dir /content/drive/MyDrive/qwen4_compact_v3
done

ls -lh /content/apex_out /content/drive/MyDrive/qwen4_compact_v3
```

## Célula 4B — Garantir Flush Completo do Google Drive Antes de Desconectar (Python)

```python
from google.colab import drive
drive.flush_and_unmount()
print("Google Drive sincronizado e desmontado com segurança!")
```

---

## Célula 5 — Certificação Full-ZC no Mac M2 16 GB (`0` Swaps, `100%` Residente em RAM!)

### Célula 4B (Fast Path `< 3 min`): Rodar **somente Stage-2B (`LM_HEAD.col_deq`)** sobre cristais já destilados no Drive (Zero re-execução do Stage-1 / Stage-2A!)

Quando `stage1_distill_cache/final_head_tsallis15.pt` e os cristais `_distilled.qw4.scar` já estão no Google Drive, rode apenas Stage-2B (`--stage2b-only`) com `--teacher-lm-head-model Qwen/Qwen3.5-35B-A3B` (recomputa `p_teach` sem `RMSNorm` em ~4s a partir apenas do shard de `lm_head.weight` BF16, otimiza `LM_HEAD.col_deq [2048]` via `Tsallis-1.5 L_FY` estritamente convexo com `quantize-before-gate` e copia os 40 slabs MoE *zero-copy* com verificação `CRC32`):

```bash
%%bash
set -euo pipefail
mkdir -p /content/apex_out /content/stage1_distill_cache
cp -f /content/drive/MyDrive/qwen4_compact_v3/stage1_distill_cache/final_head_tsallis15.pt /content/stage1_distill_cache/

for stem in qwen4_35b_compact_v3_vitoria1_distilled qwen4_35b_compact_v3_vitoria2b_pure_distilled; do
  cp -f "/content/drive/MyDrive/qwen4_compact_v3/${stem}.qw4.scar" "/content/apex_out/${stem}.qw4.scar"
  python3 /content/mixture-of-scars/colab/qwen4_apex/stage2a_distill_apex.py \
    --stage2b-only \
    --teacher-lm-head-model Qwen/Qwen3.5-35B-A3B \
    --in-qw4 "/content/apex_out/${stem}.qw4.scar" \
    --out-qw4 "/content/apex_out/${stem}_s2b.qw4.scar" \
    --cache-dir /content/stage1_distill_cache \
    --drive-dir /content/drive/MyDrive/qwen4_compact_v3
  rm -f "/content/apex_out/${stem}.qw4.scar"
done
cp -f /content/stage1_distill_cache/final_head_tsallis15.pt /content/drive/MyDrive/qwen4_compact_v3/stage1_distill_cache/
ls -lh /content/drive/MyDrive/qwen4_compact_v3
```

---

Após baixar `qwen4_35b_compact_v3_vitoria1_distilled.qw4.scar` (`~9.45 GiB`) e/ou `qwen4_35b_compact_v3_vitoria2b_pure_distilled.qw4.scar` (`~9.09 GiB`) para `~/Downloads/`:

```zsh
# 1. Atualizar build Metal local (inclui E8H_14B_PURE, SCALE_TILE512, HC-INT4 e ep.dim cache-tight!)
make -C native metal

# 2. Smoke test Full-ZC (auto-selecionado sem LRU/SSD, 0 swaps, ~15.3-16.9 tok/s B=1 warm / 17.86 peak!)
./native/build/scar-qw4-infer \
  --model ~/Downloads/qwen4_35b_compact_v3_vitoria1_distilled.qw4.scar \
  --engram ~/Downloads/qwen4_35b_int4.eng.scar \
  --bpe ~/Downloads/qwen4_35b.bpe.scar \
  --prompt "What chemical element has atomic number 79? State its symbol and melting point." \
  --max-tokens 128 --temp 0
```
