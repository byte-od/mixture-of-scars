# Runbook Colab — Reconversão Soberana `Qwen4-35B-A3B` (`Apex Backbone` + `Twisted-E8`)

> **Suporte Automático a Hardware (`--mode auto --expert-batch 0`):**
> - **Colab A100 80 GB High-RAM (`80 GiB VRAM / 167 GiB RAM / 236 GiB disco`) ou G4 Blackwell (`96 GiB VRAM / 176 GiB RAM`):** ativa automaticamente **`--mode full`** (`262.144` tokens, `seq_len=2048`) + **`expert_batch=64`** em **1 única passagem sobre as 40 camadas do professor** (device_map cirúrgico `PLE -> CPU` com remoção dos hooks `accelerate` para evitar onload de `38.15 GiB`, `model.model(...)` sem materializar `out.logits`, micro-chunks `128` para `Top-128 Tsallis-1.5`, `H_dn` GPU-residentes + double-buffer assíncrono `pinned_triu`, kernels Triton Tensor-Core `tf32x3` com formação de residual `v_C - U0[c1]` em registradores + Race-4 fundido 1-pass + `c1_swiglu_packed_2e_gpu` + Cholesky FP32-first/FP64-fallback + pipeline 3-vias CPU/GPU/disco).
> - **Colab A100 40 GB High-RAM (`40 GiB VRAM / 83.5 GiB RAM`):** ativa automaticamente **`--mode streaming`** (`65.536` tokens, `seq_len=1024`; configurável via `--calib-tokens`) + **`expert_batch=32`** (em discos de `167 GiB`, prefira 1 codec por execução com `--codecs triple-e8 --purge-hf-cache`).
> - **100% Selado em Lei 1 + CRC32 por `libscar_codec.so`** (`ctypes` zero-copy, `scar_mmap_open` somente leitura com refcounting seguro, validação C11 `verify_crc=1` externa e interna em todos os `SC2DSCAR v2`, estritamente fora de `native/`).
> - **Zero Re-download de Engram/BPE:** ambos os `.qw4.scar` gerados pareiam diretamente com seus `qwen4_35b_int4.eng.scar` (`3.58 GiB`) e `qwen4_35b.bpe.scar` já baixados no Mac!

---

## Célula 1A — Diagnóstico de Hardware & Dependências (`~45 s`, Bash)

```bash
%%bash
set -euo pipefail

# 1. Conferir GPU, VRAM, RAM e disco (236 GiB na A100 80GB / G4)
nvidia-smi --query-gpu=name,memory.total --format=csv
free -h
df -h /content

# 2. Instalar xgrammar + tiktoken (obrigatórios p/ Qwen4 tokenizer) + transformers/safetensors atualizados
#    (flash-linear-attention / causal-conv1d são intencionalmente omitidos p/ zero build NVCC: DeltaNet roda em PyTorch nativo)
pip install -q --upgrade xgrammar tiktoken safetensors accelerate datasets
pip install -q --upgrade git+https://github.com/huggingface/transformers.git
```

## Célula 1B — Montar Google Drive (Python)

```python
from google.colab import drive
drive.mount('/content/drive')
```

---

## Célula 2 — Clonar/Atualizar `mixture-of-scars`, Compilar `libscar_codec.so` (`CC=gcc`) e Rodar `--self-test` (`~20 s`, Bash)

```bash
%%bash
set -euo pipefail
cd /content
if [ ! -d mixture-of-scars ]; then
  git clone https://github.com/byte-od/mixture-of-scars.git
else
  git -C mixture-of-scars pull --ff-only origin main
fi

# Compilar a biblioteca soberana C11 (libscar_codec.so) com CC=gcc (Colab Ubuntu)
make -C /content/mixture-of-scars/native CC=gcc build/libscar_codec.so

# Verificação obrigatória de paridade GPU/Triton tf32x3 <-> C11 (< 5e-5), identidade LDLQ Schur (< 2e-4),
# extremos Ruiz 1e+-20/1e-42/skew col_imp e Law-1 CRC32 ANTES de baixar os ~106 GiB do professor!
python3 /content/mixture-of-scars/colab/qwen4_apex/scar_codec_bridge.py
python3 /content/mixture-of-scars/colab/qwen4_apex/stage1_convert_apex.py --self-test
python3 /content/mixture-of-scars/colab/qwen4_apex/stage2a_distill_apex.py --self-test
```

---

## Célula 3 — Estágio 1 Analítico: Gerar **`Twisted Triple-E8` Apex (`15.74 GiB`)** + **`Race-4×Rot` Apex Init (`12.93 GiB`)** (Bash)

> **O que roda em 1 única passagem do professor:**
> 1. `embed_tokens` + `lm_head` em `RAW_FP16` finito exato (`0 B` wired RAM para `embed_tokens` no Mac 16 GB LRU, salvando `+581` slots S3-FIFO!).
> 2. 40 camadas densas em `INT4_BLK64 + FWHT_WIDE + coupled-2 INT4_SCAR r=8 + col_spikes=8` ponderadas por $\sqrt{\operatorname{diag}(H)}$ (codificação C11 sobreposta em paralelo à GPU).
> 3. 10.240 experts roteados em `r=0, sp=0` (`fast_only`): `SwiGLU D_e` `0.0-ULP` ($H_{\text{dn}}' = D_e H_{\text{dn}} D_e$) + Ruiz bilateral ponderado FP64 + Rademacher + Kronecker `FWHT_WIDE` + **Block-8 Ledoit–Wolf LDLQ com trava espectral (`--damp-frac 0.15 --max-fb-energy 0.50`, zero explosão no espaço nulo, log duplo `H-SNR / W-SNR` por camada)** sobre calibração multi-domínio (`WikiText-103 + GSM8K Math + Python Code + PT/C/Rust/JSON`).
> 4. Coleta uniforme de **`4.096` âncoras/camada** ao longo de todos os batches (com cauda 20% 100% disjunta WikiText-103 para a validação *held-out* do Estágio 2A).
> 5. Validação `scar_qw4_view_bind(..., verify_crc=1)` automática -> `--purge-hf-cache` libera os `~106 GiB` de cache HF **antes** do backup no Google Drive (`HF_XET_CHUNK_CACHE_SIZE_BYTES=0` evita duplicar o cache Xet durante o download!).
>
> *Estimativa realista na A100 80 GB:* Download HF Xet `~2–4 min` + calibração 1-pass `~7–14 min` (opcionalmente passe `--calib-tokens 131072` para cortar pela metade) + quantização GPU Triton `tf32x3` (ambos os arquivos juntos) `~3–5 min`.

```bash
%%bash
set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 /content/mixture-of-scars/colab/qwen4_apex/stage1_convert_apex.py \
  --mode auto \
  --model-id Qwen/Qwen4-35B-A3B \
  --codecs triple-e8,race4-e8 \
  --out-dir /content/apex_out \
  --cache-dir /content/stage1_distill_cache \
  --drive-dir /content/drive/MyDrive/qwen4_apex \
  --purge-hf-cache \
  --expert-batch 0 \
  --anchor-tokens-per-layer 4096 \
  --beam-k 16

ls -lh /content/apex_out /content/drive/MyDrive/qwen4_apex
```

## Célula 3B — Garantir Flush Completo do Google Drive Antes de Desconectar (Python)

> **OBRIGATÓRIO no Colab antes de fechar/encerrar a VM:** o DriveFS faz upload assíncrono em background após o término do `cp`/`backup_files_to_drive`. Execute esta célula (ou confira no Google Drive web) para garantir que os `15.74 GiB + 12.93 GiB` foram 100% enviados!

```python
from google.colab import drive
drive.flush_and_unmount()
print("Google Drive sincronizado e desmontado com segurança!")
```

---

## Célula 4 — Validação Imediata no Mac M2 16 GB (Antes do Estágio 2A!)

Após baixar `qwen4_35b_apex_triple_e8.qw4.scar` (`15.74 GiB`) e/ou `qwen4_35b_apex_race4_e8_init.qw4.scar` (`12.93 GiB`) para `~/Downloads/`:

```zsh
# 1. Atualizar build Metal local (já tem Apex Backbone + Twisted-E8 + embed_host_pread!)
make -C native metal

# 2. Smoke test + verificação de wired RAM (~2.38 GiB, 0 B embed_tokens) e velocidade
./native/build/scar-qw4-infer \
  --model ~/Downloads/qwen4_35b_apex_triple_e8.qw4.scar \
  --engram ~/Downloads/qwen4_35b_int4.eng.scar \
  --bpe ~/Downloads/qwen4_35b.bpe.scar \
  --prompt "What chemical element has atomic number 79? State its symbol and melting point." \
  --max-tokens 128 --temp 0
```

---

## Célula 5 — Estágio 2A (Opcional, Pós-Validação do Estágio 1): Refinamento Contínuo Sem STE -> **`Race-4×Rot` Apex-Distilled (`12.93 GiB`)** (`~2–4 min` na GPU!, Bash)

> - **Zero professor BF16 em memória (`< 6 GiB` VRAM, `< 18 GiB` RAM)** — 100% decodificação GPU + `scar_mmap_open` zero-copy com validação C11 `verify_crc=1` externa e interna!
> - **Se a sessão Colab tiver reiniciado após o Estágio 1 — ou se você executou a Célula 3B (`flush_and_unmount`):** execute primeiro a **Célula 1B** (montar Drive); se a VM foi reiniciada, rode também a **Célula 2** (compilar `libscar_codec.so`) e copie tanto o `.qw4.scar` quanto `stage1_distill_cache` para o SSD local `/content/` (**nunca** faça `mmap` de `13 GiB` sobre o FUSE do Google Drive!) antes de rodar a Célula 5 abaixo verbatim:
>   ```bash
>   %%bash
>   set -euo pipefail
>   mkdir -p /content/apex_out
>   cp /content/drive/MyDrive/qwen4_apex/qwen4_35b_apex_race4_e8_init.qw4.scar /content/apex_out/
>   cp -r /content/drive/MyDrive/qwen4_apex/stage1_distill_cache /content/
>   ```
> - **100% Pós-Backprop (`@torch.no_grad()`):** mantém todos os códigos `Twisted-E8` e `rot_sel_u16` **congelados**, refina conjuntamente as escalas `Block-64` FP16 (`[8×8]`) de `down_proj` sob o motor soberano exato (`c1_swiglu_packed_2e_gpu`, `SCAR_QW4_SUB_MOE_SHARED_GATE` via `c1_logistic_2e_gpu`, roteador Top-K `1/sqrt(K)` `Tsallis-1.5`) e exige **melhora estrita no MSE completo da camada em tokens *held-out* disjuntos não vistos após reempacotamento FP16** (caso contrário copia o slab do Estágio 1 verbatim zero-copy!).

```bash
%%bash
set -euo pipefail
python3 /content/mixture-of-scars/colab/qwen4_apex/stage2a_distill_apex.py \
  --in-qw4 /content/apex_out/qwen4_35b_apex_race4_e8_init.qw4.scar \
  --out-qw4 /content/apex_out/qwen4_35b_apex_race4_e8_distilled.qw4.scar \
  --cache-dir /content/stage1_distill_cache \
  --drive-dir /content/drive/MyDrive/qwen4_apex

ls -lh /content/apex_out /content/drive/MyDrive/qwen4_apex
```

> Após concluir a Célula 5, execute novamente a **Célula 3B** (`drive.flush_and_unmount()`) antes de encerrar a sessão Colab.
