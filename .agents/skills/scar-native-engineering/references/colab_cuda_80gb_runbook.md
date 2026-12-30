# Runbook Operacional — Google Colab GPU (`G4` Blackwell `sm_120` / `A100` / `H100`) & `CUDA 80GB+`

## 1. Conexão, Limites de Sandbox e Fluxo Assíncrono (`colab-cli`)

1. **`agy` vs `colab-cli`:** Rodar `agy` dentro de uma VM do Google Colab **não** conecta à sessão local do Antigravity Desktop. Todo controle de sessão, upload e download ocorre a partir da máquina local via `colab-cli` (`export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"`).
2. **Conformidade Estrita com Proxy/Sandbox:** Jamais limpe ou contorne `HTTP_PROXY`/`HTTPS_PROXY`. Quando `colab run` sofrer bloqueio ou timeout do RPC de navegador headless, utilize o padrão assíncrono sancionado:
   - Envie o runner versionado: `colab upload -s <sessao> .agents/skills/scar-native-engineering/scripts/run_colab_cuda_job.py /content/run_colab_cuda_job.py`.
   - Solicite uma única linha no terminal da VM: `python3 -u /content/run_colab_cuda_job.py`.
   - Monitore sem bloqueio usando a ferramenta `schedule` (jamais `sleep` em shell!) combinada a `colab download -s <sessao> /content/scar_lean_runs/{STATUS.json,train.log}`.

---

## 2. Clone Sem LFS, Build Paralelo em 2 Etapas e Execução Completa

1. **Clone Rápido sem Smudge Git LFS:**
   ```bash
   GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 git clone --depth 1 --branch main <repo_url> /content/scar-cache
   ```
2. **Build Paralelo Seguro em 2 Etapas (Sem Corrida em `libscar_codec.so`):**
   - **Proibido:** `make -j8 c99 cuda` em invocação única (`nvcc` tenta linkar `libscar_{scientific,qw4}_cuda.so` ou `libscar_titan_cuda.so` no overlay `byte-od/scar_b2b` antes de `gcc` concluir `build/libscar_{core,codec,titan,qw4}.so`).
   - **Obrigatório:**
     ```bash
     make -C /content/scar-cache/native clean
     make -C /content/scar-cache/native -j4 CC=gcc c99
     make -C /content/scar-cache/native -j8 CC=gcc CUDA_ARCH_FLAGS="-gencode arch=compute_120,code=sm_120" cuda
     ```
3. **Diretório de Trabalho (`cwd = native/`) para Cobertura Completa:**
   - Execute `test_c99_phase0` (`54/54`), `test_scar_lean_native` (`7/7`, incl. `Gate 7` `M=2` inline + Stiefel `GoldenSlice` + `--auto-grow` dual `best`+`final`), `test_scar_scientific_adversarial` (`25/25`, `188.407` asserções), `test_metal_phase1` (`27/27` no macOS), `test_qw4_cuda` (open-core) e `test_titan_cuda` (`118/118` na Fase 2b `9dc8068` / `121/121` na Fase 5, no overlay `byte-od/scar_b2b`) sempre com **`cwd = /content/scar-cache/native`** e `SCAR_TEST_TMPDIR=/content/scar_tmp` (`Gate 10.8`, `Gate 10.9o` e `Gate 11.4` no overlay B2B verificam `./build/scar_train` e `./build/scar_lean_cuda` por caminho relativo a `native/`).

---

## 3. Matriz de Diagnóstico `NVIDIA Blackwell sm_120` (`CUDA 13.0.0 ptxas`)

| Sintoma Observado em `sm_120` | Causa Raiz Confirmada | Regra Mecânica Obrigatória |
| :--- | :--- | :--- |
| `cudaErrorIllegalAddress (700)` em execução normal sob `sm_120 -Xptxas -O3` em kernels monolíticos grandes (`> 20` parâmetros + múltiplas reduções FP64 inlinadas, ex.: antigo `scar_bus_prep_qkv_bwd_parallel_kernel` `+0x79f0` SASS) | O PTX gerado pelo `cicc -O3` é válido, mas o montador SASS `ptxas 13.0` em `sm_120` sob alta pressão de registradores zera `R_odd -> RZ` nos 32 bits altos de ponteiros `__global__` (ex.: `0x7ab2... -> 0x00000000838f4180`) | **Resolvido na raiz na Fase 2b (`9dc8068`):** quebrar kernels monolíticos de alta pressão em sub-kernels enxutos ordenados na mesma stream (`118/118 PASS` nu + `racecheck` `0` hazards + **`3.07×` speedup** em `sm_120 -O3` nativo). Manter `PTXAS_SM120_FLAGS='-Xptxas -O0'` apenas como override de diagnóstico caso um novo kernel grande dispare o padrão. |
| Corrupção de ponteiro em helpers seriais longos (`if (tid == 0)`) ou ponteiro `__shared__` passado como `float*` genérico | Decaimento de espaço de endereçamento `__shared__ -> generic` + pressão de registradores em thread única no `ptxas` `sm_120` | Usar helpers cooperativos (`scar_dev_coop128_tsallis15_probs_f32`), manter ponteiros `__shared__` explícitos e aplicar `#pragma unroll 1` em laços externos que contenham `__syncthreads()`. |
| Overflow de stack `.local` em kernels `Cayley-Woodbury` (`r=32`) ou `Biorthogonal` (`K=64`) | Matrizes locais `float[32][32]` / `double[64]` em thread GPU excedendo stack padrão por thread | Usar exclusivamente uniões `__shared__` (`<= 48 KiB`/CTA) e configurar `cudaLimitStackSize >= 16384` na inicialização limpando `cudaGetLastError()`. |

---

## 4. Pré-Validação C99 Local (`< 2s`) Antes de Ciclo Remoto em GPU

Antes de enviar qualquer ajuste matemático (`UVV`, `ATLS`, `Gosset E8`, `Cayley`, `Tsallis-1.5`) para uma bateria remota de ~20 min na GPU:
1. Escreva um micro-harness C em `<artifactDir>/scratch/` linkado diretamente contra `native/build/libscar_codec.dylib` e `libscar_core.dylib` (`clang -O2 -Inative/include/core -Inative/include/codec scratch/diag.c native/build/libscar_codec.dylib native/build/libscar_core.dylib -Wl,-rpath,native/build -lm`).
2. Comprove numericamente o cosseno / MSE / invariante em `< 2s` no macOS antes de comitar.

---

## 5. Protocolo Obrigatório de Desligamento Imediato (`Zero Idle Burn`)

Instâncias `G4` (`96 GiB Blackwell`, `~12.35 CU/hr`) e `A100`/`H100` **jamais** podem ficar ociosas após o término do job:
1. Baixe imediatamente **ambos** os pares `best` e `final` (`.sfield.scar` + `.uscar`), `.stel`, `STATUS.json` e `train.log` para `artifacts/scar_titan_colab/` (ou `artifacts/scar_lean_colab/`), e valide *held-out* via `scar_train --val-shard` ou `scar_lean eval` (`L_FY` `Tsallis-1.5` canônica + `SCache delta == 0`).
2. Encerre a VM e audite o consumo zero na sequência imediata:
   ```bash
   colab stop -s <sessao>
   colab sessions
   colab usage
   ```
   Confirme explicitamente **`0` sessões ativas** (`0.00/hr`) antes de iniciar os testes locais no Apple Metal.

### 5.1 Empacotamento Limpo de Payload & Execução Desacoplada Anti-Timeout (CLI `colab`)
- **Empacotamento limpo (sem artefatos macOS nem `.DS_Store`):** gere sempre o tarball de verificação/treino excluindo builds locais:
  ```zsh
  tar --exclude='native/build' --exclude='native/build_san' \
      --exclude='native/build_physics' --exclude='native/build_physics_san' \
      --exclude='*.DS_Store' -czf /tmp/scar_ai_cuda_payload.tar.gz -C "$(git rev-parse --show-toplevel)" native
  ```
- **Execução desacoplada anti-hang WebSocket:** jamais deixe `colab exec` preso em jobs longos; lance o script remoto via `nohup` (gravando `PID` + log), faça polling com `timeout` curto no OS (`<= 60s` + retries) e garanta `trap cleanup EXIT` (`colab stop`) para impedir idle burn mesmo em falha.
- **Verificação rápida pós-refatoração (`sm_80` `-O3`):** valide sempre o pipeline completo em 2 estágios (`make clean && make -j4 c99 && make -j8 CUDA_ARCH_FLAGS='-gencode arch=compute_80,code=sm_80' cuda`) + inspeção `nvcc -Xptxas -v` nos kernels quentes (`0 B stack / 0 B spill`) seguido de `test_c99_phase0` (`54/54`), `test_scar_lean_native` (`7/7`), `test_qw4_cuda` (open-core) e `test_titan_cuda` (**`118/118` Fase 2b / `121/121` Fase 5** no overlay `byte-od/scar_b2b`, `SCARFD10`), `compute-sanitizer --tool memcheck --error-exitcode=1` e `--tool racecheck --error-exitcode=1` nos kernels GEMM/WMMA tocados e smoke `memcheck` em `scar_train` (overlay `byte-od/scar_b2b`).
- **Higiene local pré-auditoria e `git push` (macOS):** ao alterar geometria de tiles (`64x128` → `64x64`), faça `grep` por referências/comentários residuais em `native/` e `.agents/` antes da revisão 5-papéis; no macOS, inclua `export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"` ao executar `git push` para garantir `git-lfs` no `PATH`.

---

## 6. Performance Esperada de Treino, Orçamento de VRAM $\mathcal{O}(1)$ e Dinâmica de Convergência (`v7.2.3`)

### 6.1 Unidade Física do Passo (`ByteShockFrontEnd` + `F2` `CSR`)
- O motor não utiliza tokenizador BPE: o `ByteShockFrontEnd` processa **bytes UTF-8 brutos** (~`3.5–4` bytes por token BPE equivalente) com compactação física `CSR` `F2` (`T -> T_pulsos`).
- Cada passo `@no_grad` (100% Zero-Sync na GPU) executa integralmente: `forward` + scan reverso `Chunkwise WY` (`SCache` $\mathcal{O}(1)$) + adjunto simplético `Cayley–Woodbury` (`0` fita de ativações e `0` fita $\mathcal{O}(M)$ após `M7-1`) + `Riemannian Muon` (`Newton–Schulz` multi-tile) + transições discretas `Gosset E8` (`Octad-8`) / cicatrizes ternárias `2-bit` / `ATLS` / `V1`.

### 6.2 Throughput por Hardware e Perfil (`CUDA 80GB`, pós-`M5.2` + `M5.3` + `M7-1`)

| Perfil de Treino | `B × T` (UTF-8/passo) | `A100-80GB` (`sm_80`) / `H100-80GB` (`sm_90`) `-O3` + `Dekker-WMMA` *(esperado na stack atual)* | Referência Histórica Medida (pré-`M5.3` ou `sm_120` com `-Xptxas -O0`) |
| :--- | :---: | :---: | :--- |
| **`Scar Lean` `D=256, M=1`** (`quick_smoke`, `E=4, K=1`) | `32 × 2048` (`64 KiB`) | **~`0.4 – 1.2 s/passo`** (~`55 – 160 KiB/s`; `300` passos em ~`3–6 min`) | — |
| **`Scar Lean` `D=512, M=2`** (`E=8, K=1`, `rb=8, rs=8`) | `32 × 1024` (`32 KiB`) | **~`1.5 – 3.5 s/passo`** (~`9 – 21 KiB/s`; `~1.5–2×` mais rápido na `H100`) | `19.0 s/passo` na `A100` pós-`M5.2`/pré-`M5.3` ([ROADMAP.md](../../../../native/ROADMAP.md)); `7.29 s` (`16×256`) e `12.41 s` (`32×512`) na `RTX PRO 6000 sm_120` pré-`M5.2` ([train_d512.log](../../../../artifacts/scar_lean_colab/train_d512.log), [saturation_curve.json](../../../../artifacts/scar_lean_colab/saturation_curve.json)) |
| **`Scar Lean` `D=512, M=2`** (`medium_512mb`) | `32 × 2048` (`64 KiB`) | **~`3.0 – 6.5 s/passo`** (~`10 – 21 KiB/s`) | — |
| **`Titan UVV(8,16) + V1 + ATLS`** (`D=512 -> 1024`, `E=8..16`) | `8..24 × 1024..2048` (`8–48 KiB`) | **~`3.5 – 9.0 s/passo`** (`6×–10×` sobre pré-`M5.3`, com pulsos breves apenas nas fronteiras `ATLS`/`RRR`) | `51.8 s/passo` (`B=8, T=1024`) na `A100` pré-`M5.3` ([ROADMAP.md](../../../../native/ROADMAP.md)) |
| **`Giant 171.23 MiB` (`D=1536, M=8, E=16, K=2, vb=4`)** | `12 × 512` (`6 KiB`, `SCache=59.2 MiB`, `VRAM=1602 MiB`) | **`6.50 s/passo` (`M5.11b`, `5.08×` vs `M5.4`)** verificado na `A100-SXM4-80GB`; **`M5.12` (`ade47fd`)** validada (`110/110`, `0 B spill sm_80`, `memcheck=0`, `racecheck=0`, projeção `~4.6–5.0 s/passo`) | `33.00 s` (`M5.4`) → `29.58 s` (`M5.5`) → `9.43 s` (`M5.7`) → `8.18 s` (`M5.8b`) → `7.20 s` (`M5.9`) → `6.50 s` (`M5.11b`) |

- **Multiplicadores de aceleração (`5×–12×` sobre linhas de base pré-`M5.3`):** `M5.3` eliminou `85–88%` da latência remanescente ao zerar `5.37B–21.5B` `atomicAdd`s ternários em L2 via pullback fatorado `2-Slice FP16 Dekker-WMMA` (`m16n16k16`), ampliar tiles `UVV` para `256..512` linhas, paralelizar `Newton–Schulz` multi-tile, ativar `64/64` threads no commit `E8` `Octad-8` e usar redução `F2` bijetiva em SMEM; `M7-1` zerou `cudaMallocAsync` por passo; e conforme o sensor reflexo amadurece, `F2` + `Gate G0/S1/S2` reduzem `T_pulsos < T`.
- **`Blackwell sm_120` (`RTX PRO 6000 96 GiB`, `CUDA 13.0.88`, pós-Fase 2b `9dc8068`):** certificado em **`-Xptxas -O3` nativo** (`118/118` nu, `racecheck` `0` hazards, `0` JIT warmup): `Probe B` (`d=1024, dk=64 reg64, M=12, r_b=4, r_s=16, E=64, K=2, dc=1, p1=0, 3d=0, B=8, T=1024`) executa em **`4.26 s/passo`** (`6.25 GiB VRAM`, `3.07×` sobre `-O0` e **`9.05×` mais bytes/s** que `d=1536, dk=1536 -O0`), com **`77.8%`** do tempo nos 12 ciclos (`Cycles_bwd=2.38 s`, `Cycles_fwd=1.04 s`) e **`20.9%`** no `SCache` Camada 0 (`SCache_bwd=0.56 s`, `SCache_fwd=0.23 s`).

### 6.3 Orçamento de VRAM Zero-Shadow e Invariância `SCache` $\mathcal{O}(1)$ (`delta_bytes == 0`)
- **Densidade de estado plástico (`0` pesos sombra `[O,I]` `FP32/BF16`, `0` fita `autograd` $\mathcal{O}(L \cdot T)$, `0` fita $\mathcal{O}(M)$):** `~1.0–1.2 bpw` em `Scar Lean L8`, `~9.3–10.1 bpw` em `UVV(4,0) + V1` e `~17.8–18.5 bpw` em `UVV(8,16) + V1` (`PLANO_MIGRACAO_NATIVA_TITAN.md` no overlay privado `byte-od/scar_b2b`).
- **Medição real (`D=512, M=2, B=16, T=256`, [train_d512.log](../../../../artifacts/scar_lean_colab/train_d512.log)):** apenas **`61.21 MiB` de VRAM** ativa para modelo/estado, com **`SCache_dB = 0`** do passo `1` ao fim (validado com `delta_bytes == 0` até `T = 200.000`).
- **Orçamento total dos presets 80GB (`Arena + SCache + Modelo + Shards`, `Scar_Lean_Train_Colab_80GB.ipynb` no overlay privado `byte-od/scar_b2b`):** `quick_smoke` (`D=256, B=32×2048`) **`~9.6 GiB`**, `medium_512mb` (`D=512, B=32×2048`) **`~26.5 GiB`**, `heavy_80gb` (`D=1024, E=16, K=2, B=24×2048`) **`~43.8 GiB`** (mesmo `Titan XL D=2048, M=8` ocupa só `~5.16 GiB` de estado `UVV(8,16)`).
- **Cristais cristalizados `.sfield.scar v10 (SCARFD10)` (`1.250 bpw E8-MultiShell`, `0.0-ULP`):** carregáveis via `mmap` Zero-Copy no Apple Metal em `< 50 ms` *(nota histórica: os artefatos arquivados de `7.60 MiB` [`D=512, M=2`] e `44.26 MiB` [`Titan D=1024`, [scar_titan_d1024_autogrow.sfield.scar](../../../../artifacts/scar_titan_colab/scar_titan_d1024_autogrow.sfield.scar)] preservam magic legado `SCARFDv9` e servem hoje como fixtures negativas fail-closed `-6` sob `SCARFD10` nos Gates `10d`/`17D`)*.

### 6.4 Dinâmica de Convergência Amostral (`T = 0` → Cristalização `0.0-ULP`)
- **Curva medida em `TinyStories` (`D=512, B=32, T=512`, [saturation_curve.json](../../../../artifacts/scar_lean_colab/saturation_curve.json)):**
  1. **Boot `PPMI-1.5` (`Jacobi-SVD`):** `~16 s` na inicialização de um `.scarshard` de `128 MiB`.
  2. **Primeiros `40` passos (`640 KiB` vistos):** `train_loss` cai **`3.751 -> 0.645`**, `val_cap_loss` despenca **`2.925 -> 0.075`**, acurácia `top-1` em bytes salta **`1.62% -> 60.13%`** e `cap_recall` atinge **`99.42%`**.
  3. **Auto-recozimento físico (`passos 80 -> 520`):** `E8_flips` decai naturalmente (`28.602` @ `40` -> `7.004` @ `80` -> `923` @ `200` -> **`0` flips** a partir do passo `520`, `voronoi_rate = 0.000000`), atingindo **`val_top1_acc = 65.51%`**, **`val_cap_recall = 99.44%`** e **`best_val_cap_loss = 0.0739`** (`step 720`).
  4. **Exportação `0.0-ULP` e paridade cross-hardware:** `cuda_logit_cos = 1.00000000` (`max_abs_diff = 0.0`), ganho ativo de contexto contínuo em `SCache` $\mathcal{O}(1)$ ($L_{\text{FY,stream}} = 0.778546 < L_{\text{FY,reset}} = 0.780072$, `delta = 0 B`) e geração `160/160` bytes idêntica entre `CUDA` e `Apple Metal Zero-Copy`.

### 6.5 Checklist de Performance Máxima em Campanha
1. **GPU alvo:** **`RTX PRO 6000 Blackwell` (`sm_120`, `95 GiB`, `-O3` nativo certificado pós-`9dc8068`)**, **`A100-SXM4-80GB` (`sm_80`)** ou **`H100-80GB` (`sm_90`)** — todas compilando com `-O3` SASS completo.
2. **Zero-Sync efetivo:** configurar `--log-every >= 50` (ou `100`) mantendo `>= 98%` dos passos `100%` assíncronos sem flush D2H de telemetria.
3. **Resfriamento acoplado:** ativar `--cosine-lr` (`--lr-min-scale`) para resfriar o dither `Noble-8 QMC` em conjunto com a LR e acelerar o travamento `E8_flips -> 0`.
4. **Regime em 2 fases + exportação dupla:** iniciar em `--lean` (`L8`) com `--auto-grow` (`Lean -> Titan` sob saliência de `Frontier Scouts`/platô) e preservar sempre o par atômico `.best.sfield.scar` + `.sfield.scar` final (`AGENTS.md §4.3`).
