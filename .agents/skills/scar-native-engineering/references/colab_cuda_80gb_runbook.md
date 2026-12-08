# Runbook Operacional — Google Colab GPU (`G4` Blackwell `sm_120` / `A100` / `H100`) & `CUDA 80GB+`

## 1. Conexão, Limites de Sandbox e Fluxo Assíncrono (`colab-cli`)

1. **`agy` vs `colab-cli`:** Rodar `agy` dentro de uma VM do Google Colab **não** conecta à sessão local do Antigravity Desktop. Todo controle de sessão, upload e download ocorre a partir da máquina local via `colab-cli` (`export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"`).
2. **Conformidade Estrita com Proxy/Sandbox:** Jamais limpe ou contorne `HTTP_PROXY`/`HTTPS_PROXY`. Quando `colab run` sofrer bloqueio ou timeout do RPC de navegador headless, utilize o padrão assíncrono sancionado:
   - Envie o runner versionado: `colab upload -s <sessao> .agents/skills/scar-native-engineering/scripts/run_colab_cuda_job.py /content/run_colab_cuda_job.py`.
   - Solicite uma única linha no terminal da VM: `python3 -u /content/run_colab_cuda_job.py`.
   - Monitore sem bloqueio usando a ferramenta `schedule` (jamais `sleep` em shell!) combinada a `colab download -s <sessao> /content/scar_lean_runs/{STATUS.json,train.log}`.

---

## 2. Clone Sem LFS, Build Paralelo em 2 Etapas e Execução `91/91`

1. **Clone Rápido sem Smudge Git LFS:**
   ```bash
   GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 git clone --depth 1 --branch main <repo_url> /content/scar-cache
   ```
2. **Build Paralelo Seguro em 2 Etapas (Sem Corrida em `libscar_codec.so`):**
   - **Proibido:** `make -j8 c99 cuda` em invocação única (`nvcc -lscar_codec` tenta linkar `libscar_titan_cuda.so` antes de `gcc` concluir `build/libscar_codec.so`).
   - **Obrigatório:**
     ```bash
     make -C /content/scar-cache/native clean
     make -C /content/scar-cache/native -j4 CC=gcc c99
     make -C /content/scar-cache/native -j8 CC=gcc CUDA_ARCH_FLAGS="-gencode arch=compute_120,code=sm_120" cuda
     ```
3. **Diretório de Trabalho (`cwd = native/`) para Cobertura Completa:**
   - Execute `test_c99_phase0` (`16/16`, incl. `Gate 9` Avaliação Canônica, `Gate 10` Cicatrizes Unificadas + Frontier Scouts, `Gate 11–14` `scar_operator_core`/DRY/Arena/`SC2DSCAR v3`, `Gate 15–16` `M7-1/M7-2`), `test_scar_lean_native` (`7/7`, incl. `Gate 7` `M=2` inline + Stiefel `GoldenSlice`), `test_scar_scientific_adversarial` (`17/17`, `60.037` asserções), `test_metal_phase1` (`18/18` no macOS) e `test_titan_cuda` (`Gate 11` M7-1/M7-2 + `Gate 10.9r`/`10.9s`) sempre com **`cwd = /content/scar-cache/native`** e `SCAR_TEST_TMPDIR=/content/scar_tmp` (`Gate 10.8` e `Gate 10.9o` verificam `./build/scar_train` por caminho relativo a `native/`).

---

## 3. Matriz de Diagnóstico `NVIDIA Blackwell sm_120` (`CUDA 13.0.0 ptxas`)

| Sintoma Observado em `sm_120` | Causa Raiz Confirmada | Regra Mecânica Obrigatória |
| :--- | :--- | :--- |
| `cudaErrorIllegalAddress (700)` em execução normal (envenenando todos os gates seguintes do processo), porém **`compute-sanitizer --tool memcheck` passa com `0` erros** no mesmo binário | O PTX de 64 bits gerado pelo `cicc -O3` é 100% válido; a falha vem do montador SASS `ptxas 13.0.0` em `sm_120`: em `-O3`, rematerialização global zera `R_odd -> RZ` nos 32 bits altos de ponteiros `__global__`; em `-O1`, coalescência de scoreboards `DEPBAR` falha sem os traps serializantes do sanitizer | Sempre passar **`-Xptxas -O0` após `-O3`** quando `120` estiver em `CUDA_ARCH_FLAGS` / `CMAKE_CUDA_ARCHITECTURES` (`native/Makefile` e `native/CMakeLists.txt`). |
| Corrupção de ponteiro em helpers seriais longos (`if (tid == 0)`) ou ponteiro `__shared__` passado como `float*` genérico | Decaimento de espaço de endereçamento `__shared__ -> generic` + pressão de registradores em thread única no `ptxas` `sm_120` | Usar helpers cooperativos (`scar_dev_coop128_tsallis15_probs_f32`), manter ponteiros `__shared__` explícitos e aplicar `#pragma unroll 1` em laços externos que contenham `__syncthreads()`. |
| Overflow de stack `.local` em kernels `Cayley-Woodbury` (`r=32`) ou `Biorthogonal` (`K=64`) | Matrizes locais `float[32][32]` / `double[64]` em thread GPU excedendo stack padrão por thread | Usar exclusivamente uniões `__shared__` (`<= 48 KiB`/CTA) e configurar `cudaLimitStackSize >= 16384` na inicialização limpando `cudaGetLastError()`. |

---

## 4. Pré-Validação C99 Local (`< 2s`) Antes de Ciclo Remoto em GPU

Antes de enviar qualquer ajuste matemático (`UVV`, `ATLS`, `Gosset E8`, `Cayley`, `Tsallis-1.5`) para uma bateria remota de ~20 min na GPU:
1. Escreva um micro-harness C em `<artifactDir>/scratch/` linkado diretamente contra `native/build/libscar_codec.dylib` (`clang -O2 -Inative/include scratch/diag.c native/build/libscar_codec.dylib -Wl,-rpath,native/build -lm`).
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
