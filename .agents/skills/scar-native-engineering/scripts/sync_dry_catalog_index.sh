#!/usr/bin/env zsh
# Regenerate the fast Category & Reverse Source-File indexes in references/dry_symbol_catalog.md
# from the authoritative shards in references/dry_catalog/*.md (100% pure zsh + awk, zero Python).
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
REF_DIR="${SCRIPT_DIR:h}/references"
INDEX_FILE="${REF_DIR}/dry_symbol_catalog.md"
SHARD_DIR="${REF_DIR}/dry_catalog"

if [[ ! -d "${SHARD_DIR}" || -L "${SHARD_DIR}" ]]; then
  echo "[FAIL] Missing or symlink shard directory: ${SHARD_DIR}" >&2
  exit 1
fi
if [[ -L "${INDEX_FILE}" ]]; then
  echo "[FAIL] Index file must not be a symlink: ${INDEX_FILE}" >&2
  exit 1
fi

for entry in "${SHARD_DIR}"/*(N); do
  if [[ -L "${entry}" || "${entry}" != *.md || ! -f "${entry}" ]]; then
    echo "[FAIL] Invalid or symlink entry in ${SHARD_DIR}: ${entry}" >&2
    exit 1
  fi
done

cleanup_tmp() {
  setopt local_options null_glob
  rm -f "${SHARD_DIR}"/*.tmp.$$ "${INDEX_FILE}.tmp.$$" 2>/dev/null || true
}
trap cleanup_tmp EXIT
trap 'cleanup_tmp; exit 130' INT
trap 'cleanup_tmp; exit 143' TERM

SHARDS=( "${SHARD_DIR}"/*.md(N.) )
if [[ "${#SHARDS[@]}" -eq 0 ]]; then
  echo "[FAIL] No shards found in ${SHARD_DIR}" >&2
  exit 1
fi

# Extract existing per-shard (code, keywords) metadata from current index if present,
# so human-curated descriptions stay intact while counts and reverse index stay 100% exact.
typeset -A SHARD_CODE
typeset -A SHARD_KW
if [[ -f "${INDEX_FILE}" ]]; then
  while IFS='|' read -r _ c_code c_shard _ _ _ _ c_kw _; do
    [[ -n "${c_code:-}" && -n "${c_shard:-}" ]] || continue
    sn="${c_shard#*dry_catalog/}"
    sn="${sn%%\`*}"
    [[ -n "${sn}" ]] || continue
    SHARD_CODE[$sn]="${c_code//[\` ]/}"
    kw="${c_kw# }"
    kw="${kw% }"
    SHARD_KW[$sn]="${kw}"
  done < <(awk '/^## 1\./{s=1;next} /^## /{s=0;next} s && /^\| `[A-Za-z0-9]+` \| \[`dry_catalog\//{print}' "${INDEX_FILE}")
fi

typeset -A S1_CNT
typeset -A S2_CNT
typeset -A S3_CNT
typeset -A F_S1
typeset -A F_S2
typeset -A ALL_FILES
TOTAL_E1=0
TOTAL_E2=0
TOTAL_E3=0

while IFS='|' read -r st sn rel; do
  [[ -n "${st}" ]] || continue
  if [[ "${st}" == "MISSING_E3" ]]; then
    echo "[FAIL] DRY catalog shard missing required '### Estado 3' section: ${sn}" >&2
    exit 1
  fi
  if [[ "${st}" == "3" ]]; then
    TOTAL_E3=$((TOTAL_E3 + 1))
    S3_CNT[$sn]=$(( ${S3_CNT[$sn]:-0} + 1 ))
    continue
  fi
  ALL_FILES[$rel]=1
  if [[ "${st}" == "1" ]]; then
    TOTAL_E1=$((TOTAL_E1 + 1))
    S1_CNT[$sn]=$(( ${S1_CNT[$sn]:-0} + 1 ))
    F_S1["${rel}|${sn}"]=$(( ${F_S1["${rel}|${sn}"]:-0} + 1 ))
  else
    TOTAL_E2=$((TOTAL_E2 + 1))
    S2_CNT[$sn]=$(( ${S2_CNT[$sn]:-0} + 1 ))
    F_S2["${rel}|${sn}"]=$(( ${F_S2["${rel}|${sn}"]:-0} + 1 ))
  fi
done < <(awk '
  FNR == 1 {
    if (NR > 1 && !seen_e3) print "MISSING_E3|" sn "|MISSING"
    st = 0; seen_e3 = 0; sn = FILENAME; sub(/^.*\//, "", sn)
  }
  /^### Estado 1/ { st = 1; next }
  /^### Estado 2/ { st = 2; next }
  /^### Estado 3/ { st = 3; seen_e3 = 1; next }
  /^## / { if (st != 3) st = 0; next }
  (st == 1 || st == 2) && /^\| `[A-Za-z_][A-Za-z0-9_]*` \| `native\/[^`| \t]+` \|/ {
    split($0, a, "|")
    f = a[3]
    gsub(/[` ]/, "", f)
    print st "|" sn "|" f
    next
  }
  st == 3 {
    line = $0
    gsub(/^[ \t]+|[ \t]+$/, "", line)
    if (line == "" || line == "- **0 itens.**") next
    print "3|" sn "|DEBT"
  }
  END {
    if (NR > 0 && !seen_e3) print "MISSING_E3|" sn "|MISSING"
  }
' "${SHARDS[@]}")

TOTAL_ALL=$((TOTAL_E1 + TOTAL_E2))

# Sync each shard's top banner count line in place (atomic via tmp+mv).
for sp in "${SHARDS[@]}"; do
  sn="${sp:t}"
  code="${SHARD_CODE[$sn]:-${sn%.md}}"
  c1="${S1_CNT[$sn]:-0}"
  c2="${S2_CNT[$sn]:-0}"
  c3="${S3_CNT[$sn]:-0}"
  ct=$((c1 + c2))
  tmp_s="${sp}.tmp.$$"
  awk -v code="${code}" -v c1="${c1}" -v c2="${c2}" -v c3="${c3}" -v ct="${ct}" '
    !done && /^> \[← Voltar ao Índice Principal/ {
      printf "> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `%s`** · **`%d` Estado 1 + `%d` Estado 2 = `%d` símbolos (`%d` Estado 3)**\n", code, c1, c2, ct, c3
      done = 1
      next
    }
    { print }
  ' "${sp}" > "${tmp_s}"
  mv -f "${tmp_s}" "${sp}"
done

TMP_IDX="${INDEX_FILE}.tmp.$$"
{
  cat <<EOF
# Catálogo Canônico 3-Estados de Símbolos DRY (\`native/\`) — Índice Principal

> [!IMPORTANT]
> **Consulta Obrigatória no Passo 0b (\`AGENTS.md §4.1\` & \`SKILL.md §5\`):**
> Antes de escrever, corrigir ou otimizar qualquer constante, struct ABI, validador, redução GPU, solver, primitiva matemática ou helper em \`native/\`, localize o shard correspondente nas tabelas abaixo (todos os ${#SHARDS[@]} shards têm \`< 44 KiB\` e cabem em **1 única leitura**):
> 1. **Estado 1 — Canônico Compartilhado (\`>= 2\` usos ativos não-comentário):** reuso **obrigatório**, **zero bypass** (jamais escreva fórmula/constante/loop manual local).
> 2. **Estado 2 — Uso Único em Header/Shader Compartilhado (\`<= 1\` consumidor ativo em \`.h\`/\`.inc\`/\`.cuh\` ou helper MSL \`msl_*\`/\`Msl*\`/\`SCAR_MSL_*\` em \`scar_{metal_common.metal.inc,{codec,titan,qw4}_shaders.metal}\`):** ao surgir o **2º consumidor**, mova para o Estado 1 na mesma entrega.
> 3. **Estado 3 — Dívida DRY Aberta:** deve permanecer **\`0\` itens**. Validado automaticamente em [verify_native_gates.sh](../scripts/verify_native_gates.sh) (**Gate 3/5**, fail-closed). Após editar qualquer shard, execute \`zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh\`.
>
> **Escopo Estrito Anti-Inchaço (Fail-Closed no Gate 3/5):** liste **apenas** símbolos compartilháveis de headers (\`native/include/*.{h,inc}\`, \`native/src/cuda/scar_cuda_common.cuh\`, \`native/src/metal/scar_metal_loader.h\`, \`native/src/metal/scar_metal_common.metal.inc\`, \`native/tools/*.h\`, \`native/tests/*.h\`) e helpers MSL reutilizáveis em \`native/src/metal/scar_{codec,titan,qw4}_shaders.metal\`. **PROIBIDO** catalogar símbolos \`static\` privados de TUs (\`.c\`/\`.mm\`/\`.cu\`), entrypoints de kernel GPU (\`k_*\`) ou changelogs históricos de waves/gates/arquivos consumidores nas descrições.
>
> **Regra Inviolável de GPU:** toda abstração compartilhada consiste exclusivamente em **constantes *compile-time* (\`#define\`/\`constexpr\`) e funções *inline*/*device* sem estado (\`SCAR_M2E_FN\`/\`SCAR_HD\`/\`SCAR_DEV\`) — ZERO variáveis globais mutáveis em VRAM**.

---

## 1. Índice Rápido por Categoria (\`${#SHARDS[@]}\` Shards · \`${TOTAL_E1}\` E1 + \`${TOTAL_E2}\` E2 = \`${TOTAL_ALL}\` Símbolos · \`${TOTAL_E3}\` E3)

| Cat | Shard | E1 | E2 | E3 | Total | Escopo & Palavras-Chave |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
EOF
  for sp in "${SHARDS[@]}"; do
    sn="${sp:t}"
    code="${SHARD_CODE[$sn]:-${sn%.md}}"
    kw="${SHARD_KW[$sn]:-Shard ${code}}"
    c1="${S1_CNT[$sn]:-0}"
    c2="${S2_CNT[$sn]:-0}"
    c3="${S3_CNT[$sn]:-0}"
    ct=$((c1 + c2))
    printf '| `%s` | [`dry_catalog/%s`](./dry_catalog/%s) | `%d` | `%d` | `%d` | `%d` | %s |\n' \
      "${code}" "${sn}" "${sn}" "${c1}" "${c2}" "${c3}" "${ct}" "${kw}"
  done
  printf '| **Total** | **`%d` shards em `./dry_catalog/`** | **`%d`** | **`%d`** | **`%d`** | **`%d`** | Todos `< 44 KiB` (leitura em 1 passo) |\n' \
    "${#SHARDS[@]}" "${TOTAL_E1}" "${TOTAL_E2}" "${TOTAL_E3}" "${TOTAL_ALL}"

  cat <<'EOF'

---

## 2. Índice Reverso por Arquivo-Fonte (`native/...` → Shard)

Ao editar qualquer arquivo em `native/`, abra diretamente o(s) shard(s) listado(s) abaixo:

| Arquivo-Fonte em `native/` | Shards (contagem `E1/E2`) | Total |
| :--- | :--- | :---: |
EOF
  for fpath in "${(@ko)ALL_FILES}"; do
    parts=()
    ftot=0
    for sp in "${SHARDS[@]}"; do
      sn="${sp:t}"
      fe1="${F_S1["${fpath}|${sn}"]:-0}"
      fe2="${F_S2["${fpath}|${sn}"]:-0}"
      if (( fe1 + fe2 > 0 )); then
        code="${SHARD_CODE[$sn]:-${sn%.md}}"
        parts+=( "[\`${code}\`](./dry_catalog/${sn}) (\`${fe1}/${fe2}\`)" )
        ftot=$((ftot + fe1 + fe2))
      fi
    done
    joined="${(j:, :)parts}"
    printf '| `%s` | %s | `%d` |\n' "${fpath}" "${joined}" "${ftot}"
  done

  cat <<'EOF'

---

## 3. Busca Instantânea por Símbolo

```zsh
# Localizar qualquer símbolo (Estado 1 ou Estado 2) nos shards em < 5 ms:
grep -rn '`nome_do_simbolo`' .agents/skills/scar-native-engineering/references/dry_catalog/

# Após adicionar, remover ou promover símbolos em qualquer shard, ressincronizar este índice:
zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh
```
EOF
} > "${TMP_IDX}"

mv -f "${TMP_IDX}" "${INDEX_FILE}"
echo "[OK] Synced DRY catalog master index: ${#SHARDS[@]} shards, ${TOTAL_E1} E1 + ${TOTAL_E2} E2 = ${TOTAL_ALL} symbols (${TOTAL_E3} E3) -> ${INDEX_FILE}"
