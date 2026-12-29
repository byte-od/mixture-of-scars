#!/usr/bin/env zsh
# .agents/skills/scar-native-engineering/scripts/verify_native_gates.sh
# Gate automatizado soberano para native/ (Headers C11/C++20, CUDA sm_80, Auditoria Estática, ASan/UBSan e Metal -O3)

set -euo pipefail
setopt null_glob

SCRIPT_DIR="${0:A:h}"
REPO_ROOT="${SCRIPT_DIR:h:h:h:h}"
[[ -d "${REPO_ROOT}/native" ]] || REPO_ROOT="$(pwd)"
NATIVE_DIR="${REPO_ROOT}/native"
CUDA_STUB="${SCRIPT_DIR:h}/resources/cuda_stub"
MODE="${1---full}"
if [[ "$#" -gt 1 || ( "${MODE}" != "--full" && "${MODE}" != "--quick" ) ]]; then
  echo "[FAIL] Usage: $0 [--full|--quick] (got: $*)" >&2
  exit 2
fi

cd "${NATIVE_DIR}"

echo "=== [Gate 1/5] Headers C11 & C++20 Domain-Scoped DAG (-Wall -Wextra -Wconversion -Wshadow -Werror) ==="
INC_CORE=( -Iinclude/core )
INC_CODEC=( -Iinclude/core -Iinclude/codec )
INC_TITAN=( -Iinclude/core -Iinclude/ai/titan )
INC_POC=( -Iinclude/core -Iinclude/codec -Iinclude/ai/poc )

SYMLINKS=( (include|src|tools|tests)(N@) (include|src|tools|tests)/**/*(ND@) )
if [[ "${#SYMLINKS[@]}" -ne 0 ]]; then
  echo "[FAIL] Gate 1 detected forbidden symlink(s) in native/{include,src,tools,tests}: ${SYMLINKS[*]}" >&2
  exit 1
fi
ALL_INC_FILES=( include/**/*(ND.) )
for inc_f in "${ALL_INC_FILES[@]}"; do
  if [[ ! "${inc_f}" =~ '^include/(core|codec|ai/titan|ai/poc)/[^./][^/]*\.(h|inc)$' ]]; then
    echo "[FAIL] Gate 1 detected unauthorized/stray file under native/include/: ${inc_f}" >&2
    exit 1
  fi
  if [[ "${inc_f}" == *.inc && "${inc_f}" != include/core/*.inc && "${inc_f}" != include/ai/poc/*.inc ]]; then
    echo "[FAIL] Gate 1 detected .inc file outside core/ or ai/poc/: ${inc_f}" >&2
    exit 1
  fi
done
CORE_HDRS=( include/core/*.h(N.) )
CODEC_HDRS=( include/codec/*.h(N.) )
TITAN_HDRS=( include/ai/titan/*.h(N.) )
POC_HDRS=( include/ai/poc/*.h(N.) )
if [[ "${#CORE_HDRS[@]}" -lt 6 || "${#CODEC_HDRS[@]}" -lt 2 || "${#TITAN_HDRS[@]}" -lt 1 || "${#POC_HDRS[@]}" -lt 4 ]]; then
  echo "[FAIL] Gate 1 header count floor failed (core=${#CORE_HDRS[@]}, codec=${#CODEC_HDRS[@]}, titan=${#TITAN_HDRS[@]}, poc=${#POC_HDRS[@]})!" >&2
  exit 1
fi
check_hdrs() {
  local dual_v1="$1"; shift
  local -a inc_flags=()
  while [[ "$#" -gt 0 && "$1" != "--" ]]; do inc_flags+=( "$1" ); shift; done
  shift
  local -a v1_list=( 0 )
  if [[ "${dual_v1}" == "1" ]]; then v1_list=( 0 1 ); fi
  for v1_flag in "${v1_list[@]}"; do
    for h in "$@"; do
      clang -std=c11 -x c-header -DSCAR_ENABLE_V1="${v1_flag}" "${inc_flags[@]}" -Wall -Wextra -Wconversion -Wshadow -Werror -fsyntax-only "$h"
      clang++ -std=c++20 -x c++-header -DSCAR_ENABLE_V1="${v1_flag}" "${inc_flags[@]}" -Wall -Wextra -Wconversion -Wshadow -Werror -fsyntax-only "$h"
    done
  done
}
check_hdrs 1 "${INC_CORE[@]}" -- "${CORE_HDRS[@]}" tests/core/scar_test_common.h
check_hdrs 0 "${INC_CODEC[@]}" -- "${CODEC_HDRS[@]}"
check_hdrs 0 "${INC_TITAN[@]}" -- "${TITAN_HDRS[@]}"
check_hdrs 1 "${INC_POC[@]}" -- "${POC_HDRS[@]}" include/ai/poc/scar_qw4_math.inc include/ai/poc/scar_qw4_gpu_abi.inc tests/poc/scar_qw4_test_fixture.h tools/poc/scar_qw4_tool_common.h
if [[ "$(uname -s)" == "Darwin" ]]; then
  clang++ -std=c++20 -x objective-c++-header -fobjc-arc "${INC_CORE[@]}" -Isrc/core/metal \
    -Wall -Wextra -Wconversion -Wshadow -Werror -ffp-contract=off -fsyntax-only src/core/metal/scar_metal_loader.h
  for v1_flag in 0 1; do
    clang++ -std=c++20 -x objective-c++-header -fobjc-arc -DSCAR_ENABLE_V1="${v1_flag}" "${INC_POC[@]}" -Isrc/core/metal -Isrc/ai/poc/metal \
      -Wall -Wextra -Wconversion -Wshadow -Werror -ffp-contract=off -fsyntax-only src/ai/poc/metal/scar_qw4_metal_priv.h
  done
fi

for req_cu in src/core/cuda/scar_cuda_common.cuh src/codec/cuda/scar_scientific_cuda.cu src/ai/poc/cuda/scar_qw4_cuda.cu; do
  if [[ ! -f "$req_cu" || -L "$req_cu" || ! -s "$req_cu" ]]; then
    echo "[FAIL] Gate 2 missing/symlinked/empty required CUDA file: ${req_cu}!" >&2
    exit 1
  fi
done
CU_FILES=( (src|tools|tests)/**/*.cu(ND.) )
if [[ "${#CU_FILES[@]}" -lt 2 ]]; then
  echo "[FAIL] Gate 2 expected >= 2 CUDA .cu translation units (found ${#CU_FILES[@]})!" >&2
  exit 1
fi
CUDA_ARCHS=( sm_80 sm_89 )
if printf 'void _scar_probe_sm120(void) {}\n' | clang++ -std=c++20 -x cuda --cuda-gpu-arch=sm_120 --cuda-device-only -nocudainc -nocudalib -fsyntax-only - >/dev/null 2>&1; then
  CUDA_ARCHS+=( sm_120 )
else
  echo "[INFO] Host clang++ does not support sm_120; running mandatory CUDA architectures: ${CUDA_ARCHS[*]}"
fi
echo "=== [Gate 2/5] CUDA (${CUDA_ARCHS[*]}) Syntax, Type & LLVM IR Law-6 Verification (All ${#CU_FILES[@]} .cu TUs) ==="
verify_cuda_law6_ir() {
  local cu_file="$1"
  local gpu_arch="$2"
  shift 2
  local -a cu_inc=( "$@" )
  clang++ -std=c++20 -x cuda --cuda-gpu-arch="${gpu_arch}" --cuda-device-only -O2 -S -emit-llvm \
    -nocudainc -nocudalib -D__CUDACC__ \
    -I"${CUDA_STUB}" "${cu_inc[@]}" -Wall -Wextra -Wno-unused-parameter -Wno-pass-failed -Werror \
    "$cu_file" -o - | awk -v tu="${cu_file}[${gpu_arch}]" '
    function trim(s) { gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
    function strip_ir_comment(s,    n, i, in_q, ch) {
      if (index(s, ";") == 0) return s
      n = length(s); in_q = 0
      for (i = 1; i <= n; ++i) {
        ch = substr(s, i, 1)
        if (in_q) { if (ch == "\"") in_q = 0 }
        else if (ch == "\"") { in_q = 1 }
        else if (ch == ";") { return substr(s, 1, i - 1) }
      }
      return s
    }
    function strip_quoted_strings(s,    n, i, in_q, ch, out) {
      if (index(s, "\"") == 0) return s
      n = length(s); in_q = 0; out = ""
      for (i = 1; i <= n; ++i) {
        ch = substr(s, i, 1)
        if (in_q) { if (ch == "\"") { in_q = 0; out = out "\"" } }
        else if (ch == "\"") { in_q = 1; out = out "\"" }
        else { out = out ch }
      }
      return out
    }
    function find_matching_delim(s, open_pos, open_ch, close_ch,    n, i, depth, in_q, ch) {
      n = length(s); depth = 0; in_q = 0
      for (i = open_pos; i <= n; ++i) {
        ch = substr(s, i, 1)
        if (in_q) { if (ch == "\"") in_q = 0; continue }
        if (ch == "\"") { in_q = 1; continue }
        if (ch == open_ch) depth++
        else if (ch == close_ch) { depth--; if (depth == 0) return i }
      }
      return 0
    }
    function find_matching_lparen(s, close_pos,    i, depth, in_q, ch) {
      depth = 0; in_q = 0
      for (i = close_pos; i >= 1; --i) {
        ch = substr(s, i, 1)
        if (in_q) { if (ch == "\"") in_q = 0; continue }
        if (ch == "\"") { in_q = 1; continue }
        if (ch == ")") depth++
        else if (ch == "(") { depth--; if (depth == 0) return i }
      }
      return 0
    }
    function split_top_commas(s, out_arr,    n, i, depth, in_q, ch, cur, cnt) {
      delete out_arr
      n = length(s); depth = 0; in_q = 0; cur = ""; cnt = 0
      for (i = 1; i <= n; ++i) {
        ch = substr(s, i, 1)
        if (in_q) {
          if (ch == "\"") in_q = 0
          cur = cur ch
        } else if (ch == "\"") {
          in_q = 1; cur = cur ch
        } else if (ch == "(" || ch == "[" || ch == "{" || ch == "<") { depth++; cur = cur ch }
        else if (ch == ")" || ch == "]" || ch == "}" || ch == ">") { if (depth > 0) depth--; cur = cur ch }
        else if (ch == "," && depth == 0) { out_arr[++cnt] = trim(cur); cur = "" }
        else { cur = cur ch }
      }
      if (length(trim(cur)) > 0) out_arr[++cnt] = trim(cur)
      return cnt
    }
    function strip_top_meta(s,    parts, np, k, res) {
      np = split_top_commas(s, parts)
      res = ""
      for (k = 1; k <= np; ++k) {
        if (parts[k] ~ /^![A-Za-z0-9_.-]+/) break
        res = (k == 1) ? parts[k] : (res ", " parts[k])
      }
      return trim(res)
    }
    function split_top_to(s, out_lr,    n, i, depth, in_q, ch, prev_ch, rem) {
      out_lr[1] = trim(s); out_lr[2] = ""
      n = length(s); depth = 0; in_q = 0
      for (i = 1; i <= n; ++i) {
        ch = substr(s, i, 1)
        if (in_q) { if (ch == "\"") in_q = 0; continue }
        if (ch == "\"") { in_q = 1; continue }
        if (ch == "(" || ch == "[" || ch == "{" || ch == "<") depth++
        else if (ch == ")" || ch == "]" || ch == "}" || ch == ">") { if (depth > 0) depth-- }
        else if (depth == 0 && ch == "t" && i > 1) {
          prev_ch = substr(s, i - 1, 1)
          if (prev_ch ~ /[ \t]/) {
            rem = substr(s, i)
            if (rem ~ /^to[ \t]+/) {
              out_lr[1] = trim(substr(s, 1, i - 1))
              out_lr[2] = strip_top_meta(substr(rem, 3))
              return 1
            }
          }
        }
      }
      return 0
    }
    function ends_with_paren_attr(pre) {
      return (pre ~ /(^|[ \t])(addrspace|align|alignstack|allockind|allocsize|captures|dead_on_return|denormal_fpenv|dereferenceable(_or_null)?|memory|nofpclass|range|uwtable|vscale_range)$/) ? 1 : 0
    }
    function strip_leading_attrs(s, include_cc,    t, lp, rp, moved) {
      t = trim(s)
      while (1) {
        moved = 0
        if (sub(/^(fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|dso_local|noundef|nonnull|signext|zeroext|noext|inreg|noalias|nocapture|nofree|readonly|writeonly|readnone|returned|immarg|writable|dead_on_unwind|dead_on_return|allocalign|allocptr|nest|swiftself|swifterror|swiftasync|align[ \t]+[0-9]+)[ \t]+/, "", t)) {
          moved = 1
        } else if (sub(/^"[^"]*"([ \t]*=[ \t]*"[^"]*")?[ \t]+/, "", t)) {
          moved = 1
        } else if (include_cc && sub(/^(cc[ \t]+[0-9]+|[A-Za-z0-9_]+cc|ptx_kernel|ptx_device|spir_func|spir_kernel|amdgpu_[a-z_]+)[ \t]+/, "", t)) {
          moved = 1
        } else if (match(t, /^(byval|byref|sret|align|alignstack|addrspace|dereferenceable(_or_null)?|range|nofpclass|captures|initializes|inalloca|preallocated|elementtype|dead_on_return)\(/)) {
          lp = RLENGTH
          rp = find_matching_delim(t, lp, "(", ")")
          if (rp > lp && rp < length(t)) {
            t = trim(substr(t, rp + 1))
            moved = 1
          }
        }
        if (!moved) break
      }
      return t
    }
    function is_pure_as3_type(s,    t) {
      t = trim(s)
      if (t ~ /^ptr[ \t]+addrspace\([ \t]*3[ \t]*\)([ \t,]|$)/) return 1
      if (t ~ /^<[ \t]*(vscale[ \t]+x[ \t]+)?[0-9]+[ \t]+x[ \t]+ptr[ \t]+addrspace\([ \t]*3[ \t]*\)[ \t]*>([ \t,]|$)/) return 1
      return 0
    }
    function is_nonshared_explicit_as_type(s,    t) {
      t = trim(s)
      return (!is_pure_as3_type(t) &&
              t ~ /^(<[ \t]*(vscale[ \t]+x[ \t]+)?[0-9]+[ \t]+x[ \t]+)?ptr[ \t]+addrspace\([ \t]*[0-9]+[ \t]*\)/ &&
              t !~ /^(<[ \t]*(vscale[ \t]+x[ \t]+)?[0-9]+[ \t]+x[ \t]+)?ptr[ \t]+addrspace\([ \t]*0+[ \t]*\)/) ? 1 : 0
    }
    function extract_leading_type_end(s,    c1, c2) {
      if (match(s, /^ptr[ \t]+addrspace\([ \t]*[0-9]+[ \t]*\)([ \t,]|$)/)) {
        return index(s, ")")
      }
      if (match(s, /^ptr([ \t,]|$)/)) return 3
      c1 = substr(s, 1, 1); c2 = substr(s, 1, 2)
      if (c2 == "<{" || c1 == "<") return find_matching_delim(s, 1, "<", ">")
      if (c1 == "{") return find_matching_delim(s, 1, "{", "}")
      if (c1 == "[") return find_matching_delim(s, 1, "[", "]")
      if (c1 == "%") {
        if (match(s, /^%("[^"]*"|[A-Za-z0-9_.$-]+)/)) return RLENGTH
        return 0
      }
      if (match(s, /^(void|i[0-9]+|half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|x86_mmx|x86_amx|label|metadata|token|opaque)([ \t,]|$)/)) {
        return match(s, /^[A-Za-z0-9_]+/) ? RLENGTH : 0
      }
      return 0
    }
    function type_has_ptr_kind(ty, want_as3, vis,    t, inner, elems, ne, k, res) {
      t = trim(ty)
      if (t == "") return 0
      if (t == "opaque") return (want_as3 ? 0 : 1)
      if (is_pure_as3_type(t)) return (want_as3 ? 1 : 0)
      if (t ~ /^ptr([ \t]|$)/) return (want_as3 ? 0 : 1)
      if (t ~ /^<\{/ || t ~ /^\{/) {
        inner = (substr(t, 1, 2) == "<{") ? substr(t, 3, length(t) - 4) : substr(t, 2, length(t) - 2)
        ne = split_top_commas(inner, elems)
        for (k = 1; k <= ne; ++k) if (type_has_ptr_kind(elems[k], want_as3, vis)) return 1
        return 0
      }
      if (t ~ /^</) {
        inner = trim(substr(t, 2, length(t) - 2))
        if (match(inner, /^(vscale[ \t]+x[ \t]+)?[0-9]+[ \t]+x[ \t]+/)) {
          return type_has_ptr_kind(substr(inner, RLENGTH + 1), want_as3, vis)
        }
        return 0
      }
      if (t ~ /^\[/) {
        inner = trim(substr(t, 2, length(t) - 2))
        if (match(inner, /^[0-9]+[ \t]+x[ \t]+/)) {
          return type_has_ptr_kind(substr(inner, RLENGTH + 1), want_as3, vis)
        }
        return 0
      }
      if (t ~ /^%("[^"]*"|[A-Za-z0-9_.$-]+)$/) {
        if (t in vis) return 0
        if (!(t in type_def)) return (want_as3 ? 0 : 1)
        vis[t] = 1
        res = type_has_ptr_kind(type_def[t], want_as3, vis)
        delete vis[t]
        return res
      }
      return 0
    }
    function leading_type_has_ptr_kind(s, want_as3,    t, te, vis) {
      t = trim(s)
      if (t == "") return 0
      te = extract_leading_type_end(t)
      if (te <= 0) return 0
      delete vis
      return type_has_ptr_kind(substr(t, 1, te), want_as3, vis)
    }
    function is_ptr_or_agg_type(s) { return leading_type_has_ptr_kind(s, 0) }
    function is_as3_or_agg_type(s) { return leading_type_has_ptr_kind(s, 1) }
    function extract_trailing_ssa(s,    tok) {
      if (match(s, /(^|[ \t])%("[^"]*"|[A-Za-z0-9_.$-]+)$/)) {
        tok = substr(s, RSTART, RLENGTH)
        sub(/^[ \t]+/, "", tok)
        return tok
      }
      return ""
    }
    function parse_ssa_assign(line, out_lr,    lhs) {
      if (!match(line, /^[ \t]*%("[^"]*"|[A-Za-z0-9_.$-]+)[ \t]*=/)) return 0
      lhs = substr(line, RSTART, RLENGTH)
      sub(/[ \t]*=$/, "", lhs)
      out_lr[1] = trim(lhs)
      out_lr[2] = substr(line, RSTART + RLENGTH)
      return 1
    }
    function has_generic_smem_cast(s,    u) {
      u = strip_quoted_strings(s)
      return (u ~ /addrspacecast[ \t]*\([ \t]*(<[ \t]*(vscale[ \t]+x[ \t]+)?[0-9]+[ \t]+x[ \t]+)?ptr[ \t]+addrspace\([ \t]*3[ \t]*\)/) ? 1 : 0
    }
    function classify_ptr_val(v, out_b,    t, te, val, u, vis, c1, c2, inner, elems, ne, k, eb, tok, ce_lp, ce_op, lr) {
      t = trim(v)
      out_b[1] = 0; out_b[2] = 0
      if (t == "" || t ~ /(^|[ \t])(undef|poison)$/) return
      val = t
      te = extract_leading_type_end(t)
      if (te > 0 && te < length(t)) {
        val = trim(substr(t, te + 1))
        if (length(val) > 0 && substr(val, 1, 1) != "(") {
          delete vis
          if (!type_has_ptr_kind(substr(t, 1, te), 0, vis)) return
          val = strip_leading_attrs(val, 0)
        } else {
          val = t
        }
      }
      if (val == "" || val ~ /^(undef|poison)$/) return
      c1 = substr(val, 1, 1); c2 = substr(val, 1, 2)
      if ((c2 == "<{" && substr(val, length(val) - 1, 2) == "}>" && find_matching_delim(val, 1, "<", ">") == length(val)) ||
          (c1 == "{" && substr(val, length(val), 1) == "}" && find_matching_delim(val, 1, "{", "}") == length(val)) ||
          (c1 == "[" && substr(val, length(val), 1) == "]" && find_matching_delim(val, 1, "[", "]") == length(val)) ||
          (c1 == "<" && c2 != "<{" && substr(val, length(val), 1) == ">" && find_matching_delim(val, 1, "<", ">") == length(val))) {
        inner = (c2 == "<{") ? substr(val, 3, length(val) - 4) : substr(val, 2, length(val) - 2)
        ne = split_top_commas(inner, elems)
        for (k = 1; k <= ne; ++k) {
          classify_ptr_val(elems[k], eb)
          if (eb[1]) out_b[1] = 1
          if (eb[2]) out_b[2] = 1
        }
        return
      }
      if (substr(val, length(val), 1) == ")" &&
          match(val, /^(getelementptr([ \t]+(inbounds|nuw|nusw|inrange\([ \t]*-?[0-9]+[ \t]*,[ \t]*-?[0-9]+[ \t]*\)))*|addrspacecast|bitcast|splat|inttoptr|blockaddress|shufflevector|select|insertelement|insertvalue|extractelement|extractvalue)[ \t]*\(/)) {
        ce_lp = RLENGTH
        if (find_matching_delim(val, ce_lp, "(", ")") == length(val)) {
          ce_op = substr(val, 1, ce_lp - 1)
          sub(/[ \t].*$/, "", ce_op)
          inner = substr(val, ce_lp + 1, length(val) - ce_lp - 1)
          if (ce_op == "inttoptr" || ce_op == "blockaddress") {
            out_b[2] = 1
            return
          } else if (ce_op == "splat") {
            classify_ptr_val(inner, out_b)
            return
          } else if (ce_op == "addrspacecast") {
            if (split_top_to(inner, lr)) {
              if (is_pure_as3_type(lr[2])) return
              if (is_pure_as3_type(lr[1])) { out_b[1] = 1; return }
              classify_ptr_val(lr[1], out_b)
              return
            }
          } else if (ce_op == "bitcast") {
            if (split_top_to(inner, lr)) {
              classify_ptr_val(lr[1], out_b)
              return
            }
          } else if (ce_op == "getelementptr") {
            ne = split_top_commas(inner, elems)
            if (ne >= 2) classify_ptr_val(elems[2], out_b)
            return
          } else if (ce_op == "select") {
            ne = split_top_commas(inner, elems)
            if (ne >= 3) {
              classify_ptr_val(elems[2], eb)
              if (eb[1]) out_b[1] = 1; if (eb[2]) out_b[2] = 1
              classify_ptr_val(elems[3], eb)
              if (eb[1]) out_b[1] = 1; if (eb[2]) out_b[2] = 1
            }
            return
          } else if (ce_op == "shufflevector" || ce_op == "insertelement" || ce_op == "insertvalue") {
            ne = split_top_commas(inner, elems)
            if (ne >= 2) {
              classify_ptr_val(elems[1], eb)
              if (eb[1]) out_b[1] = 1; if (eb[2]) out_b[2] = 1
              classify_ptr_val(elems[2], eb)
              if (eb[1]) out_b[1] = 1; if (eb[2]) out_b[2] = 1
            }
            return
          } else if (ce_op == "extractelement" || ce_op == "extractvalue") {
            ne = split_top_commas(inner, elems)
            if (ne >= 1) classify_ptr_val(elems[1], out_b)
            return
          }
        }
      }
      if (has_generic_smem_cast(val)) {
        out_b[1] = 1
        u = strip_quoted_strings(val)
        if (u ~ /(^|[^A-Za-z0-9_@%.$-])zeroinitializer([^A-Za-z0-9_.$-]|$)/ ||
            u ~ /(^|[^A-Za-z0-9_@%.$-])ptr>?[ \t]+(null|inttoptr|blockaddress|addrspacecast[ \t]*\([ \t]*(<[ \t]*(vscale[ \t]+x[ \t]+)?[0-9]+[ \t]+x[ \t]+)?ptr[ \t]+addrspace\([ \t]*[012456789]|@)/) {
          out_b[2] = 1
        }
        return
      }
      tok = extract_trailing_ssa(val)
      if (tok != "") {
        if (tok in may_smem) out_b[1] = 1
        if (tok in may_non_smem) out_b[2] = 1
        return
      }
      out_b[2] = 1
    }
    function mark_bits(lhs, bs, bn) {
      if (bs && !(lhs in may_smem)) { may_smem[lhs] = 1; changed = 1 }
      if (bn && !(lhs in may_non_smem)) { may_non_smem[lhs] = 1; changed = 1 }
    }
    function strip_trailing_fn_sig(s,    t, open_pos, pre) {
      t = trim(s)
      while (length(t) > 1 && substr(t, length(t), 1) == ")") {
        open_pos = find_matching_lparen(t, length(t))
        if (open_pos <= 1) break
        pre = substr(t, 1, open_pos - 1)
        if (ends_with_paren_attr(pre)) break
        t = trim(pre)
      }
      return t
    }
    function strip_atomic_tail(s,    t) {
      t = trim(s)
      sub(/([ \t]+syncscope\("[^"]*"\))?[ \t]+(unordered|monotonic|acquire|release|acq_rel|seq_cst)([ \t]+(unordered|monotonic|acquire|release|acq_rel|seq_cst))?$/, "", t)
      return trim(t)
    }
    function extract_atomic_parts(stmt, is_cmpxchg, out_pv,    ab, parts, np) {
      out_pv[1] = ""; out_pv[2] = ""
      ab = stmt
      if (is_cmpxchg) {
        sub(/^[ \t]*cmpxchg[ \t]+(weak[ \t]+)?(volatile[ \t]+)?/, "", ab)
        np = split_top_commas(ab, parts)
        if (np >= 3) { out_pv[1] = trim(parts[1]); out_pv[2] = strip_atomic_tail(parts[3]); return 1 }
      } else {
        sub(/^[ \t]*atomicrmw[ \t]+(volatile[ \t]+)?[A-Za-z0-9_]+[ \t]+/, "", ab)
        np = split_top_commas(ab, parts)
        if (np >= 2) { out_pv[1] = trim(parts[1]); out_pv[2] = strip_atomic_tail(parts[2]); return 1 }
      }
      return 0
    }
    function has_inline_smem_ptrtoint(line,    rest, pos, rpos, expr, lr, vb) {
      rest = strip_quoted_strings(line)
      while (match(rest, /(^|[^A-Za-z0-9_@%.$-])ptrtoint[ \t]*\(/)) {
        pos = RSTART + RLENGTH - 1
        rpos = find_matching_delim(rest, pos, "(", ")")
        if (rpos == 0) break
        expr = substr(rest, pos + 1, rpos - pos - 1)
        if (split_top_to(expr, lr)) {
          if (is_pure_as3_type(lr[1])) return 1
          if (is_ptr_or_agg_type(lr[1])) {
            classify_ptr_val(lr[1], vb)
            if (vb[1]) return 1
          }
        }
        rest = substr(rest, pos + 1)
      }
      return 0
    }
    function has_inline_smem_nonshared_ascast(line,    rest, pos, rpos, expr, lr, vb) {
      rest = strip_quoted_strings(line)
      while (match(rest, /(^|[^A-Za-z0-9_@%.$-])addrspacecast[ \t]*\(/)) {
        pos = RSTART + RLENGTH - 1
        rpos = find_matching_delim(rest, pos, "(", ")")
        if (rpos == 0) break
        expr = substr(rest, pos + 1, rpos - pos - 1)
        if (split_top_to(expr, lr)) {
          if (is_ptr_or_agg_type(lr[1])) {
            classify_ptr_val(lr[1], vb)
            if (vb[1] && vb[2]) return 1
            if (is_nonshared_explicit_as_type(lr[2]) && vb[1]) return 1
          } else if (is_nonshared_explicit_as_type(lr[2]) && is_pure_as3_type(lr[1])) {
            return 1
          }
        }
        rest = substr(rest, pos + 1)
      }
      return 0
    }
    function parse_select_arms(rhs, out_v,    body, parts, np, a1, a2) {
      body = rhs
      sub(/^[ \t]*select[ \t]+/, "", body)
      np = split_top_commas(body, parts)
      if (np < 3) return 0
      a1 = trim(parts[2]); a2 = trim(parts[3])
      if (!is_ptr_or_agg_type(a1) || !is_ptr_or_agg_type(a2)) return 0
      out_v[1] = a1
      out_v[2] = a2
      return 1
    }
    function parse_phi_bits(rhs, out_b,    rest, te, pairs, np, k, chunk, kv, nkv, vb) {
      out_b[1] = 0; out_b[2] = 0
      rest = rhs
      sub(/^[ \t]*phi[ \t]+/, "", rest)
      if (!is_ptr_or_agg_type(rest)) return 0
      te = extract_leading_type_end(rest)
      if (te <= 0) return 0
      rest = trim(substr(rest, te + 1))
      np = split_top_commas(rest, pairs)
      for (k = 1; k <= np; ++k) {
        if (pairs[k] ~ /^![A-Za-z0-9_.-]+/) break
        chunk = trim(pairs[k])
        if (substr(chunk, 1, 1) != "[" || substr(chunk, length(chunk), 1) != "]") continue
        chunk = substr(chunk, 2, length(chunk) - 2)
        nkv = split_top_commas(chunk, kv)
        if (nkv >= 2) {
          classify_ptr_val(kv[1], vb)
          if (vb[1]) out_b[1] = 1
          if (vb[2]) out_b[2] = 1
        }
      }
      return 1
    }
    function find_fn_header_sig(hdr, out_fn,    n, i, depth, in_q, ch, rem, lp) {
      out_fn[1] = ""; out_fn[2] = 0
      n = length(hdr); depth = 0; in_q = 0
      for (i = 1; i <= n; ++i) {
        ch = substr(hdr, i, 1)
        if (in_q) { if (ch == "\"") in_q = 0; continue }
        if (ch == "\"") { in_q = 1; continue }
        if (ch == "(" || ch == "[" || ch == "{" || ch == "<") depth++
        else if (ch == ")" || ch == "]" || ch == "}" || ch == ">") { if (depth > 0) depth-- }
        else if (depth == 0 && ch == "@") {
          rem = substr(hdr, i)
          if (match(rem, /^@("[^"]*"|[^(\t ]+)[ \t]*\(/)) {
            lp = i + RLENGTH - 1
            out_fn[2] = lp
            if (match(rem, /^@("[^"]*"|[^(\t ]+)/)) out_fn[1] = substr(rem, 1, RLENGTH)
            return 1
          }
        }
      }
      return 0
    }
    function find_operand_bundles(tail_s,    n, i, depth, in_q, ch, rem, bclose) {
      n = length(tail_s); depth = 0; in_q = 0
      for (i = 1; i <= n; ++i) {
        ch = substr(tail_s, i, 1)
        if (in_q) { if (ch == "\"") in_q = 0; continue }
        if (ch == "\"") { in_q = 1; continue }
        if (depth == 0 && ch == "[") {
          rem = substr(tail_s, i)
          if (rem ~ /^\[[ \t]*"/) {
            bclose = find_matching_delim(tail_s, i, "[", "]")
            if (bclose > i + 1) return substr(tail_s, i + 1, bclose - i - 1)
            return ""
          }
        }
        if (ch == "(" || ch == "[" || ch == "{" || ch == "<") depth++
        else if (ch == ")" || ch == "]" || ch == "}" || ch == ">") { if (depth > 0) depth-- }
      }
      return ""
    }
    function find_call_callee(line, out_c,    cpos, crest, c_d, c_q, c_n, c_i, c_ch, rem, j, j_q, j_ch, arg_open, arg_close, rpos, pre, before_args, ce_open, ce_pre, aend) {
      out_c[1] = ""; out_c[2] = 0; out_c[3] = ""; out_c[4] = ""
      if (!match(line, /^[ \t]*(%("[^"]*"|[A-Za-z0-9_.$-]+)[ \t]*=[ \t]*)?((tail|musttail|notail)[ \t]+)?(call|callbr|invoke)[ \t]+/)) return 0
      cpos = RSTART + RLENGTH
      crest = substr(line, cpos)
      c_d = 0; c_q = 0; c_n = length(crest)
      # 1) Inline PTX asm (call/callbr/invoke ... asm ...)
      for (c_i = 1; c_i <= c_n; ++c_i) {
        c_ch = substr(crest, c_i, 1)
        if (c_q) { if (c_ch == "\"") c_q = 0; continue }
        if (c_ch == "\"") { c_q = 1; continue }
        if (c_ch == "(" || c_ch == "{" || c_ch == "[" || c_ch == "<") { c_d++ }
        else if (c_ch == ")" || c_ch == "}" || c_ch == "]" || c_ch == ">") { if (c_d > 0) c_d-- }
        else if (c_d == 0 && c_ch == "a" && (c_i == 1 || substr(crest, c_i - 1, 1) ~ /[] \t)>}]/)) {
          rem = substr(crest, c_i)
          if (rem ~ /^asm([ \t"]|$)/) {
            j_q = 0
            for (j = c_i + 3; j <= c_n; ++j) {
              j_ch = substr(crest, j, 1)
              if (j_q) { if (j_ch == "\"") j_q = 0; continue }
              if (j_ch == "\"") { j_q = 1; continue }
              if (j_ch == "(") {
                out_c[1] = "asm"
                out_c[2] = cpos + j
                out_c[3] = trim(substr(crest, 1, c_i - 1))
                aend = find_matching_delim(crest, j, "(", ")")
                if (aend > j) out_c[4] = find_operand_bundles(substr(crest, aend + 1))
                return 1
              }
            }
          }
        }
      }
      # 2) General call/callbr/invoke: locate last non-attribute top-level (...) before bundles/#N/to label/, !meta
      c_d = 0; c_q = 0; arg_open = 0; arg_close = 0
      for (c_i = 1; c_i <= c_n; ++c_i) {
        c_ch = substr(crest, c_i, 1)
        if (c_q) { if (c_ch == "\"") c_q = 0; continue }
        if (c_ch == "\"") { c_q = 1; continue }
        if (c_d == 0) {
          rem = substr(crest, c_i)
          if (c_ch == "[" && rem ~ /^\[[ \t]*"/) break
          if (c_ch == "#" && rem ~ /^#[0-9]+/) break
          if (c_ch == "," && rem ~ /^,[ \t]*!/) break
          if (c_ch == "t" && (c_i == 1 || substr(crest, c_i - 1, 1) ~ /[ \t]/) && rem ~ /^to[ \t]+label[ \t]/) break
          if (c_ch == "(") {
            rpos = find_matching_delim(crest, c_i, "(", ")")
            if (rpos == 0) break
            pre = substr(crest, 1, c_i - 1)
            if (!ends_with_paren_attr(pre)) {
              arg_open = c_i; arg_close = rpos
            }
            c_i = rpos
            continue
          }
        }
        if (c_ch == "(" || c_ch == "{" || c_ch == "[" || c_ch == "<") c_d++
        else if (c_ch == ")" || c_ch == "}" || c_ch == "]" || c_ch == ">") { if (c_d > 0) c_d-- }
      }
      if (arg_open <= 1 || arg_close <= arg_open) return 0
      out_c[2] = cpos + arg_open
      out_c[4] = find_operand_bundles(substr(crest, arg_close + 1))
      before_args = trim(substr(crest, 1, arg_open - 1))
      if (match(before_args, /(^|[] \t)>}])[@%]("[^"]*"|[A-Za-z0-9_.$-]+)$/)) {
        if (substr(before_args, RSTART, 1) ~ /^[]}>)]$/) {
          out_c[1] = substr(before_args, RSTART + 1, RLENGTH - 1)
          out_c[3] = trim(substr(before_args, 1, RSTART))
        } else {
          out_c[1] = trim(substr(before_args, RSTART, RLENGTH))
          out_c[3] = trim(substr(before_args, 1, RSTART - 1))
        }
        return 1
      }
      if (substr(before_args, length(before_args), 1) == ")") {
        ce_open = find_matching_lparen(before_args, length(before_args))
        if (ce_open > 1) {
          ce_pre = trim(substr(before_args, 1, ce_open - 1))
          sub(/[ \t]*(inbounds|nuw|nusw|exact|inrange\([ \t]*-?[0-9]+[ \t]*,[ \t]*-?[0-9]+[ \t]*\))([ \t]+(inbounds|nuw|nusw|exact|inrange\([ \t]*-?[0-9]+[ \t]*,[ \t]*-?[0-9]+[ \t]*\)))*$/, "", ce_pre)
          if (sub(/(^|[ \t])(inttoptr|addrspacecast|bitcast|getelementptr|select|extractvalue|extractelement)$/, "", ce_pre)) {
            out_c[1] = "<constexpr>"
            out_c[3] = trim(ce_pre)
            return 1
          }
        }
      }
      out_c[1] = "<indirect>"
      sub(/(^|[ \t])[^ \t]+$/, "", before_args)
      out_c[3] = trim(before_args)
      return 1
    }
    function extract_call_args(line, astart, out_arr,    close_pos) {
      delete out_arr
      if (astart <= 1) return 0
      close_pos = find_matching_delim(line, astart - 1, "(", ")")
      if (close_pos <= astart) return 0
      return split_top_commas(substr(line, astart, close_pos - astart), out_arr)
    }
    function check_mixed_ptr_operand(op, kind, line,    vb) {
      if (is_ptr_or_agg_type(op)) {
        classify_ptr_val(op, vb)
        if (vb[1] && vb[2]) {
          printf "[FAIL] Law-6 IR violation (%s %s): %s uses mixed .shared/non-.shared ptr: %s\n", tu, fn, kind, trim(line) > "/dev/stderr"
          bad++
        }
      }
    }
    function audit_func(    k, line, ssa, has_ssa, lhs, body, parts, np, lr, base, b1, b2, sv, pb, pi, pl, p_parts, p_np, p_te, p_rest, p_tok, next_anon, callee, astart, narg, ai, aarr, val, vb, is_direct, fnsig, p_open, p_close, ci, rty, ldy, st_body, apv, has_s, has_n, has_ptr_arg, is_wl, b_arr, nb, bi, b_open, b_args, nbg, bg_i, pt_idx) {
      delete may_smem
      delete may_non_smem
      # Seed function parameters anchored at top-level @fn_name( outside quotes (handling named, numbered, and unnamed params)
      p_open = 0
      if (find_fn_header_sig(fn_hdr, fnsig)) {
        if (fnsig[1] != "") fn = fnsig[1]
        p_open = fnsig[2]
      }
      if (p_open > 0) {
        p_close = find_matching_delim(fn_hdr, p_open, "(", ")")
        if (p_close > p_open + 1) {
          pl = substr(fn_hdr, p_open + 1, p_close - p_open - 1)
          p_np = split_top_commas(pl, p_parts)
          next_anon = 0
          for (pi = 1; pi <= p_np; ++pi) {
            if (p_parts[pi] == "...") continue
            p_te = extract_leading_type_end(p_parts[pi])
            p_rest = (p_te > 0) ? trim(substr(p_parts[pi], p_te + 1)) : ((p_parts[pi] ~ /[ \t]/) ? p_parts[pi] : "")
            p_tok = extract_trailing_ssa(p_rest)
            if (p_tok == "") p_tok = "%" (next_anon++)
            else if (p_tok ~ /^%[0-9]+$/) next_anon = substr(p_tok, 2) + 1
            if (is_ptr_or_agg_type(p_parts[pi])) may_non_smem[p_tok] = 1
          }
        }
      }
      changed = 1
      while (changed) {
        changed = 0
        for (k = 1; k <= ni; ++k) {
          line = inst[k]
          if (!parse_ssa_assign(line, ssa)) continue
          lhs = ssa[1]; body = ssa[2]
          if (body ~ /^[ \t]*addrspacecast[ \t]+/) {
            base = body; sub(/^[ \t]*addrspacecast[ \t]+/, "", base)
            if (split_top_to(base, lr) && !is_pure_as3_type(lr[2])) {
              if (is_pure_as3_type(lr[1])) {
                mark_bits(lhs, 1, 0)
              } else {
                classify_ptr_val(lr[1], vb)
                mark_bits(lhs, vb[1], vb[2])
              }
            }
          } else if (body ~ /^[ \t]*getelementptr[ \t]+/) {
            base = body; sub(/^[ \t]*getelementptr[ \t]+/, "", base)
            np = split_top_commas(base, parts)
            if (np >= 2 && is_ptr_or_agg_type(parts[2])) {
              classify_ptr_val(parts[2], vb)
              mark_bits(lhs, vb[1], vb[2])
            }
          } else if (body ~ /^[ \t]*bitcast[ \t]+/) {
            base = body; sub(/^[ \t]*bitcast[ \t]+/, "", base)
            if (split_top_to(base, lr) && is_ptr_or_agg_type(lr[2])) {
              classify_ptr_val(lr[1], vb)
              mark_bits(lhs, vb[1], vb[2])
            }
          } else if (body ~ /^[ \t]*freeze[ \t]+/) {
            val = body; sub(/^[ \t]*freeze[ \t]+/, "", val)
            val = strip_top_meta(val)
            if (is_ptr_or_agg_type(val)) {
              classify_ptr_val(val, vb)
              mark_bits(lhs, vb[1], vb[2])
            }
          } else if (body ~ /^[ \t]*phi[ \t]+/) {
            if (parse_phi_bits(body, pb)) {
              mark_bits(lhs, pb[1], pb[2])
            }
          } else if (body ~ /^[ \t]*select[ \t]+/) {
            if (parse_select_arms(body, sv)) {
              classify_ptr_val(sv[1], b1)
              classify_ptr_val(sv[2], b2)
              mark_bits(lhs, (b1[1] || b2[1]), (b1[2] || b2[2]))
            }
          } else if (body ~ /^[ \t]*(insertvalue|insertelement|shufflevector)[ \t]+/) {
            base = body; sub(/^[ \t]*(insertvalue|insertelement|shufflevector)[ \t]+/, "", base)
            np = split_top_commas(base, parts)
            if (np >= 2) {
              classify_ptr_val(parts[1], b1)
              classify_ptr_val(parts[2], b2)
              mark_bits(lhs, (b1[1] || b2[1]), (b1[2] || b2[2]))
            }
          } else if (body ~ /^[ \t]*(extractvalue|extractelement)[ \t]+/) {
            base = body; sub(/^[ \t]*(extractvalue|extractelement)[ \t]+/, "", base)
            np = split_top_commas(base, parts)
            if (np >= 1) {
              classify_ptr_val(parts[1], vb)
              mark_bits(lhs, vb[1], vb[2])
            }
          } else if (body ~ /^[ \t]*alloca[ \t]+/) {
            mark_bits(lhs, 0, 1)
          } else if (body ~ /^[ \t]*inttoptr[ \t]+/) {
            base = body; sub(/^[ \t]*inttoptr[ \t]+/, "", base)
            if (split_top_to(base, lr) && !is_pure_as3_type(lr[2])) mark_bits(lhs, 0, 1)
          } else if (body ~ /^[ \t]*load[ \t]+/) {
            ldy = body; sub(/^[ \t]*load[ \t]+(atomic[ \t]+)?(volatile[ \t]+)?/, "", ldy)
            np = split_top_commas(ldy, parts)
            if (np >= 1 && is_ptr_or_agg_type(parts[1])) {
              mark_bits(lhs, 0, 1)
            }
          } else if (body ~ /^[ \t]*atomicrmw[ \t]+/) {
            if (extract_atomic_parts(body, 0, apv) && is_ptr_or_agg_type(apv[2])) mark_bits(lhs, 0, 1)
          } else if (body ~ /^[ \t]*cmpxchg[ \t]+/) {
            if (extract_atomic_parts(body, 1, apv) && is_ptr_or_agg_type(apv[2])) mark_bits(lhs, 0, 1)
          } else if (find_call_callee(line, ci)) {
            rty = strip_leading_attrs(strip_trailing_fn_sig(ci[3]), 1)
            if (is_ptr_or_agg_type(rty)) {
              callee = ci[1]
              if (callee ~ /^@(llvm\.)?nvvm\.ptr\.shared\.to\.gen(\.|$)/) {
                mark_bits(lhs, 1, 0)
              } else if (callee ~ /^@llvm\.(masked\.(load|expandload|gather)|vp\.(load|gather)|experimental\.vp\.strided\.load)(\.|$)/) {
                mark_bits(lhs, 0, 1)
                narg = extract_call_args(line, ci[2], aarr)
                pt_idx = (callee ~ /^@llvm\.masked\.(load|expandload|gather)(\.|$)/ && narg >= 3) ? narg : 0
                if (pt_idx > 0 && is_ptr_or_agg_type(aarr[pt_idx])) {
                  classify_ptr_val(aarr[pt_idx], vb)
                  mark_bits(lhs, vb[1], vb[2])
                }
              } else if (callee ~ /^@(llvm\.(ptrmask|launder\.invariant\.group|strip\.invariant\.group|ptr\.annotation|preserve\.(array|struct|union)\.access\.index)(\.|$)|memcpy$|memset$|memmove$)/) {
                narg = extract_call_args(line, ci[2], aarr)
                if (narg >= 1 && is_as3_or_agg_type(aarr[1])) {
                  mark_bits(lhs, 1, 0)
                } else if (narg >= 1 && is_ptr_or_agg_type(aarr[1])) {
                  classify_ptr_val(aarr[1], vb)
                  mark_bits(lhs, vb[1], vb[2])
                } else {
                  mark_bits(lhs, 0, 1)
                }
              } else if (callee == "asm" || callee ~ /^@(llvm|nvvm)\./) {
                narg = extract_call_args(line, ci[2], aarr)
                has_ptr_arg = 0; has_s = 0; has_n = 0
                for (ai = 1; ai <= narg; ++ai) {
                  if (is_as3_or_agg_type(aarr[ai])) { has_ptr_arg = 1; has_s = 1 }
                  if (is_ptr_or_agg_type(aarr[ai])) {
                    has_ptr_arg = 1
                    classify_ptr_val(aarr[ai], vb)
                    if (vb[1]) has_s = 1
                    if (vb[2]) has_n = 1
                  }
                }
                if (has_ptr_arg) mark_bits(lhs, has_s, has_n)
                else mark_bits(lhs, 0, 1)
              } else {
                mark_bits(lhs, 0, 1)
              }
            }
          }
        }
      }
      for (k = 1; k <= ni; ++k) {
        line = inst[k]
        if (has_inline_smem_ptrtoint(line)) {
          printf "[FAIL] Law-6 IR violation (%s %s): constant-expr ptrtoint on .shared generic ptr: %s\n", tu, fn, trim(line) > "/dev/stderr"
          bad++
        }
        if (has_inline_smem_nonshared_ascast(line)) {
          printf "[FAIL] Law-6 IR violation (%s %s): constant-expr addrspacecast of .shared/mixed ptr to invalid addrspace: %s\n", tu, fn, trim(line) > "/dev/stderr"
          bad++
        }
        has_ssa = parse_ssa_assign(line, ssa)
        lhs = has_ssa ? ssa[1] : ""
        body = has_ssa ? ssa[2] : line
        if (body ~ /^[ \t]*phi[ \t]+/) {
          if (parse_phi_bits(body, pb)) {
            if ((has_ssa && (lhs in may_smem) && (lhs in may_non_smem)) || (!has_ssa && pb[1] && pb[2])) {
              printf "[FAIL] Law-6 IR violation (%s %s): mixed .shared/non-.shared phi: %s\n", tu, fn, trim(line) > "/dev/stderr"
              bad++
            }
          }
        } else if (body ~ /^[ \t]*select[ \t]+/) {
          if (parse_select_arms(body, sv)) {
            classify_ptr_val(sv[1], b1)
            classify_ptr_val(sv[2], b2)
            if ((has_ssa && (lhs in may_smem) && (lhs in may_non_smem)) || (!has_ssa && (b1[1] || b2[1]) && (b1[2] || b2[2]))) {
              printf "[FAIL] Law-6 IR violation (%s %s): mixed .shared/non-.shared select: %s\n", tu, fn, trim(line) > "/dev/stderr"
              bad++
            }
          }
        } else if (body ~ /^[ \t]*extractelement[ \t]+/) {
          base = body; sub(/^[ \t]*extractelement[ \t]+/, "", base)
          np = split_top_commas(base, parts)
          if (np >= 1 && is_ptr_or_agg_type(parts[1])) {
            classify_ptr_val(parts[1], vb)
            if ((has_ssa && (lhs in may_smem) && (lhs in may_non_smem)) || (!has_ssa && vb[1] && vb[2])) {
              printf "[FAIL] Law-6 IR violation (%s %s): mixed .shared/non-.shared extractelement: %s\n", tu, fn, trim(line) > "/dev/stderr"
              bad++
            }
          }
        } else if (body ~ /^[ \t]*ptrtoint[ \t]+/) {
          base = body; sub(/^[ \t]*ptrtoint[ \t]+/, "", base)
          if (split_top_to(base, lr)) {
            val = lr[1]
            if (is_pure_as3_type(val)) {
              printf "[FAIL] Law-6 IR violation (%s %s): ptrtoint on .shared ptr: %s\n", tu, fn, trim(line) > "/dev/stderr"
              bad++
            } else if (is_ptr_or_agg_type(val)) {
              classify_ptr_val(val, vb)
              if (vb[1]) {
                printf "[FAIL] Law-6 IR violation (%s %s): ptrtoint on .shared generic ptr: %s\n", tu, fn, trim(line) > "/dev/stderr"
                bad++
              }
            }
          }
        } else if (body ~ /^[ \t]*addrspacecast[ \t]+/) {
          base = body; sub(/^[ \t]*addrspacecast[ \t]+/, "", base)
          if (split_top_to(base, lr)) {
            check_mixed_ptr_operand(lr[1], "addrspacecast", line)
            if (is_nonshared_explicit_as_type(lr[2])) {
              if (is_pure_as3_type(lr[1])) {
                printf "[FAIL] Law-6 IR violation (%s %s): addrspacecast .shared ptr to non-shared addrspace: %s\n", tu, fn, trim(line) > "/dev/stderr"
                bad++
              } else if (is_ptr_or_agg_type(lr[1])) {
                classify_ptr_val(lr[1], vb)
                if (vb[1]) {
                  printf "[FAIL] Law-6 IR violation (%s %s): addrspacecast .shared generic ptr to non-shared addrspace: %s\n", tu, fn, trim(line) > "/dev/stderr"
                  bad++
                }
              }
            }
          }
        } else if (body ~ /^[ \t]*load[ \t]+/) {
          ldy = body; sub(/^[ \t]*load[ \t]+(atomic[ \t]+)?(volatile[ \t]+)?/, "", ldy)
          np = split_top_commas(ldy, parts)
          if (np >= 2) check_mixed_ptr_operand(strip_atomic_tail(parts[2]), "load", line)
        } else if (body ~ /^[ \t]*ret[ \t]+/) {
          val = body; sub(/^[ \t]*ret[ \t]+/, "", val)
          val = strip_top_meta(val)
          if (is_ptr_or_agg_type(val)) {
            classify_ptr_val(val, vb)
            if (vb[1]) {
              printf "[FAIL] Law-6 IR violation (%s %s): returning .shared generic ptr: %s\n", tu, fn, trim(line) > "/dev/stderr"
              bad++
            }
          }
        } else if (body ~ /^[ \t]*store[ \t]+/) {
          st_body = body; sub(/^[ \t]*store[ \t]+(atomic[ \t]+)?(volatile[ \t]+)?/, "", st_body)
          np = split_top_commas(st_body, parts)
          if (np >= 2) {
            if (is_ptr_or_agg_type(parts[1])) {
              classify_ptr_val(parts[1], vb)
              if (vb[1]) {
                printf "[FAIL] Law-6 IR violation (%s %s): storing .shared generic ptr to memory: %s\n", tu, fn, trim(line) > "/dev/stderr"
                bad++
              }
            }
            check_mixed_ptr_operand(strip_atomic_tail(parts[2]), "store", line)
          }
        } else if (body ~ /^[ \t]*atomicrmw[ \t]+/) {
          if (extract_atomic_parts(body, 0, apv)) {
            check_mixed_ptr_operand(apv[1], "atomicrmw", line)
            if (is_ptr_or_agg_type(apv[2])) {
              classify_ptr_val(apv[2], vb)
              if (vb[1]) {
                printf "[FAIL] Law-6 IR violation (%s %s): atomicrmw storing .shared generic ptr: %s\n", tu, fn, trim(line) > "/dev/stderr"
                bad++
              }
            }
          }
        } else if (body ~ /^[ \t]*cmpxchg[ \t]+/) {
          if (extract_atomic_parts(body, 1, apv)) {
            check_mixed_ptr_operand(apv[1], "cmpxchg", line)
            if (is_ptr_or_agg_type(apv[2])) {
              classify_ptr_val(apv[2], vb)
              if (vb[1]) {
                printf "[FAIL] Law-6 IR violation (%s %s): cmpxchg storing .shared generic ptr: %s\n", tu, fn, trim(line) > "/dev/stderr"
                bad++
              }
            }
          }
        } else if (find_call_callee(line, ci)) {
          callee = ci[1]; astart = ci[2]
          if (length(callee) > 0 && astart > 0) {
            is_direct = (substr(callee, 1, 1) == "@") ? 1 : 0
            is_wl = (is_direct && callee ~ /^@(llvm\.|nvvm\.|memcpy$|memset$|memmove$|_Z(8atomicOr|9atomic(Add|Sub|CAS|Min|Max|And|Xor|Inc|Dec)|10atomicExch)|_ZN6nvcuda4wmma)/) ? 1 : 0
            narg = extract_call_args(line, astart, aarr)
            if (!is_wl) {
              for (ai = 1; ai <= narg; ++ai) {
                if (is_ptr_or_agg_type(aarr[ai])) {
                  classify_ptr_val(aarr[ai], vb)
                  if (vb[1]) {
                    printf "[FAIL] Law-6 IR violation (%s %s): non-inlined call %s passes .shared as generic ptr: %s\n", tu, fn, callee, trim(line) > "/dev/stderr"
                    bad++
                  }
                }
              }
            } else {
              if (callee ~ /^@llvm\.masked\.(load|expandload|gather)(\.|$)/) {
                pt_idx = (narg >= 3) ? narg : 0
                if (has_ssa && (lhs in may_smem) && (lhs in may_non_smem)) {
                  printf "[FAIL] Law-6 IR violation (%s %s): mixed .shared/non-.shared %s passthru: %s\n", tu, fn, callee, trim(line) > "/dev/stderr"
                  bad++
                } else if (!has_ssa && pt_idx > 0 && is_ptr_or_agg_type(aarr[pt_idx])) {
                  classify_ptr_val(aarr[pt_idx], vb)
                  if (vb[1]) {
                    printf "[FAIL] Law-6 IR violation (%s %s): mixed .shared/non-.shared %s passthru: %s\n", tu, fn, callee, trim(line) > "/dev/stderr"
                    bad++
                  }
                }
              }
              if (callee ~ /^@llvm\.vp\.(select|merge)(\.|$)/) {
                if (has_ssa && (lhs in may_smem) && (lhs in may_non_smem)) {
                  printf "[FAIL] Law-6 IR violation (%s %s): mixed .shared/non-.shared %s: %s\n", tu, fn, callee, trim(line) > "/dev/stderr"
                  bad++
                } else if (!has_ssa && narg >= 3 && is_ptr_or_agg_type(aarr[2]) && is_ptr_or_agg_type(aarr[3])) {
                  classify_ptr_val(aarr[2], b1)
                  classify_ptr_val(aarr[3], b2)
                  if ((b1[1] || b2[1]) && (b1[2] || b2[2])) {
                    printf "[FAIL] Law-6 IR violation (%s %s): mixed .shared/non-.shared %s: %s\n", tu, fn, callee, trim(line) > "/dev/stderr"
                    bad++
                  }
                }
              }
              if (callee ~ /^@llvm\.(masked\.(store|compressstore|scatter)|vp\.(store|scatter)|experimental\.vp\.strided\.store)(\.|$)/) {
                if (narg >= 1 && is_ptr_or_agg_type(aarr[1])) {
                  classify_ptr_val(aarr[1], vb)
                  if (vb[1]) {
                    printf "[FAIL] Law-6 IR violation (%s %s): %s storing .shared generic ptr: %s\n", tu, fn, callee, trim(line) > "/dev/stderr"
                    bad++
                  }
                }
              } else if (callee ~ /^@(llvm\.)?nvvm\.ptr\.gen\.to\.(global|local|constant|param)(\.|$)/) {
                if (narg >= 1 && is_ptr_or_agg_type(aarr[1])) {
                  classify_ptr_val(aarr[1], vb)
                  if (vb[1]) {
                    printf "[FAIL] Law-6 IR violation (%s %s): %s casting .shared generic ptr to non-shared addrspace: %s\n", tu, fn, callee, trim(line) > "/dev/stderr"
                    bad++
                  }
                }
              }
              if (callee != "@llvm.assume" && callee !~ /^@llvm\.dbg\./) {
                for (ai = 1; ai <= narg; ++ai) check_mixed_ptr_operand(aarr[ai], callee, line)
              }
            }
            if (length(ci[4]) > 0 && callee != "@llvm.assume") {
              nb = split_top_commas(ci[4], b_arr)
              for (bi = 1; bi <= nb; ++bi) {
                if (match(b_arr[bi], /^"[^"]*"[ \t]*\(/)) {
                  b_open = RSTART + RLENGTH - 1
                  nbg = extract_call_args(b_arr[bi], b_open + 1, b_args)
                  for (bg_i = 1; bg_i <= nbg; ++bg_i) {
                    if (is_ptr_or_agg_type(b_args[bg_i])) {
                      classify_ptr_val(b_args[bg_i], vb)
                      if (vb[1]) {
                        printf "[FAIL] Law-6 IR violation (%s %s): operand bundle passes .shared as generic ptr: %s\n", tu, fn, trim(line) > "/dev/stderr"
                        bad++
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    { raw_ln = strip_ir_comment($0) }
    !in_fn && raw_ln ~ /^%("[^"]*"|[A-Za-z0-9_.$-]+)[ \t]*=[ \t]*type[ \t]+/ {
      if (match(raw_ln, /^%("[^"]*"|[A-Za-z0-9_.$-]+)/)) {
        tname = substr(raw_ln, 1, RLENGTH)
        tbody = raw_ln
        sub(/^%("[^"]*"|[A-Za-z0-9_.$-]+)[ \t]*=[ \t]*type[ \t]+/, "", tbody)
        type_def[tname] = trim(tbody)
      }
      next
    }
    !in_fn && raw_ln ~ /^@/ {
      if (raw_ln ~ /^@llvm\.((compiler\.)?used|global\.annotations)[ \t]*=/ || raw_ln ~ /section[ \t]+"llvm\.metadata"/) next
      if (has_generic_smem_cast(raw_ln) || has_inline_smem_ptrtoint(raw_ln)) {
        printf "[FAIL] Law-6 IR violation (%s module): global initializer casts .shared to generic ptr/int: %s\n", tu, trim(raw_ln) > "/dev/stderr"
        bad++
      }
      next
    }
    raw_ln ~ /^define[ \t]+/ {
      in_fn = 1; ni = 0; fn_hdr = raw_ln; fn = ""
      next
    }
    in_fn && raw_ln ~ /^}/ {
      audit_func()
      in_fn = 0; ni = 0; fn_hdr = ""
      next
    }
    in_fn && length(trim(raw_ln)) > 0 { inst[++ni] = raw_ln }
    END { exit(bad == 0 ? 0 : 1) }
  '
}
if command -v nvcc >/dev/null 2>&1; then
  make -j4 c99
  make -j8 cuda
  if ! command -v clang++ >/dev/null 2>&1; then
    echo "[FAIL] clang++ is required for compiler-exact CUDA Law-6 LLVM IR verification even when nvcc is present!" >&2
    exit 1
  fi
fi
for gpu_arch in "${CUDA_ARCHS[@]}"; do
  for cu in "${CU_FILES[@]}"; do
    case "$cu" in
      src/core/*)                   cu_inc=( "${INC_CORE[@]}" -Isrc/core/cuda ) ;;
      src/codec/*|tools/codec/*)    cu_inc=( "${INC_CODEC[@]}" -Isrc/core/cuda ) ;;
      src/ai/titan/*|tools/titan/*) cu_inc=( "${INC_TITAN[@]}" -Isrc/core/cuda ) ;;
      src/ai/poc/*)                 cu_inc=( "${INC_POC[@]}" -Isrc/core/cuda ) ;;
      tools/poc/*)                  cu_inc=( "${INC_POC[@]}" -Itools/poc -Isrc/core/cuda ) ;;
      *)                            cu_inc=( "${INC_POC[@]}" -Iinclude/ai/titan -Isrc/core/cuda ) ;;
    esac
    # Device IR is 100% V1-invariant (Gate 3 forbids #if SCAR_ENABLE_V1 in .cu); verify Law-6 IR once per (arch, cu).
    verify_cuda_law6_ir "$cu" "$gpu_arch" "${cu_inc[@]}"
  done
  # Core CUDA header isolation guard (strictly INC_CORE) & B2B Titan CUDA header contract guard (device pass per arch)
  printf '#include <cuda_runtime.h>\n#include "scar_cuda_common.cuh"\n' | \
    clang++ -std=c++20 -x cuda --cuda-gpu-arch="${gpu_arch}" --cuda-device-only -nocudainc -nocudalib -D__CUDACC__ \
      -I"${CUDA_STUB}" "${INC_CORE[@]}" -Isrc/core/cuda -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only -
  printf '#include <cuda_runtime.h>\n#include "scar_model_layout.h"\nint _scar_b2b_probe(void){char b[64];return scar_cli_derive_best_sfield_path("a.sfield.scar",b,sizeof(b))+scar_cli_derive_best_uscar_path("a.uscar",b,sizeof(b))+scar_cli_should_update_best_cap(0.5f,0,1.0f)+(int)scar_cli_default_ckpt_every(100u)+(int)(scar_cli_warmup_cosine_lr_scale(1u,10u,2u,1,0.1f)>0.0f);}\n' | \
    clang++ -std=c++20 -x cuda --cuda-gpu-arch="${gpu_arch}" --cuda-device-only -nocudainc -nocudalib -D__CUDACC__ \
      -I"${CUDA_STUB}" "${INC_TITAN[@]}" -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only -
  echo "[OK] CUDA ${gpu_arch} device verified (${#CU_FILES[@]}/${#CU_FILES[@]} TUs Law-6 IR + core/Titan CUDA headers clean, 0 mixed .shared/non-.shared LLVM IR phi/select/calls)."
done
# Host-side CUDA pass is arch-independent (__CUDA_ARCH__ undefined); verify once per (cu, v1_flag) + once per header.
for cu in "${CU_FILES[@]}"; do
  local_v1_list=( 0 )
  case "$cu" in
    src/core/*)                   cu_inc=( "${INC_CORE[@]}" -Isrc/core/cuda ) ;;
    src/codec/*|tools/codec/*)    cu_inc=( "${INC_CODEC[@]}" -Isrc/core/cuda ) ;;
    src/ai/titan/*|tools/titan/*) cu_inc=( "${INC_TITAN[@]}" -Isrc/core/cuda ) ;;
    src/ai/poc/*)                 cu_inc=( "${INC_POC[@]}" -Isrc/core/cuda ); local_v1_list=( 0 1 ) ;;
    tools/poc/*)                  cu_inc=( "${INC_POC[@]}" -Itools/poc -Isrc/core/cuda ); local_v1_list=( 0 1 ) ;;
    *)                            cu_inc=( "${INC_POC[@]}" -Iinclude/ai/titan -Isrc/core/cuda ); local_v1_list=( 0 1 ) ;;
  esac
  for v1_flag in "${local_v1_list[@]}"; do
    clang++ -std=c++20 -x cuda --cuda-gpu-arch="${CUDA_ARCHS[1]}" --cuda-host-only -nocudainc -nocudalib -D__CUDACC__ -DSCAR_ENABLE_V1="${v1_flag}" \
      -I"${CUDA_STUB}" "${cu_inc[@]}" -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only "$cu"
  done
done
printf '#include <cuda_runtime.h>\n#include "scar_cuda_common.cuh"\n' | \
  clang++ -std=c++20 -x cuda --cuda-gpu-arch="${CUDA_ARCHS[1]}" --cuda-host-only -nocudainc -nocudalib -D__CUDACC__ \
    -I"${CUDA_STUB}" "${INC_CORE[@]}" -Isrc/core/cuda -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only -
printf '#include <cuda_runtime.h>\n#include "scar_model_layout.h"\nint _scar_b2b_probe(void){char b[64];return scar_cli_derive_best_sfield_path("a.sfield.scar",b,sizeof(b))+scar_cli_derive_best_uscar_path("a.uscar",b,sizeof(b))+scar_cli_should_update_best_cap(0.5f,0,1.0f)+(int)scar_cli_default_ckpt_every(100u)+(int)(scar_cli_warmup_cosine_lr_scale(1u,10u,2u,1,0.1f)>0.0f);}\n' | \
  clang++ -std=c++20 -x cuda --cuda-gpu-arch="${CUDA_ARCHS[1]}" --cuda-host-only -nocudainc -nocudalib -D__CUDACC__ \
    -I"${CUDA_STUB}" "${INC_TITAN[@]}" -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only -
echo "[OK] CUDA host passes verified (${#CU_FILES[@]}/${#CU_FILES[@]} TUs incl. PoC V1={0,1} + core/Titan CUDA headers)."
for v1_flag in 0 1; do
  clang -std=c11 -DSCAR_HAS_CUDA=1 -DSCAR_ENABLE_V1="${v1_flag}" "${INC_POC[@]}" -Itools/poc -Wall -Wextra -Wconversion -Wshadow -Werror -x c-header -fsyntax-only tools/poc/scar_qw4_tool_common.h
  clang++ -std=c++20 -DSCAR_HAS_CUDA=1 -DSCAR_ENABLE_V1="${v1_flag}" "${INC_POC[@]}" -Itools/poc -Wall -Wextra -Wconversion -Wshadow -Werror -x c++-header -fsyntax-only tools/poc/scar_qw4_tool_common.h
  for c_cuda_tu in tools/poc/scar_qw4_infer.c tools/poc/scar_qw4_agent_gates.c tools/poc/scar_qw4_serve.c tests/poc/test_qw4_cuda.c; do
    if [[ ! -f "$c_cuda_tu" || -L "$c_cuda_tu" ]]; then
      echo "[FAIL] Gate 2 missing required regular CUDA C11 TU: ${c_cuda_tu}!" >&2
      exit 1
    fi
    case "$c_cuda_tu" in
      tools/poc/*) c_cuda_inc=( "${INC_POC[@]}" -Itools/poc ) ;;
      tests/poc/*) c_cuda_inc=( "${INC_POC[@]}" -Itests/core -Itests/poc ) ;;
      *)           c_cuda_inc=( "${INC_POC[@]}" ) ;;
    esac
    clang -std=c11 -DSCAR_HAS_CUDA=1 -DSCAR_ENABLE_V1="${v1_flag}" "${c_cuda_inc[@]}" \
      -Wall -Wextra -Wno-unused-parameter -Werror -fsyntax-only "$c_cuda_tu"
  done
done

echo "=== [Gate 3/5] Static Sovereignty Audit (Zero-Autograd / Zero-Gaussian / Zero-Legacy) ==="
if grep -rnE '(\.backward\(|torch::|torch\.|autograd::|Python\.h|Py_Initialize|\bnumpy\b|curand_normal|normal_distribution|\brandn\s*\(|\berfc?[fl]?\s*\(|\bexp[fl]?\s*\(\s*-)' include/ src/ tools/ tests/; then
  echo "[FAIL] Forbidden autograd, Gaussian, or PyTorch/Python token detected in native/!" >&2
  exit 1
fi
if grep -rnE '(^\s*(typedef\s+)?struct\s+(Scar[A-Za-z0-9_]*Header[A-Za-z0-9_]*|UScarHeader[A-Za-z0-9_]*|ScarTensorDesc[A-Za-z0-9_]*|ScarBusArenaLayout)\b|\}\s*[A-Za-z0-9_]*(Header[A-Za-z0-9_]*|Hdr[A-Za-z0-9_]*|TensorDesc[A-Za-z0-9_]*|ArenaLayout[A-Za-z0-9_]*)\s*;|\b[A-Za-z0-9_]*(HeaderMirror|ArenaHeader2|(Local|Test)[A-Za-z0-9_]*Hdr)\b)' tests/; then
  echo "[FAIL] Duplicate container/arena mirror header struct detected in tests/ — use canonical headers from native/include/!" >&2
  exit 1
fi
if grep -rnE '(\bO_TRUNC\b|\b(fopen|freopen)\s*\([^,]+,\s*"([wa]|r[^"]*\+))' include/ src/ tools/; then
  echo "[FAIL] Non-atomic O_TRUNC or write-mode fopen()/freopen() detected in native/{include,src,tools}/ — use scar_write_buffer_atomic / scar_open_unique_tmp_fd!" >&2
  exit 1
fi
if [[ ! -f include/core/scar_math_2e_core.inc || -L include/core/scar_math_2e_core.inc || ! -r include/core/scar_math_2e_core.inc || ! -s include/core/scar_math_2e_core.inc ]]; then
  echo "[FAIL] Gate 3 core-layer purity violation: missing/symlinked/unreadable/empty include/core/scar_math_2e_core.inc!" >&2
  exit 1
fi
_g3_core_rc=0
grep -inE 'qw4|qwen' include/core/scar_math_2e_core.inc || _g3_core_rc=$?
if [[ "${_g3_core_rc}" -ne 1 ]]; then
  echo "[FAIL] Gate 3 core-layer purity violation: Qw4/Qwen identifier or grep error (rc=${_g3_core_rc}) in include/core/scar_math_2e_core.inc!" >&2
  exit 1
fi
# Wave 2C v1/v2/v3 boundary guards (strictly fail-closed on grep errors rc > 1):
#   (a) Never use #ifdef/#ifndef/defined(SCAR_ENABLE_V1) or `defined SCAR_ENABLE_V1` outside include/core/scar_math_2e_core.inc
#   (b) Never gate codec/, titan/, Metal/CUDA shaders, scar_qw4_metal_priv.h, scar_qw4_metal.mm, or scar_qw4_metal_lru_stub.mm with #if SCAR_ENABLE_V1
#   (c) Never reference V1 policy symbols inside include/codec/, src/codec/, include/ai/titan/, or src/ai/titan/
_g3_v1_raw=""
_g3_v1_rc=0
_g3_v1_raw="$(grep -rnE '(^[[:space:]]*#[[:space:]]*(ifdef|ifndef)[[:space:]]+SCAR_ENABLE_V1\b|\bdefined([[:space:]]*\([[:space:]]*SCAR_ENABLE_V1[[:space:]]*\)|[[:space:]]+SCAR_ENABLE_V1\b))' include/ src/ tools/ tests/)" || _g3_v1_rc=$?
if [[ "${_g3_v1_rc}" -gt 1 ]]; then
  echo "[FAIL] Gate 3 SCAR_ENABLE_V1 guard grep error (rc=${_g3_v1_rc})!" >&2
  exit 1
fi
_g3_v1_bad=""
if [[ -n "${_g3_v1_raw}" ]]; then
  _g3_v1_bad="$(printf '%s\n' "${_g3_v1_raw}" | grep -v '^include/core/scar_math_2e_core\.inc:')" || true
fi
if [[ -n "${_g3_v1_bad}" ]]; then
  echo "[FAIL] Gate 3 SCAR_ENABLE_V1 guard violation: use #if SCAR_ENABLE_V1 or scar_core_v1_enabled() (never #ifdef/#ifndef/defined outside scar_math_2e_core.inc):" >&2
  printf '%s\n' "${_g3_v1_bad}" >&2
  exit 1
fi
_g3_iso_targets=(
  include/codec src/codec include/ai/titan src/ai/titan
  src/ai/poc/metal/scar_qw4_metal_priv.h
  src/ai/poc/metal/scar_qw4_metal.mm
  src/ai/poc/metal/scar_qw4_metal_lru_stub.mm
  src/ai/poc/metal/scar_qw4_shaders.metal
  src/ai/poc/cuda/scar_qw4_cuda.cu
)
for _iso_p in "${_g3_iso_targets[@]}"; do
  if [[ ! -e "${_iso_p}" ]]; then
    echo "[FAIL] Gate 3 Wave 2C isolation target missing: ${_iso_p}!" >&2
    exit 1
  fi
done
_g3_v1_leak=""
_g3_v1_leak_rc=0
_g3_v1_leak="$(grep -rnE '^[[:space:]]*#[[:space:]]*(if|elif)\b.*\bSCAR_ENABLE_V1\b' "${_g3_iso_targets[@]}")" || _g3_v1_leak_rc=$?
if [[ "${_g3_v1_leak_rc}" -gt 1 || -n "${_g3_v1_leak}" ]]; then
  echo "[FAIL] Gate 3 Wave 2C isolation violation (rc=${_g3_v1_leak_rc}): #if SCAR_ENABLE_V1 forbidden in codec/, titan/, Metal/CUDA shaders, scar_qw4_metal{_priv.h,.mm,_lru_stub.mm}:" >&2
  printf '%s\n' "${_g3_v1_leak}" >&2
  exit 1
fi
_g3_ct_leak=""
_g3_ct_leak_rc=0
_g3_ct_leak="$(grep -rnE '\b(SCAR_ENABLE_V1|scar_core_v1_enabled|scar_runtime_v1_enabled|scar_core_qw4_codec_enabled)\b' include/codec src/codec include/ai/titan src/ai/titan)" || _g3_ct_leak_rc=$?
if [[ "${_g3_ct_leak_rc}" -gt 1 || -n "${_g3_ct_leak}" ]]; then
  echo "[FAIL] Gate 3 Wave 2C domain violation (rc=${_g3_ct_leak_rc}): V1 policy symbol leaked into codec/ or titan/:" >&2
  printf '%s\n' "${_g3_ct_leak}" >&2
  exit 1
fi
CUDA_LAW6_FILES=( (include|src|tools|tests)/**/*.(cu|cuh)(ND.) )
if [[ "${#CUDA_LAW6_FILES[@]}" -lt 3 ]]; then
  echo "[FAIL] Law-6 check expected >= 3 CUDA source files (found ${#CUDA_LAW6_FILES[@]})!" >&2
  exit 1
fi
if ! awk '
  function is_ident_char(ch) { return (ch ~ /[A-Za-z0-9_]/) }
  function strip_cu(line, dry_run,    n, i, c, c2, out, in_str, in_chr, in_num, prev_c, nxt_c, p, delim, loc_blk, loc_raw, loc_end) {
    loc_blk = in_blk; loc_raw = in_raw; loc_end = raw_end
    n = length(line)
    if (!loc_blk && !loc_raw && line !~ /[\/"'\'']/) {
      out = line
    } else {
      out = ""; i = 1; in_str = 0; in_chr = 0; in_num = 0; prev_c = ""
      while (i <= n) {
        c = substr(line, i, 1)
        c2 = (i < n) ? substr(line, i, 2) : ""
        if (loc_raw) {
          if (substr(line, i, length(loc_end)) == loc_end) { loc_raw = 0; i += length(loc_end); out = out " "; prev_c = " " }
          else { i++ }
        } else if (loc_blk) {
          if (c2 == "*/") { loc_blk = 0; i += 2; out = out " "; prev_c = " " }
          else { i++ }
        } else if (in_str) {
          if (c == "\\") { i += 2 }
          else if (c == "\"") { in_str = 0; i++; out = out " "; prev_c = " " }
          else { i++ }
        } else if (in_chr) {
          if (c == "\\") { i += 2 }
          else if (c == "'\''") { in_chr = 0; i++; out = out " "; prev_c = " " }
          else { i++ }
        } else {
          if (c2 == "//") { break }
          else if (c2 == "/*") { loc_blk = 1; in_num = 0; i += 2; out = out " "; prev_c = " " }
          else if (c2 == "R\"" && (!is_ident_char(prev_c) ||
                   (prev_c ~ /[uUL]/ && (i <= 2 || !is_ident_char(substr(line, i - 2, 1)))) ||
                   (i >= 3 && substr(line, i - 2, 2) == "u8" && (i <= 3 || !is_ident_char(substr(line, i - 3, 1)))))) {
            p = index(substr(line, i + 2), "(")
            if (p > 0 && p <= 17) {
              delim = substr(line, i + 2, p - 1)
              if (delim !~ /[ \t\r\n\v\f()\\]/) {
                loc_raw = 1; in_num = 0; loc_end = ")" delim "\""; i += 2 + p; out = out " "; prev_c = " "; continue
              }
            }
            out = out c; prev_c = c; i++
          } else if (c == "\"") { in_str = 1; in_num = 0; i++; out = out " "; prev_c = " " }
          else if (c == "'\''") {
            nxt_c = (i < n) ? substr(line, i + 1, 1) : ""
            if (in_num && nxt_c ~ /[0-9A-Fa-f]/) { out = out c; prev_c = c; i++ }
            else { in_chr = 1; in_num = 0; i++; out = out " "; prev_c = " " }
          } else {
            if (!in_num) { if (c ~ /[0-9]/ && !is_ident_char(prev_c)) in_num = 1 }
            else { if (c ~ /[0-9A-Za-z_.]/) {} else if ((c == "+" || c == "-") && prev_c ~ /[eEpP]/) {} else in_num = 0 }
            out = out c; prev_c = c; i++
          }
        }
      }
    }
    if (dry_run) return loc_raw
    in_blk = loc_blk; in_raw = loc_raw; raw_end = loc_end
    return out
  }
  function check_sdred(clean, fname, ln) {
    if (clean ~ /(^|[^A-Za-z0-9_])sd_red[0-9A-Za-z_]*([^A-Za-z0-9_]|$)/) {
      printf "[FAIL] Law-6 violation (%s:%d): generic SMEM reduction pointer sd_red* detected!\n", fname, ln > "/dev/stderr"
      bad++
    }
  }
  FNR == 1 {
    if (length(logical) > 0) { check_sdred(strip_cu(logical, 0), prev_file, prev_ln); logical = "" }
    in_blk = 0; in_raw = 0; raw_end = ""; logical = ""
  }
  {
    prev_file = FILENAME; prev_ln = FNR
    phys = $0
    sub(/\r$/, "", phys)
    if (in_raw) {
      rpos = index(phys, raw_end)
      if (rpos == 0) next
      in_raw = 0
      phys = " " substr(phys, rpos + length(raw_end))
    }
    plen = length(phys)
    if (plen > 0 && substr(phys, plen, 1) == "\\") {
      cand = logical phys
      if (index(cand, "R\"") > 0 && strip_cu(cand, 1)) {
        logical = ""
        check_sdred(strip_cu(cand, 0), FILENAME, FNR)
        next
      }
      logical = logical substr(phys, 1, plen - 1)
      next
    }
    full = logical phys
    logical = ""
    check_sdred(strip_cu(full, 0), FILENAME, FNR)
  }
  END {
    if (length(logical) > 0) check_sdred(strip_cu(logical, 0), prev_file, prev_ln)
    exit(bad == 0 ? 0 : 1)
  }
' "${CUDA_LAW6_FILES[@]}"; then
  exit 1
fi
DRY_CATALOG="${SCRIPT_DIR:h}/references/dry_symbol_catalog.md"
DRY_CATALOG_DIR="${SCRIPT_DIR:h}/references/dry_catalog"
if [[ ! -f "${DRY_CATALOG}" || -L "${DRY_CATALOG}" || ! -s "${DRY_CATALOG}" || ! -r "${DRY_CATALOG}" ]]; then
  echo "[FAIL] Missing, empty, unreadable, or symlink DRY symbol catalog index: ${DRY_CATALOG}" >&2
  exit 1
fi
if [[ ! -d "${DRY_CATALOG_DIR}" || -L "${DRY_CATALOG_DIR}" ]]; then
  echo "[FAIL] Missing or symlink DRY catalog shard directory: ${DRY_CATALOG_DIR}" >&2
  exit 1
fi
# Reject symlinks, hidden/empty/unreadable/misnamed files inside dry_catalog/ upfront (closes 0-symbol rogue shard bypass).
for shard_any in "${DRY_CATALOG_DIR}"/*(ND); do
  if [[ -L "${shard_any}" || ! -f "${shard_any}" || ! -s "${shard_any}" || ! -r "${shard_any}" || ! "${shard_any:t}" =~ '^(core|codec|titan|poc)_[A-Za-z0-9_]+\.md$' ]]; then
    echo "[FAIL] Invalid, empty, unreadable, hidden, misnamed, or symlink entry in DRY catalog directory: ${shard_any}" >&2
    exit 1
  fi
done
DRY_CATALOG_SHARDS=( "${DRY_CATALOG_DIR}"/*.md(N.) )
if [[ "${#DRY_CATALOG_SHARDS[@]}" -eq 0 ]]; then
  echo "[FAIL] No DRY catalog shards found in ${DRY_CATALOG_DIR}" >&2
  exit 1
fi
if grep -Eq '^### Estado [123]' "${DRY_CATALOG}"; then
  echo "[FAIL] Master DRY index ${DRY_CATALOG} must not contain inline symbol tables (use dry_catalog/*.md shards)" >&2
  exit 1
fi
DRY_CHECKED=0
DRY_S1_CHECKED=0
DRY_S2_CHECKED=0
DRY_S3_FOUND=0
DRY_MISSING=0
typeset -A DRY_SEEN
typeset -A DRY_SEEN_SHARD
typeset -A DRY_SHARD_S1
typeset -A DRY_SHARD_S2
typeset -A DRY_FILE_SHARD_S1
typeset -A DRY_FILE_SHARD_S2
typeset -A DRY_FILE_SEEN
typeset -A DRY_FILE_VALIDATED
REAL_NATIVE_DIR="$(cd -P "${REPO_ROOT}/native" && pwd -P)"
DRY_ROWS="$(awk '
  FNR == 1 {
    if (NR > 1 && !seen_e3) print "MISSING_E3|" shard "|missing ### Estado 3 section"
    state = 0; seen_e3 = 0; shard = FILENAME; sub(/^.*\//, "", shard)
  }
  /^### Estado 1/ { state=1; next }
  /^### Estado 2/ { state=2; next }
  /^### Estado 3/ { state=3; seen_e3=1; next }
  /^## / { if (state != 3) state=0; next }
  (state == 1 || state == 2) && /^[ \t]*\|/ {
    if ($0 == "| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |" ||
        $0 == "| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |" ||
        $0 == "| :--- | :--- | :--- | :--- |" ||
        $0 == "| :--- | :--- | :--- |") next
    if ($0 ~ /^\| `[A-Za-z_][A-Za-z0-9_]*` \| `native\/[^`| \t]+` \|/ &&
        $0 !~ /`native\/(\/|[^`]*(\.\.|\/\/))/) {
      print state "|" shard "|" $0
    } else {
      raw = $0
      sub(/^[ \t]*\|/, "", raw)
      print "BADROW|" shard ":" FNR "|" raw
    }
    next
  }
  state == 3 {
    line = $0
    gsub(/^[ \t]+|[ \t]+$/, "", line)
    if (line == "" || line == "- **0 itens.**") next
    print "E3DEBT|" shard ":" FNR "|" line
  }
  END {
    if (NR > 0 && !seen_e3) print "MISSING_E3|" shard "|missing ### Estado 3 section"
  }
' "${DRY_CATALOG_SHARDS[@]}")"
while IFS='|' read -r tag shard_name col1 rest; do
  [[ -n "${tag}" ]] || continue
  if [[ "${tag}" == "MISSING_E3" ]]; then
    echo "[FAIL] DRY catalog shard missing required '### Estado 3' section: ${shard_name}" >&2
    DRY_MISSING=$((DRY_MISSING + 1))
    continue
  fi
  if [[ "${tag}" == "BADROW" ]]; then
    echo "[FAIL] DRY catalog malformed row at ${shard_name}: |${col1}|${rest}" >&2
    DRY_MISSING=$((DRY_MISSING + 1))
    continue
  fi
  if [[ "${tag}" == "E3DEBT" ]]; then
    echo "[FAIL] DRY catalog open Estado 3 debt at ${shard_name}: ${col1}${rest}" >&2
    DRY_S3_FOUND=$((DRY_S3_FOUND + 1))
    continue
  fi
  IFS='|' read -r sym_col file_col _ <<< "${rest}"
  sym="${sym_col//[\` ]/}"
  rel="${file_col//[\` ]/}"
  if [[ ! "${sym}" =~ '^[A-Za-z_][A-Za-z0-9_]*$' || "${rel}" != native/* || "${rel}" == *".."* || "${rel}" == *"//"* ]]; then
    echo "[FAIL] DRY catalog invalid entry in ${shard_name}: sym='${sym}' rel='${rel}'" >&2
    DRY_MISSING=$((DRY_MISSING + 1))
    continue
  fi
  if [[ "${rel}" != *.h && "${rel}" != *.hpp && "${rel}" != *.inc && "${rel}" != *.cuh &&
        "${rel}" != "native/src/codec/metal/scar_codec_shaders.metal" &&
        "${rel}" != "native/src/ai/titan/metal/scar_titan_shaders.metal" &&
        "${rel}" != "native/src/ai/poc/metal/scar_qw4_shaders.metal" ]]; then
    echo "[FAIL] DRY catalog anti-bloat violation in ${shard_name}: non-shared file '${rel}' ('${sym}') must not be cataloged (shared headers .h/.hpp/.inc/.cuh & scar_*_shaders.metal helpers only)!" >&2
    DRY_MISSING=$((DRY_MISSING + 1))
    continue
  fi
  # Layer-affinity enforcement: every shard prefix (core_|codec_|titan_|poc_) MUST strictly match its physical layer!
  case "${shard_name}" in
    core_*.md)
      if [[ "${rel}" != native/include/core/* && "${rel}" != native/src/core/* && "${rel}" != native/tests/core/* ]]; then
        echo "[FAIL] DRY catalog layer-affinity violation in ${shard_name}: '${rel}' ('${sym}') is not in core/!" >&2
        DRY_MISSING=$((DRY_MISSING + 1)); continue
      fi ;;
    codec_*.md)
      if [[ "${rel}" != native/include/codec/* && "${rel}" != native/src/codec/* && "${rel}" != native/tools/codec/* && "${rel}" != native/tests/codec/* ]]; then
        echo "[FAIL] DRY catalog layer-affinity violation in ${shard_name}: '${rel}' ('${sym}') is not in codec/!" >&2
        DRY_MISSING=$((DRY_MISSING + 1)); continue
      fi ;;
    titan_*.md)
      if [[ "${rel}" != native/include/ai/titan/* && "${rel}" != native/src/ai/titan/* && "${rel}" != native/tools/titan/* && "${rel}" != native/tests/titan/* ]]; then
        echo "[FAIL] DRY catalog layer-affinity violation in ${shard_name}: '${rel}' ('${sym}') is not in ai/titan/!" >&2
        DRY_MISSING=$((DRY_MISSING + 1)); continue
      fi ;;
    poc_*.md)
      if [[ "${rel}" != native/include/ai/poc/* && "${rel}" != native/src/ai/poc/* && "${rel}" != native/tools/poc/* && "${rel}" != native/tests/poc/* ]]; then
        echo "[FAIL] DRY catalog layer-affinity violation in ${shard_name}: '${rel}' ('${sym}') is not in ai/poc/!" >&2
        DRY_MISSING=$((DRY_MISSING + 1)); continue
      fi ;;
    *)
      echo "[FAIL] DRY catalog shard '${shard_name}' missing mandatory layer prefix (core_|codec_|titan_|poc_)!" >&2
      DRY_MISSING=$((DRY_MISSING + 1)); continue ;;
  esac
  if [[ "${sym}" == k_* || "${sym}" == *_kernel ]]; then
    echo "[FAIL] DRY catalog anti-bloat violation in ${shard_name}: GPU kernel entrypoint '${sym}' ('${rel}') must not be cataloged!" >&2
    DRY_MISSING=$((DRY_MISSING + 1))
    continue
  fi
  if [[ -n "${DRY_SEEN[$sym]:-}" ]]; then
    echo "[FAIL] DRY catalog duplicate symbol: '${sym}' (first seen in ${DRY_SEEN_SHARD[$sym]} Estado ${DRY_SEEN[$sym]}, duplicated in ${shard_name} Estado ${tag})!" >&2
    DRY_MISSING=$((DRY_MISSING + 1))
    continue
  fi
  DRY_SEEN[$sym]="${tag}"
  DRY_SEEN_SHARD[$sym]="${shard_name}"
  if [[ -z "${DRY_FILE_VALIDATED[$rel]:-}" ]]; then
    target="${REPO_ROOT}/${rel}"
    if [[ ! -f "${target}" || -L "${target}" ]]; then
      echo "[FAIL] DRY catalog target file missing or symlink: ${rel} (for ${sym} in ${shard_name})" >&2
      DRY_MISSING=$((DRY_MISSING + 1))
      continue
    fi
    real_dir="$(cd -P "${target:h}" 2>/dev/null && pwd -P)" || real_dir=""
    real_target="${real_dir}/${target:t}"
    if [[ -z "${real_dir}" || "${real_target}" != "${REAL_NATIVE_DIR}/"* ]]; then
      echo "[FAIL] DRY catalog target escapes native/: ${rel} -> ${real_target} (for ${sym} in ${shard_name})" >&2
      DRY_MISSING=$((DRY_MISSING + 1))
      continue
    fi
    DRY_FILE_VALIDATED[$rel]=1
  fi
  DRY_CHECKED=$((DRY_CHECKED + 1))
  DRY_FILE_SEEN[$rel]=1
  if [[ "${tag}" == "1" ]]; then
    DRY_S1_CHECKED=$((DRY_S1_CHECKED + 1))
    DRY_SHARD_S1[$shard_name]=$(( ${DRY_SHARD_S1[$shard_name]:-0} + 1 ))
    DRY_FILE_SHARD_S1["${rel}|${shard_name}"]=$(( ${DRY_FILE_SHARD_S1["${rel}|${shard_name}"]:-0} + 1 ))
  else
    DRY_S2_CHECKED=$((DRY_S2_CHECKED + 1))
    DRY_SHARD_S2[$shard_name]=$(( ${DRY_SHARD_S2[$shard_name]:-0} + 1 ))
    DRY_FILE_SHARD_S2["${rel}|${shard_name}"]=$(( ${DRY_FILE_SHARD_S2["${rel}|${shard_name}"]:-0} + 1 ))
  fi
done <<< "${DRY_ROWS}"
if [[ "${DRY_S1_CHECKED}" -lt 700 || "${DRY_S2_CHECKED}" -lt 150 || "${DRY_S3_FOUND}" -ne 0 || "${DRY_MISSING}" -ne 0 ]]; then
  echo "[FAIL] DRY catalog structure check failed (S1=${DRY_S1_CHECKED}, S2=${DRY_S2_CHECKED}, E3_debt=${DRY_S3_FOUND}, errors=${DRY_MISSING})!" >&2
  exit 1
fi
# Verify master index tables (Table 1: category shards + counts; Table 2: reverse file index + counts) and shard banners/size budget match shards 1:1.
typeset -A DRY_IDX_SHARDS
typeset -A DRY_IDX_FILES
typeset -A DRY_VALID_SHARDS
for sp in "${DRY_CATALOG_SHARDS[@]}"; do
  DRY_VALID_SHARDS[${sp:t}]=1
done
DRY_IDX_ERR=0
DRY_IDX_HAS_TOT=0
if ! grep -Fq "## 1. Índice Rápido por Categoria (\`${#DRY_CATALOG_SHARDS[@]}\` Shards · \`${DRY_S1_CHECKED}\` E1 + \`${DRY_S2_CHECKED}\` E2 = \`${DRY_CHECKED}\` Símbolos · \`0\` E3)" "${DRY_CATALOG}"; then
  echo "[FAIL] DRY master index Section 1 heading count mismatch (expected ${#DRY_CATALOG_SHARDS[@]} Shards · ${DRY_S1_CHECKED} E1 + ${DRY_S2_CHECKED} E2 = ${DRY_CHECKED} Símbolos · 0 E3)" >&2
  DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
fi
DRY_IDX_ROWS="$(awk '
  /^## 1\./ { sec = 1; next }
  /^## 2\./ { sec = 2; next }
  /^## / { sec = 0; next }
  sec == 1 && /^[ \t]*\|/ {
    if ($0 ~ /^\| Cat \|/ || $0 ~ /^\| :---/) next
    if ($0 ~ /^\| `[A-Za-z0-9]+` \| \[`dry_catalog\//) { print "T1|" $0; next }
    if ($0 ~ /^\| \*\*Total\*\* \|/) { print "T1TOT|" $0; next }
    print "BADIDX|sec1:" FNR "|" $0
    next
  }
  sec == 2 && /^[ \t]*\|/ {
    if ($0 ~ /^\| Arquivo-Fonte/ || $0 ~ /^\| :---/) next
    if ($0 ~ /^\| `native\//) { print "T2|" $0; next }
    print "BADIDX|sec2:" FNR "|" $0
    next
  }
' "${DRY_CATALOG}")"
while IFS='|' read -r kind _ c1 c2 c3 c4 c5 c6 _; do
  [[ -n "${kind}" ]] || continue
  if [[ "${kind}" == "BADIDX" ]]; then
    echo "[FAIL] DRY master index malformed table row: ${c1} ${c2}" >&2
    DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
    continue
  elif [[ "${kind}" == "T1" ]]; then
    sname="${c2}"
    sname="${sname#*dry_catalog/}"
    sname="${sname%%\`*}"
    if [[ -z "${sname}" || "${sname}" == *"/"* || "${sname}" != *.md || -z "${DRY_VALID_SHARDS[$sname]:-}" ]]; then
      echo "[FAIL] DRY index invalid or unknown shard reference in Table 1: '${sname}'" >&2
      DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
      continue
    fi
    idx_e1="${c3//[\` ]/}"
    idx_e2="${c4//[\` ]/}"
    idx_e3="${c5//[\` ]/}"
    idx_tot="${c6//[\` ]/}"
    if [[ -n "${DRY_IDX_SHARDS[$sname]:-}" ]]; then
      echo "[FAIL] DRY index duplicate shard row: ${sname}" >&2
      DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
      continue
    fi
    DRY_IDX_SHARDS[$sname]=1
    act_e1="${DRY_SHARD_S1[$sname]:-0}"
    act_e2="${DRY_SHARD_S2[$sname]:-0}"
    act_tot=$((act_e1 + act_e2))
    if [[ "${idx_e1}" != "${act_e1}" || "${idx_e2}" != "${act_e2}" || "${idx_e3}" != "0" || "${idx_tot}" != "${act_tot}" ]]; then
      echo "[FAIL] DRY index count mismatch for ${sname}: index=(${idx_e1}/${idx_e2}/${idx_e3}/${idx_tot}) vs actual=(${act_e1}/${act_e2}/0/${act_tot})" >&2
      DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
    fi
  elif [[ "${kind}" == "T1TOT" ]]; then
    DRY_IDX_HAS_TOT=$((DRY_IDX_HAS_TOT + 1))
    tot_e1="${c3//[\`\* ]/}"
    tot_e2="${c4//[\`\* ]/}"
    tot_e3="${c5//[\`\* ]/}"
    tot_all="${c6//[\`\* ]/}"
    if [[ "${c2}" != *"\`${#DRY_CATALOG_SHARDS[@]}\` shards"* || "${tot_e1}" != "${DRY_S1_CHECKED}" || "${tot_e2}" != "${DRY_S2_CHECKED}" || "${tot_e3}" != "0" || "${tot_all}" != "${DRY_CHECKED}" ]]; then
      echo "[FAIL] DRY index Total row mismatch: shards='${c2}' index=(${tot_e1}/${tot_e2}/${tot_e3}/${tot_all}) vs actual=(${#DRY_CATALOG_SHARDS[@]} shards, ${DRY_S1_CHECKED}/${DRY_S2_CHECKED}/0/${DRY_CHECKED})" >&2
      DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
    fi
  elif [[ "${kind}" == "T2" ]]; then
    fpath="${c1//[\` ]/}"
    ftot_idx="${c3//[\` ]/}"
    if [[ -n "${DRY_IDX_FILES[$fpath]:-}" ]]; then
      echo "[FAIL] DRY reverse index duplicate file row: ${fpath}" >&2
      DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
      continue
    fi
    DRY_IDX_FILES[$fpath]=1
    if [[ -z "${DRY_FILE_SEEN[$fpath]:-}" ]]; then
      echo "[FAIL] DRY reverse index stale file not present in any shard: ${fpath}" >&2
      DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
      continue
    fi
    # Reject any bogus ./dry_catalog/<link>) reference inside c2 that is not an authorized shard
    c2_rest="${c2}"
    while [[ "${c2_rest}" == *"./dry_catalog/"* ]]; do
      c2_rest="${c2_rest#*./dry_catalog/}"
      lsn="${c2_rest%%\)*}"
      if [[ -z "${lsn}" || "${lsn}" == *"/"* || -z "${DRY_VALID_SHARDS[$lsn]:-}" ]]; then
        echo "[FAIL] DRY reverse index references invalid/unknown shard '${lsn}' for ${fpath}" >&2
        DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
      fi
    done
    act_ftot=0
    for sp in "${DRY_CATALOG_SHARDS[@]}"; do
      sn="${sp:t}"
      fe1="${DRY_FILE_SHARD_S1["${fpath}|${sn}"]:-0}"
      fe2="${DRY_FILE_SHARD_S2["${fpath}|${sn}"]:-0}"
      act_ftot=$((act_ftot + fe1 + fe2))
      if (( fe1 + fe2 > 0 )); then
        if [[ "${c2}" != *"./dry_catalog/${sn}) (\`${fe1}/${fe2}\`)"* ]]; then
          echo "[FAIL] DRY reverse index shard entry mismatch for ${fpath} -> ${sn} (expected ${fe1}/${fe2})" >&2
          DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
        fi
      else
        if [[ "${c2}" == *"./dry_catalog/${sn})"* ]]; then
          echo "[FAIL] DRY reverse index stale shard reference for ${fpath} -> ${sn} (0 symbols)" >&2
          DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
        fi
      fi
    done
    if [[ "${ftot_idx}" != "${act_ftot}" ]]; then
      echo "[FAIL] DRY reverse index count mismatch for ${fpath}: index=${ftot_idx} vs actual=${act_ftot}" >&2
      DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
    fi
  fi
done <<< "${DRY_IDX_ROWS}"
if [[ "${DRY_IDX_HAS_TOT}" -ne 1 ]]; then
  echo "[FAIL] DRY index missing or duplicate Total row (count=${DRY_IDX_HAS_TOT})" >&2
  DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
fi
if [[ "${#DRY_IDX_SHARDS[@]}" -ne "${#DRY_CATALOG_SHARDS[@]}" ]]; then
  echo "[FAIL] DRY index Table 1 shard count mismatch (index=${#DRY_IDX_SHARDS[@]} vs actual=${#DRY_CATALOG_SHARDS[@]})" >&2
  DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
fi
for sp in "${DRY_CATALOG_SHARDS[@]}"; do
  sn="${sp:t}"
  if [[ -z "${DRY_IDX_SHARDS[$sn]:-}" ]]; then
    echo "[FAIL] Orphan DRY catalog shard not listed in ${DRY_CATALOG}: ${sn}" >&2
    DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
  fi
  sbytes="$(wc -c < "${sp}")"
  if (( sbytes > 45056 )); then
    echo "[FAIL] DRY catalog shard ${sn} exceeds 44 KiB single-read cap (${sbytes} B > 45056 B) — split shard!" >&2
    DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
  fi
  act_e1="${DRY_SHARD_S1[$sn]:-0}"
  act_e2="${DRY_SHARD_S2[$sn]:-0}"
  act_tot=$((act_e1 + act_e2))
  if ! grep -Fq "**\`${act_e1}\` Estado 1 + \`${act_e2}\` Estado 2 = \`${act_tot}\` símbolos (\`0\` Estado 3)**" "${sp}"; then
    echo "[FAIL] DRY shard banner count mismatch in ${sn} (expected ${act_e1}/${act_e2}/${act_tot}/0; run sync_dry_catalog_index.sh)" >&2
    DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
  fi
done
for sn in "${(@k)DRY_IDX_SHARDS}"; do
  if [[ ! -f "${DRY_CATALOG_DIR}/${sn}" || -L "${DRY_CATALOG_DIR}/${sn}" ]]; then
    echo "[FAIL] DRY index references missing or symlink shard: ${sn}" >&2
    DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
  fi
done
for fpath in "${(@k)DRY_FILE_SEEN}"; do
  if [[ -z "${DRY_IDX_FILES[$fpath]:-}" ]]; then
    echo "[FAIL] DRY reverse index missing source file: ${fpath}" >&2
    DRY_IDX_ERR=$((DRY_IDX_ERR + 1))
  fi
done
if [[ "${DRY_IDX_ERR}" -ne 0 ]]; then
  echo "[FAIL] DRY master index verification failed (${DRY_IDX_ERR} errors)!" >&2
  exit 1
fi
DRY_SRC_FILES=( (include|src|tools|tests)/**/*.(c|h|inc|cu|cuh|mm|metal|cpp|hpp)(ND.) )
if [[ "${#DRY_SRC_FILES[@]}" -eq 0 ]]; then
  echo "[FAIL] DRY catalog usage check found 0 native source files!" >&2
  exit 1
fi
# Single-pass AWK verifier: checks per-file active-code existence (Estado 1+2 drift),
# global >= 3 active non-comment occurrences (Estado 1 under-use), Estado 2 under-promotion,
# and sovereign exact-identifier bans (zero Softmax/LayerNorm/RMSNorm/ReLU/GeLU/SiLU/RoPE/argmax/sync CUDA).
if ! LC_ALL=C awk -v n_cat="${#DRY_CATALOG_SHARDS[@]}" '
  function is_ident_char(ch) { return (ch ~ /[A-Za-z0-9_]/) }
  function scan_clean(line, dry_run,    n, i, c, c2, out, in_str, in_chr, in_num, prev_c, nxt_c, p, delim, loc_blk, loc_raw, loc_end, nt, toks, k, t, tl, is_pp_guard) {
    loc_blk = in_blk; loc_raw = in_raw; loc_end = raw_end
    n = length(line)
    if (!loc_blk && !loc_raw && line !~ /[\/"'\'']/) {
      out = line
    } else {
      out = ""; i = 1; in_str = 0; in_chr = 0; in_num = 0; prev_c = ""
      while (i <= n) {
        c = substr(line, i, 1)
        c2 = (i < n) ? substr(line, i, 2) : ""
        if (loc_raw) {
          if (substr(line, i, length(loc_end)) == loc_end) { loc_raw = 0; i += length(loc_end); out = out " "; prev_c = " " }
          else { i++ }
        } else if (loc_blk) {
          if (c2 == "*/") { loc_blk = 0; i += 2; out = out " "; prev_c = " " }
          else { i++ }
        } else if (in_str) {
          if (c == "\\") { i += 2 }
          else if (c == "\"") { in_str = 0; i++; out = out " "; prev_c = " " }
          else { i++ }
        } else if (in_chr) {
          if (c == "\\") { i += 2 }
          else if (c == "'\''") { in_chr = 0; i++; out = out " "; prev_c = " " }
          else { i++ }
        } else {
          if (c2 == "//") { break }
          else if (c2 == "/*") { loc_blk = 1; in_num = 0; i += 2; out = out " "; prev_c = " " }
          else if (allow_raw && c2 == "R\"" && (!is_ident_char(prev_c) ||
                   (prev_c ~ /[uUL]/ && (i <= 2 || !is_ident_char(substr(line, i - 2, 1)))) ||
                   (i >= 3 && substr(line, i - 2, 2) == "u8" && (i <= 3 || !is_ident_char(substr(line, i - 3, 1)))))) {
            p = index(substr(line, i + 2), "(")
            if (p > 0 && p <= 17) {
              delim = substr(line, i + 2, p - 1)
              if (delim !~ /[ \t\r\n\v\f()\\]/) {
                loc_raw = 1; in_num = 0; loc_end = ")" delim "\""; i += 2 + p; out = out " "; prev_c = " "; continue
              }
            }
            out = out c; prev_c = c; i++
          } else if (c == "\"") { in_str = 1; in_num = 0; i++; out = out " "; prev_c = " " }
          else if (c == "'\''") {
            nxt_c = (i < n) ? substr(line, i + 1, 1) : ""
            if (in_num && nxt_c ~ /[0-9A-Fa-f]/) { out = out c; prev_c = c; i++ }
            else { in_chr = 1; in_num = 0; i++; out = out " "; prev_c = " " }
          } else {
            if (!in_num) { if (c ~ /[0-9]/ && !is_ident_char(prev_c)) in_num = 1 }
            else { if (c ~ /[0-9A-Za-z_.]/) {} else if ((c == "+" || c == "-") && prev_c ~ /[eEpP]/) {} else in_num = 0 }
            out = out c; prev_c = c; i++
          }
        }
      }
    }
    if (dry_run) return loc_raw
    in_blk = loc_blk; in_raw = loc_raw; raw_end = loc_end
    is_pp_guard = (out ~ /^[ \t]*#[ \t]*(ifndef|ifdef|undef)[ \t]+/) ? 1 : 0
    nt = split(out, toks, /[^A-Za-z0-9_]+/)
    for (k = 1; k <= nt; ++k) {
      t = toks[k]
      if (t == "") continue
      if (is_prod) {
        tl = tolower(t)
        if (t == "cudaDeviceSynchronize" || tl == "softmax" || tl == "log_softmax" ||
            tl == "cross_entropy" || tl == "layernorm" || tl == "rmsnorm" ||
            tl == "relu" || tl == "gelu" || tl == "silu" || tl == "rope" || tl == "argmax") {
          printf "[FAIL] Sovereign Gate 3 ban (%s:%d): forbidden identifier '\''%s'\'' in active production code!\n", cur_fn, cur_ln, t > "/dev/stderr"
          sov_bad++
        }
        if (is_cuda_src && (t == "cudaMemcpy" || t == "cudaMemset")) {
          printf "[FAIL] Sovereign Gate 3 Zero-Sync CUDA (%s:%d): blocking '\''%s'\'' forbidden in src/**/cuda/*.{cu,cuh} (use *Async)!\n", cur_fn, cur_ln, t > "/dev/stderr"
          sov_bad++
        }
      }
      if (t in sym_rel && sym_rel[t] == cur_rel) found_in_rel[t] = 1
      if (!is_pp_guard && (t in s1)) cnt[t]++
      if (!is_pp_guard && (t in s2)) {
        s2_cnt[t]++
        if (!((t SUBSEP cur_rel) in s2_fseen)) {
          s2_fseen[t, cur_rel] = 1
          s2_nf[t]++
        }
      }
    }
    return 0
  }
  FNR == 1 {
    file_idx++
    if (file_idx <= n_cat) {
      st = 0
      cur_shard = FILENAME
      sub(/^.*\//, "", cur_shard)
    } else {
      if (length(logical) > 0) { scan_clean(logical, 0); logical = "" }
      in_blk = 0; in_raw = 0; raw_end = ""; logical = ""
      cur_fn = FILENAME
      cur_ln = 0
      cur_rel = "native/" FILENAME
      allow_raw = (FILENAME ~ /\.c$/) ? 0 : 1
      is_prod = (FILENAME !~ /^tests\//) ? 1 : 0
      is_cuda_src = (is_prod && FILENAME ~ /\.(cu|cuh)$/) ? 1 : 0
      if (is_cuda_src) cuda_src_seen++
    }
  }
  file_idx <= n_cat {
    if ($0 ~ /^### Estado 1/) { st = 1; next }
    if ($0 ~ /^### Estado 2/) { st = 2; next }
    if ($0 ~ /^### Estado 3/ || $0 ~ /^## /) { st = 0; next }
    if ((st == 1 || st == 2) && $0 ~ /^\| `[A-Za-z_][A-Za-z0-9_]*` \| `native\//) {
      split($0, cols, "|")
      s = cols[2]; gsub(/[` ]/, "", s)
      r = cols[3]; gsub(/[` ]/, "", r)
      sym_rel[s] = r
      sym_st[s] = st
      sym_sh[s] = cur_shard
      found_in_rel[s] = 0
      if (st == 1) {
        s1[s] = 1
        cnt[s] = 0
      } else {
        s2[s] = r
        s2_cnt[s] = 0
        s2_nf[s] = 0
      }
    }
    next
  }
  {
    cur_ln = FNR
    phys = $0
    sub(/\r$/, "", phys)
    if (in_raw) {
      rpos = index(phys, raw_end)
      if (rpos == 0) next
      in_raw = 0
      phys = " " substr(phys, rpos + length(raw_end))
    }
    plen = length(phys)
    if (plen > 0 && substr(phys, plen, 1) == "\\") {
      cand = logical phys
      if (allow_raw && index(cand, "R\"") > 0 && scan_clean(cand, 1)) {
        logical = ""
        scan_clean(cand, 0)
        next
      }
      logical = logical substr(phys, 1, plen - 1)
      next
    }
    full = logical phys
    logical = ""
    scan_clean(full, 0)
  }
  END {
    if (length(logical) > 0) scan_clean(logical, 0)
    bad = sov_bad
    if (cuda_src_seen < 3) {
      printf "[FAIL] Sovereign Gate 3 Zero-Sync CUDA audit scanned only %d CUDA source files (expected >= 3)!\n", cuda_src_seen > "/dev/stderr"
      bad++
    }
    for (s in sym_rel) {
      if (!found_in_rel[s]) {
        printf "[FAIL] DRY catalog drift (%s Estado %d): symbol '\''%s'\'' not found in active code of '\''%s'\''!\n", sym_sh[s], sym_st[s], s, sym_rel[s] > "/dev/stderr"
        bad++
      }
    }
    for (s in s1) {
      if (cnt[s] < 3) {
        printf "[FAIL] DRY catalog Estado 1 misclassification: '\''%s'\'' has only %d active non-comment occurrences (< 2 uses beyond definition; move to Estado 2 or wire >= 2 uses)!\n", s, cnt[s] > "/dev/stderr"
        bad++
      }
    }
    for (s in s2) {
      if (s2_nf[s] >= 4 || (s2[s] ~ /\.inc$/ && s2_nf[s] >= 3 && s2_cnt[s] >= 3) || (s2[s] ~ /\.(h|cuh)$/ && s2_nf[s] >= 3 && s2_cnt[s] >= 3)) {
        printf "[FAIL] DRY catalog Estado 2 under-promotion (%s): '\''%s'\'' is used across %d files (%d active occurrences; promote to Estado 1)!\n", sym_sh[s], s, s2_nf[s], s2_cnt[s] > "/dev/stderr"
        bad++
      }
    }
    exit(bad == 0 ? 0 : 1)
  }
' "${DRY_CATALOG_SHARDS[@]}" "${DRY_SRC_FILES[@]}"; then
  exit 1
fi
echo "[OK] DRY Symbol Catalog & Sovereign Gate 3 verified (${#DRY_CATALOG_SHARDS[@]} shards, ${DRY_S1_CHECKED} Estado 1 + ${DRY_S2_CHECKED} Estado 2 = ${DRY_CHECKED} symbols matched, 0 E3 debt, 0 duplicates, 0 index drift, 0 Estado-1/2 misclassification, 0 sovereign violations, 0 code drift)."

run_gpu_cmd() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    /usr/bin/lockf -k /tmp/scar_mps_gpu.lock "$@"
  else
    "$@"
  fi
}

assert_cli_clean_reject() {
  local label="$1"
  shift
  local rc=0
  "$@" 2>/dev/null || rc=$?
  if (( rc <= 0 || rc >= 126 )); then
    echo "[FAIL] ${label} returned ${rc} (expected clean rejection 1..125, not success/crash/127)!" >&2
    exit 1
  fi
}

if [[ "${MODE}" == "--full" ]]; then
  echo "=== [Gate 4/5] ASan + UBSan + Alignment + -Werror Dual-Mode (V1={0,1}) Build & Suite Execution ==="
  cleanup_san() { rm -rf "${NATIVE_DIR}/build_san" "${NATIVE_DIR}/build_san_v1"; }
  trap cleanup_san EXIT
  trap 'cleanup_san; exit 130' INT
  trap 'cleanup_san; exit 143' TERM
  rm -rf build_san build_san_v1
  NCPU="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
  make -j"${NCPU}" BUILD=build_san SANITIZE=1 SCAR_ENABLE_V1=0 all check_dag

  # Force sanitizer crashes to abort / exit 134 (>= 126) so negative CLI tests never swallow ASan/UBSan exitcode=1 on Linux.
  (
    export SCAR_TEST_BIN_DIR="${NATIVE_DIR}/build_san"
    export ASAN_OPTIONS="${ASAN_OPTIONS:+${ASAN_OPTIONS}:}abort_on_error=1:exitcode=134"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:+${UBSAN_OPTIONS}:}halt_on_error=1:abort_on_error=1:exitcode=134"
    ./build_san/test_c99_phase0
    ./build_san/test_scar_lean_native
    if [[ "$(uname -s)" == "Darwin" ]]; then
      run_gpu_cmd ./build_san/test_metal_phase1
      run_gpu_cmd ./build_san/test_scar_scientific_adversarial
      run_gpu_cmd ./build_san/scar_lean_metal bench --d-model 64 --batch 1 --seq-len 32 --steps 2
    else
      ./build_san/test_scar_scientific_adversarial
      ./build_san/scar_lean_cpu bench --d-model 64 --batch 1 --seq-len 32 --steps 2
    fi
    run_gpu_cmd ./build_san/scar-physics-bench rfi-filter --n-ant 16 --jammer-amp 1000
    run_gpu_cmd ./build_san/scar-physics-bench codec-bench --rows 64 --cols 128 --iters 1
    ./build_san/scar-physics-bench gather-bench --rows 64 --cols 128 --iters 200
    ./build_san/scar-qw4-convert --self-test
    run_gpu_cmd ./build_san/scar-qw4-infer --self-test
    run_gpu_cmd ./build_san/scar-qw4-serve --self-test
    assert_cli_clean_reject "scar-qw4-convert --bad-flag" ./build_san/scar-qw4-convert --bad-flag
    assert_cli_clean_reject "scar-qw4-convert missing args" ./build_san/scar-qw4-convert --model-dir /tmp
    assert_cli_clean_reject "scar-qw4-infer --bad-flag" ./build_san/scar-qw4-infer --bad-flag
    assert_cli_clean_reject "scar-qw4-infer missing model" ./build_san/scar-qw4-infer --model /nonexistent_qw4_san.scar
    assert_cli_clean_reject "scar-qw4-infer --agent-gates missing bpe" ./build_san/scar-qw4-infer --model /nonexistent_qw4_san.scar --agent-gates core
    assert_cli_clean_reject "scar-qw4-infer --agent-gates bogus selector" ./build_san/scar-qw4-infer --model /nonexistent_qw4_san.scar --bpe /nonexistent_qw4_san.bpe.scar --agent-gates bogus
    assert_cli_clean_reject "scar-qw4-infer --long-tokens without agent-gates" ./build_san/scar-qw4-infer --model /nonexistent_qw4_san.scar --long-tokens 4096
    assert_cli_clean_reject "scar-qw4-infer --self-test with agent-gates" ./build_san/scar-qw4-infer --self-test --agent-gates core
    assert_cli_clean_reject "scar-qw4-serve --bad-flag" ./build_san/scar-qw4-serve --bad-flag
    assert_cli_clean_reject "scar-qw4-serve --port 99999" ./build_san/scar-qw4-serve --port 99999
    assert_cli_clean_reject "scar-qw4-serve missing model" ./build_san/scar-qw4-serve --bpe /nonexistent.bpe.scar
    assert_cli_clean_reject "scar-physics-bench --bad-flag" ./build_san/scar-physics-bench gather-bench --bad-flag
    assert_cli_clean_reject "scar-physics-bench --rows 0" ./build_san/scar-physics-bench gather-bench --rows 0
    if [[ -f "../data/public_physical_benchmarks/spitzer_irac.fits" ]]; then
      ./build_san/scar-physics-bench verify-sha256 --data-dir ../data/public_physical_benchmarks
    elif [[ "${SCAR_REQUIRE_PHYSICS_CORPUS:-0}" == "1" ]]; then
      echo "[FAIL] SCAR_REQUIRE_PHYSICS_CORPUS=1 but ../data/public_physical_benchmarks/spitzer_irac.fits is missing!" >&2
      exit 1
    fi
  )
  rm -rf build_san

  # Gate 4B: Sanitized legacy v1 pass (exercises v1/scar_qw4_metal_lru_v1.mm & legacy codecs under ASan+UBSan+Alignment!)
  make -j"${NCPU}" BUILD=build_san_v1 SANITIZE=1 SCAR_ENABLE_V1=1 all check_dag
  (
    export SCAR_TEST_BIN_DIR="${NATIVE_DIR}/build_san_v1"
    export ASAN_OPTIONS="${ASAN_OPTIONS:+${ASAN_OPTIONS}:}abort_on_error=1:exitcode=134"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:+${UBSAN_OPTIONS}:}halt_on_error=1:abort_on_error=1:exitcode=134"
    ./build_san_v1/test_c99_phase0
    if [[ "$(uname -s)" == "Darwin" ]]; then
      run_gpu_cmd ./build_san_v1/test_metal_phase1
    fi
    ./build_san_v1/scar-qw4-convert --self-test
    run_gpu_cmd ./build_san_v1/scar-qw4-infer --self-test
    run_gpu_cmd ./build_san_v1/scar-qw4-serve --self-test
  )
  rm -rf build_san_v1
fi

echo "=== [Gate 5/5] Production -O3 Dual-Mode (SCAR_ENABLE_V1={0,1}) Build, Acyclic DAG & 0.0-ULP Cross-Build Verification (${MODE}) ==="
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
_g5_c99_v0="/tmp/scar_gate5_c99_v0_$$.bin"
_g5_c99_v1="/tmp/scar_gate5_c99_v1_$$.bin"
_g5_mtl_v0="/tmp/scar_gate5_mtl_v0_$$.bin"
_g5_mtl_v1="/tmp/scar_gate5_mtl_v1_$$.bin"
cleanup_gate5() {
  rm -rf "${NATIVE_DIR}/build_san" "${NATIVE_DIR}/build_san_v1" "${NATIVE_DIR}/build_v1" "${_g5_c99_v0}" "${_g5_c99_v1}" "${_g5_mtl_v0}" "${_g5_mtl_v1}"
}
trap cleanup_gate5 EXIT
trap 'cleanup_gate5; exit 130' INT
trap 'cleanup_gate5; exit 143' TERM

# 5A: Default build (SCAR_ENABLE_V1=0 — active v2/v3 production surface)
make clean && make -j"${NCPU}" SCAR_ENABLE_V1=0 all && make SCAR_ENABLE_V1=0 check_dag
SCAR_WAVE2C_PARETO_DUMP_PATH="${_g5_c99_v0}" make SCAR_ENABLE_V1=0 test_c99
if [[ "$(uname -s)" == "Darwin" ]]; then
  SCAR_WAVE2C_METAL_PARETO_DUMP_PATH="${_g5_mtl_v0}" run_gpu_cmd ./build/test_metal_phase1
fi
run_gpu_cmd ./build/scar-physics-bench rfi-filter --n-ant 16 --jammer-amp 1000
run_gpu_cmd ./build/scar-physics-bench codec-bench --rows 64 --cols 128 --iters 1
./build/scar-physics-bench gather-bench --rows 64 --cols 128 --iters 200
./build/scar-qw4-convert --self-test
run_gpu_cmd ./build/scar-qw4-infer --self-test
run_gpu_cmd ./build/scar-qw4-serve --self-test

# 5B: Isolated legacy v1 build (BUILD=build_v1 SCAR_ENABLE_V1=1 — Paper 2b / Wave-LRU compat; skips V1-invariant Titan/Codec C99 suites)
rm -rf build_v1
make -j"${NCPU}" BUILD=build_v1 SCAR_ENABLE_V1=1 all && make BUILD=build_v1 SCAR_ENABLE_V1=1 check_dag
SCAR_TEST_BIN_DIR="${NATIVE_DIR}/build_v1" SCAR_WAVE2C_PARETO_DUMP_PATH="${_g5_c99_v1}" ./build_v1/test_c99_phase0
if [[ "$(uname -s)" == "Darwin" ]]; then
  SCAR_WAVE2C_METAL_PARETO_DUMP_PATH="${_g5_mtl_v1}" run_gpu_cmd ./build_v1/test_metal_phase1
fi
./build_v1/scar-qw4-convert --self-test
run_gpu_cmd ./build_v1/scar-qw4-infer --self-test
run_gpu_cmd ./build_v1/scar-qw4-serve --self-test

# 5C: Cross-build 0.0-ULP bit-exact proof on Active-Pareto D=512 E2E (V1=0 == V1=1)
if [[ ! -s "${_g5_c99_v0}" || ! -s "${_g5_c99_v1}" ]] || ! cmp -s "${_g5_c99_v0}" "${_g5_c99_v1}"; then
  echo "[FAIL] Gate 5 cross-build 0.0-ULP C99 Active-Pareto D=512 mismatch between SCAR_ENABLE_V1=0 and SCAR_ENABLE_V1=1!" >&2
  exit 1
fi
if [[ "$(uname -s)" == "Darwin" ]]; then
  if [[ ! -s "${_g5_mtl_v0}" || ! -s "${_g5_mtl_v1}" ]] || ! cmp -s "${_g5_mtl_v0}" "${_g5_mtl_v1}"; then
    echo "[FAIL] Gate 5 cross-build 0.0-ULP Metal Active-Pareto D=512 mismatch between SCAR_ENABLE_V1=0 and SCAR_ENABLE_V1=1!" >&2
    exit 1
  fi
fi
echo "[OK] Gate 5 cross-build 0.0-ULP Active-Pareto D=512 E2E verified bit-exact (V1=0 == V1=1)."
rm -f "${_g5_c99_v0}" "${_g5_c99_v1}" "${_g5_mtl_v0}" "${_g5_mtl_v1}"

if command -v nvcc >/dev/null 2>&1; then
  make -j"${NCPU}" SCAR_ENABLE_V1=0 cuda
  make -j"${NCPU}" BUILD=build_v1 SCAR_ENABLE_V1=1 cuda
fi
rm -rf build_v1
find /tmp -maxdepth 1 -name 'scar_*' ! -name 'scar_mps_gpu.lock' -exec rm -rf {} + 2>/dev/null || true
if [[ "${MODE}" == "--quick" ]]; then
  echo "=== QUICK NATIVE GATES PASSED 100% ==="
else
  echo "=== ALL SOVEREIGN NATIVE GATES PASSED 100% ==="
fi
