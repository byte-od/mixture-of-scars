/*
 * native/tools/scar_expand_isometric.c
 *
 * Sovereign AOT Isometric Geodesic Width & Macro-Cycle Expansion Tool (Edge -> Core)
 * for .sfield.scar v9 ("SCARFDv9") Containers (Full Multi-Organ & Scar Lean Core):
 *   - Expands (d_form, d_world, d_bus, d_key, num_cycles) with ZERO Matryoshka distortion tax
 *     (cos(logits_expanded, logits_base) > 0.999999 on day 0!).
 *   - Preserves SCAR_SFIELD_FLAG_LEAN_CORE and SCAR_SFIELD_FLAG_PROPER_TIME_SO2 (handling absent
 *     optional organs TRI_COMPASS / MIX_W / MIX_F / POINT3D / VALUE_POLE cleanly).
 *   - Delegates directly to canonical `scar_expand_model_v9_isometric` in `libscar_codec` (zero duplication).
 */

#include "scar_cli_args.h"
#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(FILE* out, const char* prog) {
    fprintf(out, "Usage: %s <in.sfield.scar> <out.sfield.scar> [--d-form DF] [--d-world DW] [--d-bus DB] [--d-key DK]\n",
            prog);
    fprintf(out, "          [--cycles M] [--mos-experts E] [--mos-topk K] [--num-mem-stages L] [--enable-3d 0|1] [--promote-titan]\n");
}

static int parse_u32_arg(const char* flag, const char* str, uint32_t* out_val, int require_mult64) {
    if (require_mult64) {
        return scar_cli_parse_u32_mult64("Error:", flag, str, 1, out_val);
    }
    return scar_cli_parse_u32_bounded("Error:", flag, str, 0u, 65535u, out_val);
}

int main(int argc, char** argv) {
    if (argc == 2 && scar_cli_is_help_arg(argv[1])) {
        print_usage(stdout, argv[0]);
        return 0;
    }
    if (argc < 3 || scar_cli_is_flag_or_help_arg(argv[1]) || scar_cli_is_flag_or_help_arg(argv[2])) {
        print_usage(stderr, argv[0]);
        return 1;
    }

    const char* in_path  = argv[1];
    const char* out_path = argv[2];
    uint32_t df = 0u, dw = 0u, db = 0u, dk = 0u, cycles = 0u, mos_exp = 0u, mos_topk = 0u, num_mem_stages = 0u;
    int promote_titan = 0;
    int enable_3d_ovr = -1;

    for (int i = 3; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) { print_usage(stdout, argv[0]); return 0; }
        else if (strcmp(argv[i], "--d-form") == 0 && i + 1 < argc) { if (parse_u32_arg("--d-form", argv[++i], &df, 1) != 0) return 1; }
        else if (strcmp(argv[i], "--d-world") == 0 && i + 1 < argc) { if (parse_u32_arg("--d-world", argv[++i], &dw, 1) != 0) return 1; }
        else if (strcmp(argv[i], "--d-bus") == 0 && i + 1 < argc) { if (parse_u32_arg("--d-bus", argv[++i], &db, 1) != 0) return 1; }
        else if (strcmp(argv[i], "--d-key") == 0 && i + 1 < argc) { if (parse_u32_arg("--d-key", argv[++i], &dk, 1) != 0) return 1; }
        else if (strcmp(argv[i], "--cycles") == 0 && i + 1 < argc) {
            if (parse_u32_arg("--cycles", argv[++i], &cycles, 0) != 0) return 1;
            if (cycles > SCAR_MAX_MACRO_CYCLES) {
                fprintf(stderr, "Error: '--cycles' (%u) exceeds SCAR_MAX_MACRO_CYCLES (%u)\n", cycles, SCAR_MAX_MACRO_CYCLES);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--mos-experts") == 0 && i + 1 < argc) { if (parse_u32_arg("--mos-experts", argv[++i], &mos_exp, 0) != 0) return 1; }
        else if (strcmp(argv[i], "--mos-topk") == 0 && i + 1 < argc) {
            if (parse_u32_arg("--mos-topk", argv[++i], &mos_topk, 0) != 0) return 1;
            if (mos_topk > SCAR_MOS_MAX_TOPK) {
                fprintf(stderr, "Error: '--mos-topk' (%u) must be <= %u\n", mos_topk, SCAR_MOS_MAX_TOPK);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--num-mem-stages") == 0 && i + 1 < argc) {
            if (parse_u32_arg("--num-mem-stages", argv[++i], &num_mem_stages, 0) != 0) return 1;
            if (num_mem_stages == 0u || num_mem_stages > SCAR_MAX_MACRO_CYCLES) {
                fprintf(stderr, "Error: '--num-mem-stages' (%u) must be in [1..%u]\n", num_mem_stages, SCAR_MAX_MACRO_CYCLES);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--enable-3d") == 0 && i + 1 < argc) {
            uint32_t e3d = 0u;
            if (parse_u32_arg("--enable-3d", argv[++i], &e3d, 0) != 0 || e3d > 1u) return 1;
            enable_3d_ovr = (e3d != 0u) ? 1 : 0;
        }
        else if (strcmp(argv[i], "--promote-titan") == 0) promote_titan = 1;
        else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", argv[i]);
            print_usage(stderr, argv[0]);
            return 1;
        }
    }

    if (scar_paths_may_alias(in_path, out_path)) {
        fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                in_path, out_path);
        return 1;
    }

    int rc = scar_promote_and_grow_v9_ex(
        in_path, out_path, df, dw, db, dk, cycles, mos_exp, mos_topk, promote_titan, enable_3d_ovr, num_mem_stages
    );
    if (rc != 0) {
        fprintf(stderr, "Error: %s failed (%s -> %s)\n",
                promote_titan ? "Lean -> Titan promotion" : "isometric geodesic expansion",
                in_path, out_path);
        return 1;
    }
    printf("%s succeeded -> '%s'\n",
           promote_titan ? "Zero-shock Lean -> Titan promotion" : "Isometric expansion",
           out_path);
    return 0;
}
