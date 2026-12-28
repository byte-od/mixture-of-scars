/*
 * native/src/cli/scar_cli.c
 *
 * Sovereign AOT Command-Line Interface for ScarCodec v6, .sfield.scar v9, .uscar v2,
 * .scarshard, .stel, Reference Crystal-Only CPU Inference, and PointScarFlow 3D.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_cli_args.h"
#include "scar_codec_internal.h"
#include "scar_model_layout.h"
#include "scar_physics_lab.h"
#include "scar_scientific_codec.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void print_usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s compress   <in.bin|.fits|.nc|.npy> <out> [--e8|--vq4|--codec e8|d4] [--rel-err|--max-rel-err <tol>] [--abs-tol <f64>]\n", prog);
    printf("                [--var <nc3_var>] [--raw] [--rows <R> --cols <C> [--scar-rank <0..64>] [--sci2d|--o1-gather] [--max-spikes <N>]]\n");
    printf("                [--nd <D0,D1,D2,...> [--spectral-rank <K>] [--max-spikes <N>]] [--zarr]\n");
    printf("                (Auto-detects FITS, NetCDF-3, and .npy by magic bytes; default without tolerance/spikes is 0-ULP exact lossless;\n");
    printf("                 2D scientific files default to SC2DSCAR v2 O(1) gather; bare --rows/--cols on raw .bin uses SC2DSCAR v3.)\n");
    printf("  %s bench-file <in.fits|.nc|.npy|.bin> [--codec d4|e8|--vq4|--e8] [--lossless] [--rel-err <tol>] [--abs-tol <f64>]\n", prog);
    printf("                [--max-spikes <N>] [--scar-rank <0..64>] [--spectral-rank <K>] [--var <nc3_var>] [--raw]\n");
    printf("                [--rows <R> --cols <C> | --nd <D0,D1,...>] [--gather-iters <N>] [--out <out.scar>] [--preview-png <out.png> [--preview-flip-y]]\n");
    printf("                (End-to-end scientific codec benchmark: ratio, RMSE/Rel-RMSE/MaxErr/SNR, NaN & zero isolation, O(1) gather/strip,\n");
    printf("                 and optional 3-panel [Original | Reconstructed | |Error|] zero-dep PNG preview with auto FITS/CF Y-orientation.)\n");
    printf("  %s decompress <in.scar|.scarnd|.szr6> <out_f32.bin>\n", prog);
    printf("  %s gather     <in_sci2d.scar> <out_blk64.bin> --row <R> --col-block <CB>\n", prog);
    printf("  %s build-v9   <out.sfield.scar> [--dim <D>] [--cycles <M>] [--scar-rank <R>]\n", prog);
    printf("  %s pack-shard <in_utf8.txt> <out.scarshard> [--seq-len <L>]\n", prog);
    printf("  %s infer      <model.sfield.scar> <prompt_utf8> [--uscar <store.uscar>]\n", prog);
    printf("  %s point3d    <model.sfield.scar> <out_xyz.bin> [--points <N>] [--steps <S>]\n", prog);
    printf("  %s info       <container_file>\n", prog);
}

static int cmd_info(const char* path) {
    ScarMmapView mv = SCAR_MMAP_VIEW_INIT;
    if (scar_mmap_open(path, 0, &mv) != 0 || mv.byte_len < 32u) {
        scar_mmap_close(&mv);
        fprintf(stderr, "Error: failed to open container '%s'\n", path);
        return 1;
    }
    const uint8_t* p = (const uint8_t*)mv.base_ptr;
    int rc = 0;

    if (mv.byte_len >= 64u && memcmp(p, "SCARv6\0\0", 8u) == 0) {
        ScarContainerHeaderV6 h;
        memcpy(&h, p, sizeof(h));
        int ok = (scar_v6_decode_f32_from_buf(p, mv.byte_len, NULL, 0) > 0u);
        int is_raw = ((h.flags & SCAR_V6_FLAG_RAW_BYPASS) != 0u) ? 1 : 0;
        const char* raw_tag = is_raw ? ", RAW_BYPASS" : "";
        const char* codec_name = (h.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) ? "D4_VQ4"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? "GOSSET_E8"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) ? "INT4_BLK64"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_TWISTED_DUAL_E8) ? "TWISTED_DUAL_E8"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_RACE4_TWISTED_E8) ? "RACE4_TWISTED_E8"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) ? "TWISTED_TRIPLE_E8"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8) ? "JOINT_RACE4_E8"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_E8H_12B) ? "E8H_12B"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? "HOLO4_E8H_14B"
                               : (h.codec_mode == SCAR_SCI2D_CODEC_E8H_14B_PURE) ? "E8H_14B_PURE"
                               : "UNKNOWN";
        if ((h.flags & SCAR_V6_FLAG_2D_SCAR) != 0u && mv.byte_len >= 128u) {
            ScarV6Scar2DHeader h2d;
            memcpy(&h2d, p + 64u, sizeof(h2d));
            int is_raw2d = is_raw ||
                           (h2d.version2d == 2u && (h2d.reserved[0] & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u);
            const char* raw2d_tag = is_raw2d ? ", RAW_BYPASS" : "";
            printf("Container: .scar v%u (%s%s) | bytes=%zu | numel=%u | 2d=(v%u, %ux%u, rank=%u, gamma=%.4f) | blocks=%u | spikes=%u | crc=%s\n",
                   h.version, codec_name, raw2d_tag, mv.byte_len,
                   h.orig_numel, h2d.version2d, h2d.rows, h2d.cols, h2d.scar_rank, h2d.gamma_scar,
                   h.num_blocks, h.num_spikes, ok ? "OK" : "FAIL");
        } else {
            printf("Container: .scar v%u (%s%s) | bytes=%zu | numel=%u | blocks=%u | spikes=%u | crc=%s\n",
                   h.version, codec_name, raw_tag, mv.byte_len,
                   h.orig_numel, h.num_blocks, h.num_spikes, ok ? "OK" : "FAIL");
        }
        rc = ok ? 0 : 2;
    } else if (mv.byte_len >= 64u && memcmp(p, "SCARNDv1", 8u) == 0) {
        ScarContainerHeaderNDv1 h;
        memcpy(&h, p, sizeof(h));
        uint64_t nd_shape[SCAR_ND_MAX_DIMS];
        uint32_t nd_ndim = 0u;
        size_t nd_numel = scar_nd_decode_from_buf(p, mv.byte_len, NULL, NULL, 0u, nd_shape, &nd_ndim);
        int ok = (nd_numel > 0u);
        const char* nd_raw_tag = ((h.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) ? " (RAW_BYPASS)" : "";
        printf("Container: .scarnd v%u%s | bytes=%zu | ndim=%u | numel=%zu | k_spec=%u | spikes3d=%u | crc=%s\n",
               h.version, nd_raw_tag, mv.byte_len, h.ndim, nd_numel, h.k_spec, h.num_3d_spikes, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else if (memcmp(p, "SZR6", 4u) == 0) {
        int zver_kind = scar_szr6_inspect_version(p, mv.byte_len);
        if (zver_kind == 1) {
            uint32_t ndim = scar_ld_u32(p + 12u);
            size_t z_numel = scar_zarr3_decode_f32(p, mv.byte_len, NULL, 0u);
            int ok = (z_numel > 0u);
            printf("Container: SZR6 v1 (<f4) | bytes=%zu | ndim=%u | numel=%zu | crc=%s\n",
                   mv.byte_len, ndim, z_numel, ok ? "OK" : "FAIL");
            rc = ok ? 0 : 2;
        } else if (zver_kind == 2) {
            ScarZarr3NdHeaderV2 h;
            memcpy(&h, p, sizeof(h));
            int ok = (scar_zarr3_nd_verify_v2_bytes(p, mv.byte_len, &h) == 0);
            printf("Container: SZR6 v%u | bytes=%zu | dtype=%u | ndim=%u | numel=%llu | raw=%llu | crc=%s\n",
                   (unsigned)h.version, mv.byte_len, (unsigned)h.dtype_u16, h.ndim,
                   (unsigned long long)h.numel, (unsigned long long)h.raw_bytes, ok ? "OK" : "FAIL");
            rc = ok ? 0 : 2;
        } else {
            fprintf(stderr, "Invalid SZR6 container header in '%s'\n", path);
            rc = 2;
        }
    } else if (mv.byte_len >= 64u && memcmp(p, SCAR_SFIELD_MAGIC_V10, 8u) == 0) {
        ScarFieldHeaderV9 h;
        memcpy(&h, p, sizeof(h));
        int ok = (scar_sfield_v9_verify_layout_bytes(p, mv.byte_len, 1) == 0);
        int is_lean = (h.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1 : 0;
        int has_3d  = (h.flags & SCAR_SFIELD_FLAG_HAS_3D) ? 1 : 0;
        int prop_so2 = (h.flags & SCAR_SFIELD_FLAG_PROPER_TIME_SO2) ? 1 : 0;
        int mos_dc   = (h.flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) ? 1 : 0;
        int is_mh    = (h.flags & SCAR_SFIELD_FLAG_SCACHE_MH) ? 1 : 0;
        printf("Container: .sfield.scar v%u (E8-MultiShell 1.25bpw) | bytes=%zu | dims=(%u/%u/%u, k=%u) | cycles=%u | descs=%u | mos=%u (dc=%d) | mh=%d | lean=%d | 3d=%d | prop_so2=%d | crc=%s\n",
               h.version, mv.byte_len, h.d_form, h.d_world, h.d_bus, h.d_key,
               h.num_cycles, h.num_descriptors, h.num_mos_experts, mos_dc, is_mh, is_lean, has_3d, prop_so2, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else if (mv.byte_len >= 64u && memcmp(p, "USCARv2\0", 8u) == 0) {
        UScarHeaderV2 h;
        memcpy(&h, p, sizeof(h));
        int ok = (uscar_v2_verify_full_bytes(p, mv.byte_len) == 0);
        printf("Container: .uscar v%u | bytes=%zu | dw=%u db=%u | buckets=%u | carts=%u | crc=%s\n",
               h.version, mv.byte_len, h.d_world, h.d_bus, h.num_buckets, h.num_cartridges, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else if (mv.byte_len >= 64u && memcmp(p, "SCSHARD1", 8u) == 0) {
        ScarShardHeaderV1 h;
        memcpy(&h, p, sizeof(h));
        int ok = (scar_shard_verify_mmap(&mv) == 0);
        printf("Container: .scarshard v%u | bytes=%zu | seqs=%llu | total_utf8=%llu | max_seq=%u | crc=%s\n",
               h.version, mv.byte_len, (unsigned long long)h.num_sequences,
               (unsigned long long)h.total_bytes, h.max_seq_len, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else if (mv.byte_len >= 64u && memcmp(p, "SCARTEL1", 8u) == 0) {
        ScarTelemetryHeaderV1 h;
        memcpy(&h, p, sizeof(h));
        int ok = (scar_stel_verify_bytes(p, mv.byte_len) == 0);
        printf("Container: .stel v%u | bytes=%zu | cap=%u | layers=%u | mos=%u | logged=%llu | crc=%s\n",
               h.version, mv.byte_len, h.ring_capacity, h.num_layers, h.num_mos_experts,
               (unsigned long long)h.total_steps_logged, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else {
        fprintf(stderr, "Unknown container magic in '%s'\n", path);
        rc = 1;
    }

    scar_mmap_close(&mv);
    return rc;
}

static int parse_f32_nonneg(const char* flag, const char* s, float* out_v) {
    return scar_cli_parse_f32_nonneg("Error:", flag, s, out_v);
}

static int parse_u32_bounded(
    const char* flag,
    const char* s,
    uint32_t min_v,
    uint32_t max_v,
    uint32_t* out_v
) {
    return scar_cli_parse_u32_bounded("Error:", flag, s, min_v, max_v, out_v);
}

static int parse_nd_shape(
    const char* s,
    uint64_t out_shape[SCAR_ND_MAX_DIMS],
    uint32_t* out_ndim,
    uint64_t* out_prod
) {
    if (s == NULL || s[0] == '\0' || out_shape == NULL || out_ndim == NULL || out_prod == NULL) {
        fprintf(stderr, "Error: '--nd' requires 3..%u comma-separated positive dimensions\n", SCAR_ND_MAX_DIMS);
        return -1;
    }
    uint32_t nd = 0u;
    uint64_t prod = 1ULL;
    const char* p = s;
    for (;;) {
        if (nd >= SCAR_ND_MAX_DIMS) {
            fprintf(stderr, "Error: '--nd' exceeds maximum %u dimensions\n", SCAR_ND_MAX_DIMS);
            return -1;
        }
        const char* comma = strchr(p, ',');
        size_t tok_len = (comma != NULL) ? (size_t)(comma - p) : strlen(p);
        if (tok_len == 0u || tok_len >= 32u) {
            fprintf(stderr, "Error: invalid dimension token in '--nd' ('%s')\n", s);
            return -1;
        }
        char tok[32];
        memcpy(tok, p, tok_len);
        tok[tok_len] = '\0';
        uint64_t d = 0ULL;
        if (scar_cli_parse_u64_bounded("Error:", "--nd", tok, 1ULL, 0x7FFFFFFFULL, &d) != 0) {
            return -1;
        }
        if (d > 0x7FFFFFFFULL / prod) {
            fprintf(stderr, "Error: '--nd' product exceeds maximum float32 count\n");
            return -1;
        }
        out_shape[nd++] = d;
        prod *= d;
        if (comma == NULL) {
            break;
        }
        p = comma + 1;
    }
    if (nd < 3u) {
        fprintf(stderr, "Error: '--nd' requires at least 3 dimensions (got %u)\n", nd);
        return -1;
    }
    *out_ndim = nd;
    *out_prod = prod;
    return 0;
}

static int write_bytes_to_file(const char* path, const uint8_t* data, size_t len) {
    if (path == NULL || data == NULL || len == 0u) {
        return -1;
    }
    return scar_write_buffer_atomic(path, data, len);
}

typedef struct {
    ScarMmapView         mv;
    ScarPhysicsTensorF32 tensor;
    const float*         data;
    size_t               numel;
    uint32_t             ndim;
    uint64_t             shape[SCAR_ND_MAX_DIMS];
    ScarSciFileFormat    fmt;
    int                  is_scientific;
    int                  origin_lower;
    char                 detail[160];
} ScarCliLoadedInput;

static void cli_loaded_input_free(ScarCliLoadedInput* inp) {
    if (inp == NULL) return;
    scar_mmap_close(&inp->mv);
    scar_physics_tensor_free(&inp->tensor);
    memset(inp, 0, sizeof(*inp));
    scar_mmap_view_init(&inp->mv);
}

static int cli_load_input_array(
    const char* path,
    const char* var_name_opt,
    int force_raw,
    ScarCliLoadedInput* out
) {
    if (path == NULL || out == NULL) return -1;
    memset(out, 0, sizeof(*out));
    scar_mmap_view_init(&out->mv);

    if (scar_mmap_open(path, 0, &out->mv) != 0 || out->mv.byte_len == 0u) {
        scar_mmap_close(&out->mv);
        fprintf(stderr, "Error: failed opening input '%s'\n", path);
        return -1;
    }

    ScarSciFileFormat fmt = force_raw
        ? SCAR_SCI_FMT_UNKNOWN
        : scar_io_detect_scientific_format_bytes((const uint8_t*)out->mv.base_ptr, out->mv.byte_len);

    if (fmt == SCAR_SCI_FMT_UNSUPPORTED_HDF5) {
        scar_mmap_close(&out->mv);
        fprintf(stderr, "Error: '%s' is HDF5/NetCDF-4 (supported inputs: FITS, NetCDF-3 Classic, .npy, or raw float32 .bin with --raw)\n",
                path);
        return -1;
    }

    if (fmt == SCAR_SCI_FMT_FITS || fmt == SCAR_SCI_FMT_NETCDF3 || fmt == SCAR_SCI_FMT_NPY) {
        scar_mmap_close(&out->mv);
        if (var_name_opt != NULL && fmt != SCAR_SCI_FMT_NETCDF3) {
            fprintf(stderr, "Error: '--var' is only valid for NetCDF-3 inputs (detected %s for '%s')\n",
                    scar_io_scientific_format_name(fmt), path);
            return -1;
        }
        if (scar_io_load_scientific_array_f32(
                path, var_name_opt, 0, &out->tensor, &out->fmt, out->detail, sizeof(out->detail)) != 0 ||
            out->tensor.data == NULL || out->tensor.numel == 0u ||
            out->tensor.ndim == 0u || out->tensor.ndim > 4u) {
            scar_physics_tensor_free(&out->tensor);
            fprintf(stderr, "Error: failed parsing %s scientific array '%s'\n",
                    scar_io_scientific_format_name(fmt), path);
            return -1;
        }
        out->data = out->tensor.data;
        out->numel = out->tensor.numel;
        out->ndim = out->tensor.ndim;
        for (uint32_t d = 0u; d < out->ndim; ++d) out->shape[d] = out->tensor.shape[d];
        out->is_scientific = 1;
        out->origin_lower = out->tensor.origin_lower ? 1 : 0;
        return 0;
    }

    if (var_name_opt != NULL) {
        scar_mmap_close(&out->mv);
        fprintf(stderr, "Error: '--var' is only valid for NetCDF-3 inputs\n");
        return -1;
    }
    if ((out->mv.byte_len % sizeof(float)) != 0u) {
        scar_mmap_close(&out->mv);
        fprintf(stderr, "Error: input '%s' must be non-empty float32 binary (or FITS / NetCDF-3 / .npy)\n", path);
        return -1;
    }
    out->data = (const float*)out->mv.base_ptr;
    out->numel = out->mv.byte_len / sizeof(float);
    out->ndim = 1u;
    out->shape[0] = (uint64_t)out->numel;
    out->fmt = SCAR_SCI_FMT_UNKNOWN;
    out->is_scientific = 0;
    snprintf(out->detail, sizeof(out->detail), "RAW_F32_BIN");
    return 0;
}

static int cli_parse_codec_arg(int argc, char** argv, int* io_idx, int* out_use_e8) {
    if (*io_idx + 1 >= argc) {
        fprintf(stderr, "Error: missing value for '%s'\n", argv[*io_idx]);
        return -1;
    }
    const char* cval = argv[++(*io_idx)];
    if (strcmp(cval, "e8") == 0) {
        *out_use_e8 = 1;
        return 0;
    }
    if (strcmp(cval, "d4") == 0 || strcmp(cval, "vq4") == 0) {
        *out_use_e8 = 0;
        return 0;
    }
    fprintf(stderr, "Error: '--codec' expects 'e8' or 'd4' (got '%s')\n", cval);
    return -1;
}

static int cli_parse_var_arg(int argc, char** argv, int* io_idx, const char** out_var) {
    if (*io_idx + 1 >= argc) {
        fprintf(stderr, "Error: missing value for '--var'\n");
        return -1;
    }
    const char* v = argv[++(*io_idx)];
    if (scar_cli_is_flag_or_help_arg(v)) {
        fprintf(stderr, "Error: '--var' requires a NetCDF-3 variable name (got '%s')\n", v);
        return -1;
    }
    *out_var = v;
    return 0;
}

static int cli_autoroute_scientific_shape(
    const ScarCliLoadedInput* inp,
    int* io_has_rows,
    int* io_has_cols,
    uint32_t* io_rows,
    uint32_t* io_cols,
    int* io_is_sci2d_opt,
    int* io_has_nd,
    uint64_t nd_shape[SCAR_ND_MAX_DIMS],
    uint32_t* io_nd_ndim,
    uint64_t* io_nd_prod
) {
    if (inp == NULL || !inp->is_scientific || *io_has_rows || *io_has_nd) return 0;
    if (inp->ndim == 2u) {
        if (inp->shape[0] > 0x7FFFFFFFULL || inp->shape[1] > 0x7FFFFFFFULL) {
            fprintf(stderr, "Error: 2D shape exceeds SC2DSCAR bounds\n");
            return -1;
        }
        *io_rows = (uint32_t)inp->shape[0];
        *io_cols = (uint32_t)inp->shape[1];
        *io_has_rows = 1;
        *io_has_cols = 1;
        if (io_is_sci2d_opt != NULL) *io_is_sci2d_opt = 1;
    } else if (inp->ndim >= 3u) {
        if (io_is_sci2d_opt != NULL && *io_is_sci2d_opt) {
            fprintf(stderr, "Error: '--sci2d'/'--o1-gather' requires a 2D array or explicit '--rows' and '--cols'\n");
            return -1;
        }
        for (uint32_t d = 0u; d < inp->ndim; ++d) nd_shape[d] = inp->shape[d];
        *io_nd_ndim = inp->ndim;
        *io_nd_prod = (uint64_t)inp->numel;
        *io_has_nd = 1;
    }
    return 0;
}

static int cli_verify_sci2d_blk64_parity(
    const float blk64[64],
    const float* dec_buf,
    uint32_t cols,
    uint32_t row_idx,
    uint32_t col_blk,
    const char* tag
) {
    uint32_t c0 = col_blk * 64u;
    uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
    for (uint32_t j = 0u; j < valid; ++j) {
        if (scar_ld_u32(&blk64[j]) != scar_ld_u32(&dec_buf[(size_t)row_idx * (size_t)cols + (size_t)(c0 + j)])) {
            fprintf(stderr, "Error: SC2DSCAR v2 %s mismatch vs full decode at (row=%u, col=%u)\n",
                    tag, row_idx, c0 + j);
            return -1;
        }
    }
    for (uint32_t j = valid; j < 64u; ++j) {
        if (scar_ld_u32(&blk64[j]) != 0u) {
            fprintf(stderr, "Error: SC2DSCAR v2 %s non-zero tail pad at (row=%u, j=%u)\n",
                    tag, row_idx, j);
            return -1;
        }
    }
    return 0;
}

static void cli_format_shape_str(const uint64_t* shape, uint32_t ndim, char* buf, size_t cap) {
    if (buf == NULL || cap == 0u) return;
    buf[0] = '\0';
    size_t pos = 0u;
    for (uint32_t d = 0u; d < ndim && pos + 1u < cap; ++d) {
        int n = snprintf(buf + pos, cap - pos, "%s%llu",
                         (d == 0u) ? "" : "x", (unsigned long long)shape[d]);
        if (n <= 0) break;
        pos += ((size_t)n < cap - pos) ? (size_t)n : (cap - pos - 1u);
    }
}

typedef struct {
    const char* var_name;
    int         use_e8;
    int         force_raw;
    float       rel_err;
    double      abs_tol;
    int         has_rel_err;
    int         has_abs_tol;
    int         has_max_spikes;
    int         has_rows;
    int         has_cols;
    int         has_nd;
    int         has_scar_rank;
    int         has_spectral_rank;
    uint32_t    rows;
    uint32_t    cols;
    uint32_t    scar_rank;
    uint32_t    spectral_rank;
    uint32_t    max_spikes;
    uint64_t    nd_shape[SCAR_ND_MAX_DIMS];
    uint32_t    nd_ndim;
    uint64_t    nd_prod;
} ScarCliSciOpts;

static void cli_sci_opts_init(ScarCliSciOpts* o, int default_use_e8) {
    memset(o, 0, sizeof(*o));
    o->use_e8 = default_use_e8;
    o->scar_rank = 8u;
}

/* Returns 1 if consumed, 0 if unrecognized by common table, -1 on parse error. */
static int cli_parse_common_sci_flag(int argc, char** argv, int* io_idx, ScarCliSciOpts* o) {
    const char* arg = argv[*io_idx];
    if (strcmp(arg, "--vq4") == 0) {
        o->use_e8 = 0;
        return 1;
    }
    if (strcmp(arg, "--e8") == 0) {
        o->use_e8 = 1;
        return 1;
    }
    if (strcmp(arg, "--raw") == 0) {
        o->force_raw = 1;
        return 1;
    }
    if (strcmp(arg, "--var") == 0) {
        return (cli_parse_var_arg(argc, argv, io_idx, &o->var_name) == 0) ? 1 : -1;
    }
    if (strcmp(arg, "--codec") == 0) {
        return (cli_parse_codec_arg(argc, argv, io_idx, &o->use_e8) == 0) ? 1 : -1;
    }
    if (strcmp(arg, "--rel-err") == 0 || strcmp(arg, "--max-rel-err") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (parse_f32_nonneg(arg, argv[++(*io_idx)], &o->rel_err) != 0) return -1;
        o->has_rel_err = 1;
        return 1;
    }
    if (strcmp(arg, "--abs-tol") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (scar_cli_parse_f64_nonneg("Error:", "--abs-tol", argv[++(*io_idx)], &o->abs_tol) != 0) return -1;
        o->has_abs_tol = 1;
        return 1;
    }
    if (strcmp(arg, "--max-spikes") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (parse_u32_bounded("--max-spikes", argv[++(*io_idx)], 0u, 0x7FFFFFFFu, &o->max_spikes) != 0) return -1;
        o->has_max_spikes = 1;
        return 1;
    }
    if (strcmp(arg, "--scar-rank") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (parse_u32_bounded("--scar-rank", argv[++(*io_idx)], 0u, 64u, &o->scar_rank) != 0) return -1;
        o->has_scar_rank = 1;
        return 1;
    }
    if (strcmp(arg, "--spectral-rank") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (parse_u32_bounded("--spectral-rank", argv[++(*io_idx)], 1u, SCAR_ND_MAX_D0, &o->spectral_rank) != 0) return -1;
        o->has_spectral_rank = 1;
        return 1;
    }
    if (strcmp(arg, "--rows") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (parse_u32_bounded("--rows", argv[++(*io_idx)], 1u, 0x7FFFFFFFu, &o->rows) != 0) return -1;
        o->has_rows = 1;
        return 1;
    }
    if (strcmp(arg, "--cols") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (parse_u32_bounded("--cols", argv[++(*io_idx)], 1u, 0x7FFFFFFFu, &o->cols) != 0) return -1;
        o->has_cols = 1;
        return 1;
    }
    if (strcmp(arg, "--nd") == 0) {
        if (*io_idx + 1 >= argc) {
            fprintf(stderr, "Error: missing value for '%s'\n", arg);
            return -1;
        }
        if (parse_nd_shape(argv[++(*io_idx)], o->nd_shape, &o->nd_ndim, &o->nd_prod) != 0) return -1;
        o->has_nd = 1;
        return 1;
    }
    return 0;
}

static int cli_validate_common_sci_pre(const ScarCliSciOpts* o, int is_sci2d) {
    if (o->has_rows != o->has_cols) {
        fprintf(stderr, "Error: '--rows' and '--cols' must be specified together\n");
        return -1;
    }
    if (o->has_nd && (o->has_rows || is_sci2d)) {
        fprintf(stderr, "Error: '--nd' cannot be combined with '--rows'/'--cols' or '--sci2d'\n");
        return -1;
    }
    if (o->has_abs_tol && o->has_rel_err) {
        fprintf(stderr, "Error: '--abs-tol' and '--rel-err' cannot be combined\n");
        return -1;
    }
    if (o->has_max_spikes && (o->has_rel_err || o->has_abs_tol)) {
        fprintf(stderr, "Error: '--max-spikes' cannot be combined with '--rel-err' or '--abs-tol'\n");
        return -1;
    }
    return 0;
}

static int cli_validate_common_sci_post(
    const ScarCliSciOpts* o,
    size_t numel,
    int is_zarr,
    const char* nd_d0_hint
) {
    if (o->has_rows && (uint64_t)o->rows * (uint64_t)o->cols != (uint64_t)numel) {
        fprintf(stderr, "Error: --rows (%u) * --cols (%u) != input element count (%zu)\n",
                o->rows, o->cols, numel);
        return -1;
    }
    if (o->has_nd && o->nd_prod != (uint64_t)numel) {
        fprintf(stderr, "Error: --nd product (%llu) != input element count (%zu)\n",
                (unsigned long long)o->nd_prod, numel);
        return -1;
    }
    if (o->has_spectral_rank && !o->has_nd) {
        fprintf(stderr, "Error: '--spectral-rank' requires 3D/4D input or '--nd'\n");
        return -1;
    }
    if (o->has_nd && !is_zarr && o->nd_shape[0] > (uint64_t)SCAR_ND_MAX_D0) {
        fprintf(stderr, "Error: leading axis shape[0]=%llu exceeds SCARNDv1 limit SCAR_ND_MAX_D0=%u (%s)\n",
                (unsigned long long)o->nd_shape[0], SCAR_ND_MAX_D0, nd_d0_hint);
        return -1;
    }
    if (o->has_spectral_rank && (uint64_t)o->spectral_rank > o->nd_shape[0]) {
        fprintf(stderr, "Error: '--spectral-rank' (%u) exceeds leading axis shape[0] (%llu)\n",
                o->spectral_rank, (unsigned long long)o->nd_shape[0]);
        return -1;
    }
    return 0;
}

static int cmd_bench_file(int argc, char** argv) {
    if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
        print_usage(argv[0]);
        return 0;
    }
    if (argc < 3 || scar_cli_is_flag_or_help_arg(argv[2])) {
        fprintf(stderr, "Error: `bench-file` requires <in.fits|.nc|.npy|.bin>\n");
        return 1;
    }
    const char* in_path = argv[2];
    const char* out_path = NULL;
    const char* preview_png_path = NULL;
    int preview_flip_y = 0;
    int lossless = 0;
    uint32_t gather_iters = 4096u;
    ScarCliSciOpts o;
    cli_sci_opts_init(&o, 0); /* Paper 1 default scientific codec: D4_VQ4 */

    for (int i = 3; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) {
            print_usage(argv[0]);
            return 0;
        }
        int common_rc = cli_parse_common_sci_flag(argc, argv, &i, &o);
        if (common_rc < 0) return 1;
        if (common_rc > 0) continue;
        if (strcmp(argv[i], "--lossless") == 0) {
            lossless = 1;
        } else if (strcmp(argv[i], "--out") == 0) {
            if (scar_cli_parse_path_arg("Error:", "--out", argc, argv, &i, &out_path) != 0) {
                return 1;
            }
        } else if (strcmp(argv[i], "--preview-png") == 0) {
            if (scar_cli_parse_path_arg("Error:", "--preview-png", argc, argv, &i, &preview_png_path) != 0) {
                return 1;
            }
        } else if (strcmp(argv[i], "--preview-flip-y") == 0) {
            preview_flip_y = 1;
        } else if (strcmp(argv[i], "--gather-iters") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                return 1;
            }
            if (parse_u32_bounded("--gather-iters", argv[++i], 1u, 10000000u, &gather_iters) != 0) return 1;
        } else {
            fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    if (cli_validate_common_sci_pre(&o, 0) != 0) return 1;
    if (o.has_rel_err && o.rel_err == 0.0f) {
        fprintf(stderr, "Error: '--rel-err 0' is not valid in `bench-file` (use '--lossless' for 0-ULP exact mode)\n");
        return 1;
    }
    if (o.has_abs_tol && o.abs_tol == 0.0) {
        fprintf(stderr, "Error: '--abs-tol 0' is not valid in `bench-file` (use '--lossless' for 0-ULP exact mode)\n");
        return 1;
    }
    if (lossless && (o.has_rel_err || o.has_abs_tol || o.has_max_spikes)) {
        fprintf(stderr, "Error: '--lossless' cannot be combined with '--rel-err', '--abs-tol', or '--max-spikes'\n");
        return 1;
    }
    if (preview_flip_y && preview_png_path == NULL) {
        fprintf(stderr, "Error: '--preview-flip-y' requires '--preview-png <out.png>'\n");
        return 1;
    }
    {
        const char* out_names[2] = { "--out", "--preview-png" };
        const char* out_paths[2] = { out_path, preview_png_path };
        const char* in_names[1]  = { "input" };
        const char* in_paths[1]  = { in_path };
        if (scar_cli_check_path_aliasing("Error:", out_names, out_paths, 2u, in_names, in_paths, 1u) != 0) {
            return 1;
        }
    }

    ScarCliLoadedInput inp;
    if (cli_load_input_array(in_path, o.var_name, o.force_raw, &inp) != 0) {
        return 1;
    }

    if (cli_autoroute_scientific_shape(
            &inp, &o.has_rows, &o.has_cols, &o.rows, &o.cols, NULL,
            &o.has_nd, o.nd_shape, &o.nd_ndim, &o.nd_prod) != 0) {
        cli_loaded_input_free(&inp);
        return 1;
    }
    if (cli_validate_common_sci_post(&o, inp.numel, 0,
            "pass --rows <R> --cols <C> to benchmark as 2D SC2DSCAR v2") != 0) {
        cli_loaded_input_free(&inp);
        return 1;
    }
    if (!o.has_rows && !o.has_nd &&
        (o.has_abs_tol || o.has_max_spikes || o.has_scar_rank || preview_png_path != NULL)) {
        fprintf(stderr, "Error: '--abs-tol', '--max-spikes', '--scar-rank', and '--preview-png' require 2D/3D+ input (or --rows/--cols / --nd)\n");
        cli_loaded_input_free(&inp);
        return 1;
    }

    const uint32_t sci_codec = o.use_e8 ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
    size_t raw_bytes = 0u;
    if (scar_checked_mul_sz(inp.numel, sizeof(float), &raw_bytes) != 0) {
        fprintf(stderr, "Error: input element count overflows byte size\n");
        cli_loaded_input_free(&inp);
        return 1;
    }
    uint8_t* enc_buf = NULL;
    size_t enc_len = 0u;
    float* dec_buf = (float*)malloc(raw_bytes);
    if (!dec_buf) {
        fprintf(stderr, "Error: out of memory allocating %zu bytes\n", raw_bytes);
        cli_loaded_input_free(&inp);
        return 1;
    }

    double t_enc_s = 0.0;
    double t_dec_s = 0.0;
    double gather_us = -1.0;
    int gather_mode = 0; /* 0 = N/A (1D), 1 = 2D block64, 2 = 3D/4D strip */
    uint32_t strip_d0 = 0u;
    int rc = 1;
    const char* container_label = ".scar v6 (1D)";
    uint64_t eff_shape[SCAR_ND_MAX_DIMS];
    uint32_t eff_ndim = 1u;

    if (o.has_nd) {
        container_label = "SCARNDv1 (3D/N-D)";
        eff_ndim = o.nd_ndim;
        for (uint32_t d = 0u; d < o.nd_ndim; ++d) eff_shape[d] = o.nd_shape[d];
        uint32_t d0 = (uint32_t)o.nd_shape[0];
        uint32_t srank = o.has_spectral_rank
            ? o.spectral_rank
            : (lossless ? ((d0 <= 16u) ? d0 : 16u)
                        : ((d0 >= 4u) ? ((d0 / 2u < 16u) ? (d0 / 2u) : 16u) : d0));
        if (srank == 0u) srank = 1u;
        ScarNDConfig ncfg;
        scar_nd_default_config(&ncfg, srank, sci_codec);
        if (o.has_scar_rank) ncfg.spatial_cfg.max_scar_rank = o.scar_rank;
        ncfg.max_3d_spikes = o.has_max_spikes ? o.max_spikes : 0u;
        ncfg.spatial_cfg.max_point_spikes = o.has_max_spikes ? o.max_spikes : 0u;
        ncfg.spatial_cfg.max_rel_err = o.rel_err;
        ncfg.spatial_cfg.abs_tolerance = o.abs_tol;
        ncfg.spatial_cfg.exact_lossless = lossless ? 1 : 0;

        size_t cap = scar_nd_max_encoded_bytes(o.nd_shape, o.nd_ndim, &ncfg);
        enc_buf = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
        if (!enc_buf) {
            fprintf(stderr, "Error: failed sizing/allocating SCARNDv1 buffer\n");
            goto cleanup;
        }
        double t0 = scar_monotonic_seconds();
        enc_len = scar_nd_encode_to_buf(inp.data, o.nd_shape, o.nd_ndim, &ncfg, NULL, enc_buf, cap);
        t_enc_s = scar_monotonic_seconds() - t0;
        if (enc_len == 0u) {
            fprintf(stderr, "Error: SCARNDv1 encode failed\n");
            goto cleanup;
        }
        double t1 = scar_monotonic_seconds();
        size_t dec_n = scar_nd_decode_from_buf(enc_buf, enc_len, NULL, dec_buf, inp.numel, NULL, NULL);
        t_dec_s = scar_monotonic_seconds() - t1;
        if (dec_n != inp.numel) {
            fprintf(stderr, "Error: SCARNDv1 decode/CRC32 verification failed\n");
            goto cleanup;
        }

        ScarNDMmapView nv;
        if (scar_nd_bind_view(enc_buf, enc_len, 1, &nv) != 0) {
            fprintf(stderr, "Error: SCARNDv1 O(1) view bind failed\n");
            goto cleanup;
        }
        float* strip = (float*)malloc((size_t)nv.d0 * sizeof(float));
        if (!strip) {
            fprintf(stderr, "Error: out of memory allocating strip buffer\n");
            goto cleanup;
        }
        uint32_t last_y = 0u, last_x = 0u;
        double tg0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < gather_iters; ++it) {
            uint64_t h0 = scar_splitmix64(0x9E3779B97F4A7C15ULL + (uint64_t)it * 2ULL);
            uint64_t h1 = scar_splitmix64(0x9E3779B97F4A7C15ULL + (uint64_t)it * 2ULL + 1ULL);
            uint32_t y = (uint32_t)(h0 % (uint64_t)nv.d1);
            uint32_t x = (uint32_t)(h1 % (uint64_t)nv.d2_flat);
            if (scar_nd_decode_voxel_strip_o1(&nv, y, x, strip) != 0) {
                free(strip);
                fprintf(stderr, "Error: SCARNDv1 O(1) strip decode failed at (y=%u, x=%u)\n", y, x);
                goto cleanup;
            }
            last_y = y;
            last_x = x;
        }
        double tg_s = scar_monotonic_seconds() - tg0;
        size_t sp_stride = (size_t)nv.d1 * (size_t)nv.d2_flat;
        size_t xy_off = (size_t)last_y * (size_t)nv.d2_flat + (size_t)last_x;
        for (uint32_t t = 0u; t < nv.d0; ++t) {
            if (scar_ld_u32(&strip[t]) != scar_ld_u32(&dec_buf[(size_t)t * sp_stride + xy_off])) {
                free(strip);
                fprintf(stderr, "Error: SCARNDv1 O(1) strip mismatch vs full decode at t=%u (y=%u, x=%u)\n",
                        t, last_y, last_x);
                goto cleanup;
            }
        }
        free(strip);
        gather_us = (tg_s * 1e6) / (double)gather_iters;
        gather_mode = 2;
        strip_d0 = nv.d0;
    } else if (o.has_rows) {
        container_label = "SC2DSCAR v2 (2D)";
        eff_ndim = 2u;
        eff_shape[0] = (uint64_t)o.rows;
        eff_shape[1] = (uint64_t)o.cols;
        ScarSci2DConfig scfg;
        scar_sci2d_default_config(&scfg, sci_codec);
        if (o.has_scar_rank) scfg.max_scar_rank = o.scar_rank;
        scfg.max_point_spikes = o.has_max_spikes ? o.max_spikes : 0u;
        scfg.max_rel_err = o.rel_err;
        scfg.abs_tolerance = o.abs_tol;
        scfg.exact_lossless = lossless ? 1 : 0;

        size_t cap = scar_sci2d_max_encoded_bytes(o.rows, o.cols, &scfg);
        enc_buf = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
        if (!enc_buf) {
            fprintf(stderr, "Error: failed sizing/allocating SC2DSCAR v2 buffer\n");
            goto cleanup;
        }
        double t0 = scar_monotonic_seconds();
        enc_len = scar_sci2d_encode_to_buf(inp.data, o.rows, o.cols, &scfg, NULL, enc_buf, cap);
        t_enc_s = scar_monotonic_seconds() - t0;
        if (enc_len == 0u) {
            fprintf(stderr, "Error: SC2DSCAR v2 encode failed\n");
            goto cleanup;
        }
        double t1 = scar_monotonic_seconds();
        size_t dec_n = scar_sci2d_decode_from_buf(enc_buf, enc_len, NULL, dec_buf, inp.numel, NULL, NULL);
        t_dec_s = scar_monotonic_seconds() - t1;
        if (dec_n != inp.numel) {
            fprintf(stderr, "Error: SC2DSCAR v2 decode/CRC32 verification failed\n");
            goto cleanup;
        }

        ScarBlockViewV6 bv;
        if (scar_block_view_v6_bind(enc_buf, enc_len, 1, &bv) != 0) {
            fprintf(stderr, "Error: SC2DSCAR v2 O(1) ScarBlockViewV6 bind failed\n");
            goto cleanup;
        }
        float blk64[64];
        uint32_t last_r = 0u, last_cb = 0u;
        double tg0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < gather_iters; ++it) {
            uint64_t h0 = scar_splitmix64(0x9E3779B97F4A7C15ULL + (uint64_t)it * 2ULL);
            uint64_t h1 = scar_splitmix64(0x9E3779B97F4A7C15ULL + (uint64_t)it * 2ULL + 1ULL);
            uint32_t r = (uint32_t)(h0 % (uint64_t)bv.rows);
            uint32_t cb = (uint32_t)(h1 % (uint64_t)bv.blocks_per_row);
            if (scar_v6_read_2d_block_o1(&bv, r, cb, blk64) != 0) {
                fprintf(stderr, "Error: SC2DSCAR v2 O(1) gather failed at (row=%u, cb=%u)\n", r, cb);
                goto cleanup;
            }
            last_r = r;
            last_cb = cb;
        }
        double tg_s = scar_monotonic_seconds() - tg0;
        /* Verify tail-safe bitwise parity against full decode (including zero-padded tail on non-mult64 cols) */
        if (cli_verify_sci2d_blk64_parity(blk64, dec_buf, o.cols, last_r, last_cb, "O(1) gather") != 0) {
            goto cleanup;
        }
        /* Also explicitly verify the final partial edge block when cols % 64 != 0 */
        if ((o.cols & 63u) != 0u) {
            uint32_t edge_r = o.rows - 1u;
            uint32_t edge_cb = bv.blocks_per_row - 1u;
            if (scar_v6_read_2d_block_o1(&bv, edge_r, edge_cb, blk64) != 0) {
                fprintf(stderr, "Error: SC2DSCAR v2 edge-block O(1) gather failed\n");
                goto cleanup;
            }
            if (cli_verify_sci2d_blk64_parity(blk64, dec_buf, o.cols, edge_r, edge_cb, "edge-block") != 0) {
                goto cleanup;
            }
        }
        gather_us = (tg_s * 1e6) / (double)gather_iters;
        gather_mode = 1;
    } else {
        eff_ndim = 1u;
        eff_shape[0] = (uint64_t)inp.numel;
        float eff_rel = lossless ? 0.0f : ((o.has_rel_err && o.rel_err > 0.0f) ? o.rel_err : 1.0f);
        size_t cap = scar_v6_max_encoded_bytes(inp.numel);
        enc_buf = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
        if (!enc_buf) {
            fprintf(stderr, "Error: failed sizing/allocating .scar v6 buffer\n");
            goto cleanup;
        }
        double t0 = scar_monotonic_seconds();
        enc_len = scar_v6_encode_f32_to_buf(inp.data, inp.numel, o.use_e8, eff_rel, enc_buf, cap);
        t_enc_s = scar_monotonic_seconds() - t0;
        if (enc_len == 0u) {
            fprintf(stderr, "Error: .scar v6 1D encode failed\n");
            goto cleanup;
        }
        double t1 = scar_monotonic_seconds();
        size_t dec_n = scar_v6_decode_f32_from_buf(enc_buf, enc_len, dec_buf, inp.numel);
        t_dec_s = scar_monotonic_seconds() - t1;
        if (dec_n != inp.numel) {
            fprintf(stderr, "Error: .scar v6 1D decode/CRC32 verification failed\n");
            goto cleanup;
        }
    }

    ScarSciErrorMetrics m;
    if (scar_sci_eval_metrics_f32(inp.data, dec_buf, inp.numel, &m) != 0) {
        fprintf(stderr, "Error: failed computing reconstruction metrics\n");
        goto cleanup;
    }

    char shape_str[128];
    cli_format_shape_str(eff_shape, eff_ndim, shape_str, sizeof(shape_str));
    double ratio = (enc_len > 0u) ? ((double)raw_bytes / (double)enc_len) : 0.0;
    double bpp = (inp.numel > 0u) ? ((double)enc_len * 8.0 / (double)inp.numel) : 0.0;
    double enc_mbs = (t_enc_s > 0.0) ? (((double)raw_bytes / 1e6) / t_enc_s) : 0.0;
    double dec_mbs = (t_dec_s > 0.0) ? (((double)raw_bytes / 1e6) / t_dec_s) : 0.0;

    printf("=== ScarCodec bench-file ===\n");
    printf("Input       : %s (%s)\n", in_path, inp.detail);
    printf("Shape       : [%s] (%zu float32 elements, %zu B raw)\n", shape_str, inp.numel, raw_bytes);
    printf("Container   : %s | Codec: %s | Mode: %s\n",
           container_label,
           o.use_e8 ? "GOSSET_E8" : "D4_VQ4",
           lossless ? "0-ULP lossless"
                    : (o.has_abs_tol && o.abs_tol > 0.0 ? "strict L_inf abs-tol"
                                                        : (o.has_rel_err && o.rel_err > 0.0f ? "bounded rel-err" : "lossy scientific")));
    printf("Compression : %zu B -> %zu B (%.2fx, %.3f bpp) | CRC32: OK\n", raw_bytes, enc_len, ratio, bpp);
    printf("Throughput  : encode %.2f ms (%.1f MB/s) | decode %.2f ms (%.1f MB/s)\n",
           t_enc_s * 1e3, enc_mbs, t_dec_s * 1e3, dec_mbs);
    if (m.finite_count == 0u) {
        printf("Accuracy    : N/A (0 finite elements; %zu NaN, %zu Inf)\n", m.orig_nan_count, m.orig_inf_count);
    } else if (m.spurious_nan_count > 0u) {
        printf("Accuracy    : FAIL (%zu spurious non-finite values on finite input)\n", m.spurious_nan_count);
    } else {
        printf("Accuracy    : Finite RMSE=%.6g | Rel-RMSE=%.6g | MaxAbs=%.6g | SNR=",
               m.finite_rmse, m.rel_rmse, m.max_abs_err);
        if (scar_isfinite_f64(m.snr_db)) {
            printf("%.2f dB", m.snr_db);
        } else if (m.snr_db > 0.0) {
            printf("inf dB (exact)");
        } else {
            printf("-inf dB");
        }
        printf(" | Range=[%.6g, %.6g]\n", m.finite_min, m.finite_max);
    }
    printf("Masks       : NaNs preserved=%zu/%zu (spurious=%zu) | Zeros exact=%zu/%zu (max_zero_bleed=%.6g)\n",
           m.nan_preserved, m.orig_nan_count, m.spurious_nan_count,
           m.exact_zero_preserved, m.orig_zero_count, m.max_zero_bleed);
    if (lossless) {
        printf("Bitwise 0ULP: %zu / %zu mismatches\n", m.bitwise_mismatches, m.numel);
    }
    if (gather_mode == 1) {
        printf("O(1) Access : %.3f us/blk (64-float ScarBlockViewV6, %u random gathers, parity=OK)\n",
               gather_us, gather_iters);
    } else if (gather_mode == 2) {
        printf("O(1) Access : %.3f us/strip (%u-channel SCARNDv1 voxel strip, %u random reads, parity=OK)\n",
               gather_us, strip_d0, gather_iters);
    } else {
        printf("O(1) Access : N/A (1D .scar v6; pass --rows <R> --cols <C> for SC2DSCAR v2 O(1) gather)\n");
    }

    /* Fail closed BEFORE committing --out if any reconstruction verification gate failed */
    if (m.spurious_nan_count > 0u) {
        fprintf(stderr, "Error: reconstruction produced %zu spurious non-finite values\n", m.spurious_nan_count);
        goto cleanup;
    }
    if (lossless && m.bitwise_mismatches > 0u) {
        fprintf(stderr, "Error: --lossless failed 0-ULP check (%zu mismatches)\n", m.bitwise_mismatches);
        goto cleanup;
    }
    if (out_path != NULL) {
        if (write_bytes_to_file(out_path, enc_buf, enc_len) != 0) {
            fprintf(stderr, "Error: failed writing compressed output '%s'\n", out_path);
            goto cleanup;
        }
        printf("Saved       : %s (%zu B)\n", out_path, enc_len);
    }
    if (preview_png_path != NULL) {
        const float* pv_orig = inp.data;
        const float* pv_rec = dec_buf;
        uint32_t pv_rows = 0u, pv_cols = 0u;
        size_t pv_plane_idx = 0u, pv_total_planes = 1u;
        if (o.has_nd) {
            if (eff_ndim < 3u) {
                fprintf(stderr, "Error: invalid N-D shape for PNG preview\n");
                goto cleanup;
            }
            uint64_t h_dim = eff_shape[eff_ndim - 2u];
            uint64_t w_dim = eff_shape[eff_ndim - 1u];
            if (h_dim == 0ULL || h_dim > (uint64_t)UINT32_MAX ||
                w_dim == 0ULL || w_dim > (uint64_t)UINT32_MAX) {
                fprintf(stderr, "Error: 3D/N-D spatial dimensions exceed PNG preview limits\n");
                goto cleanup;
            }
            for (uint32_t d = 0u; d + 2u < eff_ndim; ++d) {
                size_t dim_sz = (size_t)eff_shape[d];
                size_t prod = 0u;
                if (eff_shape[d] == 0ULL || (uint64_t)dim_sz != eff_shape[d] ||
                    scar_checked_mul_sz(pv_total_planes, dim_sz, &pv_total_planes) != 0 ||
                    scar_checked_mul_sz(pv_plane_idx, dim_sz, &prod) != 0 ||
                    scar_checked_add_sz(prod, dim_sz / 2u, &pv_plane_idx) != 0) {
                    fprintf(stderr, "Error: 3D/N-D leading dimensions exceed PNG preview limits\n");
                    goto cleanup;
                }
            }
            pv_rows = (uint32_t)h_dim;
            pv_cols = (uint32_t)w_dim;
            size_t sp_stride = 0u, slice_off = 0u;
            if (scar_checked_mul_sz((size_t)pv_rows, (size_t)pv_cols, &sp_stride) != 0 ||
                scar_checked_mul_sz(pv_plane_idx, sp_stride, &slice_off) != 0 ||
                !scar_range_in_bounds_u64((uint64_t)slice_off, (uint64_t)sp_stride, (uint64_t)inp.numel)) {
                fprintf(stderr, "Error: 3D/N-D slice offset out of bounds for PNG preview\n");
                goto cleanup;
            }
            pv_orig = inp.data + slice_off;
            pv_rec = dec_buf + slice_off;
        } else {
            pv_rows = o.rows;
            pv_cols = o.cols;
        }
        int eff_flip_y = (inp.origin_lower ? 1 : 0) ^ (preview_flip_y ? 1 : 0);
        if (scar_io_write_comparison_png_ex_f32(preview_png_path, pv_orig, pv_rec, pv_rows, pv_cols, 512u, eff_flip_y) != 0) {
            fprintf(stderr, "Error: failed writing PNG preview '%s'\n", preview_png_path);
            goto cleanup;
        }
        const char* orig_lbl = eff_flip_y ? "origin=lower" : "origin=upper";
        if (o.has_nd) {
            printf("Preview PNG : %s (slice %zu/%zu [%ux%u] | [Original | Reconstructed | |Error|], asinh, %s)\n",
                   preview_png_path, pv_plane_idx, pv_total_planes, pv_rows, pv_cols, orig_lbl);
        } else {
            printf("Preview PNG : %s ([%ux%u] | [Original | Reconstructed | |Error|], asinh, %s)\n",
                   preview_png_path, pv_rows, pv_cols, orig_lbl);
        }
    }
    rc = 0;

cleanup:
    free(enc_buf);
    free(dec_buf);
    cli_loaded_input_free(&inp);
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 2 || scar_cli_is_help_arg(argv[1])) {
        print_usage(argv[0]);
        return (argc < 2) ? 1 : 0;
    }

    const char* cmd = argv[1];

    if (strcmp(cmd, "info") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc != 3 || scar_cli_is_flag_or_help_arg(argv[2])) {
            fprintf(stderr, "Error: `info` requires <container_file>\n");
            return 1;
        }
        return cmd_info(argv[2]);
    }

    if (strcmp(cmd, "bench-file") == 0) {
        return cmd_bench_file(argc, argv);
    }

    if (strcmp(cmd, "compress") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || scar_cli_is_flag_or_help_arg(argv[2]) || scar_cli_is_flag_or_help_arg(argv[3])) {
            fprintf(stderr, "Error: `compress` requires <in.bin|.fits|.nc|.npy> <out.scar>\n");
            return 1;
        }
        const char* in_path = argv[2];
        const char* out_path = argv[3];
        int is_sci2d = 0, is_zarr = 0;
        ScarCliSciOpts o;
        cli_sci_opts_init(&o, 1);
        for (int i = 4; i < argc; ++i) {
            if (scar_cli_is_help_arg(argv[i])) {
                print_usage(argv[0]);
                return 0;
            }
            int common_rc = cli_parse_common_sci_flag(argc, argv, &i, &o);
            if (common_rc < 0) return 1;
            if (common_rc > 0) continue;
            if (strcmp(argv[i], "--sci2d") == 0 || strcmp(argv[i], "--o1-gather") == 0) {
                is_sci2d = 1;
            } else if (strcmp(argv[i], "--zarr") == 0) {
                is_zarr = 1;
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        /* Pre-load syntax & mutual-exclusion checks + Law-10 anti-aliasing BEFORE opening any file */
        if (cli_validate_common_sci_pre(&o, is_sci2d) != 0) return 1;
        if (o.has_max_spikes && is_zarr) {
            fprintf(stderr, "Error: '--max-spikes' cannot be combined with '--zarr'\n");
            return 1;
        }
        if (o.has_spectral_rank && is_zarr) {
            fprintf(stderr, "Error: '--spectral-rank' cannot be combined with '--zarr'\n");
            return 1;
        }
        if (scar_paths_may_alias(in_path, out_path)) {
            fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                    in_path, out_path);
            return 1;
        }

        ScarCliLoadedInput inp;
        if (cli_load_input_array(in_path, o.var_name, o.force_raw, &inp) != 0) {
            return 1;
        }

        /* Auto-route self-describing FITS / NetCDF-3 / .npy shapes when user did not pass explicit shape */
        if (cli_autoroute_scientific_shape(
                &inp, &o.has_rows, &o.has_cols, &o.rows, &o.cols, &is_sci2d,
                &o.has_nd, o.nd_shape, &o.nd_ndim, &o.nd_prod) != 0) {
            cli_loaded_input_free(&inp);
            return 1;
        }

        /* Post-load shape & mode validation (preserves 100% raw .bin fail-closed behavior) */
        if (is_sci2d && !o.has_rows) {
            fprintf(stderr, "Error: '--sci2d'/'--o1-gather' requires both '--rows' and '--cols'\n");
            cli_loaded_input_free(&inp);
            return 1;
        }
        if (o.has_scar_rank && !o.has_rows && !o.has_nd) {
            fprintf(stderr, "Error: '--scar-rank' requires '--rows'/'--cols' or '--nd'\n");
            cli_loaded_input_free(&inp);
            return 1;
        }
        if (o.has_abs_tol && !is_sci2d && !o.has_nd && !is_zarr) {
            fprintf(stderr, "Error: '--abs-tol' requires '--sci2d', '--nd', or '--zarr'\n");
            cli_loaded_input_free(&inp);
            return 1;
        }
        if (o.has_max_spikes && !is_sci2d && !o.has_nd) {
            fprintf(stderr, "Error: '--max-spikes' requires '--sci2d' or '--nd'\n");
            cli_loaded_input_free(&inp);
            return 1;
        }
        size_t numel = inp.numel;
        if (cli_validate_common_sci_post(&o, numel, is_zarr,
                "use '--zarr' or explicit '--rows <R> --cols <C>'") != 0) {
            cli_loaded_input_free(&inp);
            return 1;
        }
        int rc = 0;
        const uint32_t sci_codec = o.use_e8 ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
        if (is_zarr) {
            if (o.has_nd || is_sci2d || (o.has_abs_tol && o.abs_tol > 0.0)) {
                uint64_t zshape[SCAR_ND_MAX_DIMS];
                uint32_t zndim = 1u;
                if (o.has_nd) {
                    memcpy(zshape, o.nd_shape, (size_t)o.nd_ndim * sizeof(uint64_t));
                    zndim = o.nd_ndim;
                } else if (o.has_rows) {
                    zshape[0] = (uint64_t)o.rows;
                    zshape[1] = (uint64_t)o.cols;
                    zndim = 2u;
                } else {
                    zshape[0] = (uint64_t)numel;
                    zndim = 1u;
                }
                ScarStrideView sv;
                ScarSci2DConfig scfg;
                scar_sci2d_default_config(&scfg, sci_codec);
                if (o.has_scar_rank) scfg.max_scar_rank = o.scar_rank;
                scfg.max_rel_err = o.rel_err;
                scfg.abs_tolerance = o.abs_tol;
                int exact_lossless = ((!o.has_abs_tol || o.abs_tol == 0.0) && o.rel_err == 0.0f) ? 1 : 0;
                if (scar_stride_view_init_contiguous(&sv, (void*)(uintptr_t)inp.data, zshape, zndim, SCAR_ZARR_DTYPE_F32, 0) != 0) {
                    rc = -1;
                } else {
                    size_t cap = scar_zarr3_nd_max_encoded_bytes(&sv, &scfg);
                    uint8_t* out_b = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
                    size_t nw = (out_b != NULL)
                        ? scar_zarr3_nd_encode_strided(&sv, &scfg, exact_lossless, NULL, out_b, cap)
                        : 0u;
                    rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
                    free(out_b);
                }
            } else if (o.has_rows) {
                size_t cap = scar_v6_max_encoded_2d_bytes(o.rows, o.cols, o.scar_rank);
                if (cap == 0u || scar_checked_add_sz(cap, 64u, &cap) != 0) {
                    rc = -1;
                } else {
                    uint8_t* out_b = (uint8_t*)malloc(cap);
                    size_t nw = (out_b != NULL)
                        ? scar_zarr3_encode_2d_f32(inp.data, o.rows, o.cols, o.use_e8, o.scar_rank, o.rel_err, out_b, cap)
                        : 0u;
                    rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
                    free(out_b);
                }
            } else {
                size_t cap = scar_v6_max_encoded_bytes(numel);
                if (cap == 0u || scar_checked_add_sz(cap, 64u, &cap) != 0) {
                    rc = -1;
                } else {
                    uint8_t* out_b = (uint8_t*)malloc(cap);
                    size_t nw = (out_b != NULL)
                        ? scar_zarr3_encode_f32(inp.data, numel, o.use_e8, o.rel_err, out_b, cap)
                        : 0u;
                    rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
                    free(out_b);
                }
            }
        } else if (o.has_nd) {
            uint32_t srank = o.has_spectral_rank
                ? o.spectral_rank
                : ((o.nd_shape[0] <= 16ULL) ? (uint32_t)o.nd_shape[0] : 16u);
            ScarNDConfig ncfg;
            scar_nd_default_config(&ncfg, srank, sci_codec);
            if (o.has_scar_rank) ncfg.spatial_cfg.max_scar_rank = o.scar_rank;
            if (o.has_max_spikes) {
                ncfg.max_3d_spikes = o.max_spikes;
                ncfg.spatial_cfg.max_point_spikes = o.max_spikes;
            }
            ncfg.spatial_cfg.max_rel_err = o.rel_err;
            ncfg.spatial_cfg.abs_tolerance = o.abs_tol;
            ncfg.spatial_cfg.exact_lossless =
                ((!o.has_abs_tol || o.abs_tol == 0.0) && o.rel_err == 0.0f && !o.has_max_spikes) ? 1 : 0;
            size_t cap = scar_nd_max_encoded_bytes(o.nd_shape, o.nd_ndim, &ncfg);
            uint8_t* out_b = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
            size_t nw = (out_b != NULL)
                ? scar_nd_encode_to_buf(inp.data, o.nd_shape, o.nd_ndim, &ncfg, NULL, out_b, cap)
                : 0u;
            rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
            free(out_b);
        } else if (is_sci2d) {
            ScarSci2DConfig scfg;
            scar_sci2d_default_config(&scfg, sci_codec);
            if (o.has_scar_rank) scfg.max_scar_rank = o.scar_rank;
            if (o.has_max_spikes) scfg.max_point_spikes = o.max_spikes;
            scfg.max_rel_err = o.rel_err;
            scfg.abs_tolerance = o.abs_tol;
            scfg.exact_lossless =
                ((!o.has_abs_tol || o.abs_tol == 0.0) && o.rel_err == 0.0f && !o.has_max_spikes) ? 1 : 0;
            size_t cap = scar_sci2d_max_encoded_bytes(o.rows, o.cols, &scfg);
            uint8_t* out_b = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
            size_t nw = (out_b != NULL)
                ? scar_sci2d_encode_to_buf(inp.data, o.rows, o.cols, &scfg, NULL, out_b, cap)
                : 0u;
            rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
            free(out_b);
        } else if (o.has_rows) {
            rc = scar_v6_write_2d_file(out_path, inp.data, o.rows, o.cols, o.use_e8, o.scar_rank, o.rel_err);
        } else {
            rc = scar_v6_write_file(out_path, inp.data, numel, o.use_e8, o.rel_err);
        }
        cli_loaded_input_free(&inp);
        if (rc != 0) {
            fprintf(stderr, "Error: failed writing '%s'\n", out_path);
            return 1;
        }
        return cmd_info(out_path);
    }

    if (strcmp(cmd, "decompress") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc != 4 || scar_cli_is_flag_or_help_arg(argv[2]) || scar_cli_is_flag_or_help_arg(argv[3])) {
            fprintf(stderr, "Error: `decompress` requires <in.scar|.scarnd|.szr6> <out_f32.bin>\n");
            return 1;
        }
        if (scar_paths_may_alias(argv[2], argv[3])) {
            fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                    argv[2], argv[3]);
            return 1;
        }
        ScarMmapView mv = SCAR_MMAP_VIEW_INIT;
        if (scar_mmap_open(argv[2], 0, &mv) != 0 || mv.byte_len < 32u) {
            scar_mmap_close(&mv);
            fprintf(stderr, "Error: failed opening container '%s'\n", argv[2]);
            return 1;
        }
        const uint8_t* p = (const uint8_t*)mv.base_ptr;
        size_t len = mv.byte_len;
        float* data = NULL;
        size_t numel = 0u;
        int dec_ok = 0;

        size_t out_bytes = 0u;
        if (len >= 64u && memcmp(p, "SCARv6\0\0", 8u) == 0) {
            numel = scar_v6_decode_f32_from_buf(p, len, NULL, 0u);
            if (numel > 0u && scar_checked_mul_sz(numel, sizeof(float), &out_bytes) == 0) {
                data = (float*)malloc(out_bytes);
                if (data != NULL && scar_v6_decode_f32_from_buf(p, len, data, numel) == numel) {
                    dec_ok = 1;
                }
            }
        } else if (len >= 64u && memcmp(p, "SCARNDv1", 8u) == 0) {
            numel = scar_nd_decode_from_buf(p, len, NULL, NULL, 0u, NULL, NULL);
            if (numel > 0u && scar_checked_mul_sz(numel, sizeof(float), &out_bytes) == 0) {
                data = (float*)malloc(out_bytes);
                if (data != NULL && scar_nd_decode_from_buf(p, len, NULL, data, numel, NULL, NULL) == numel) {
                    dec_ok = 1;
                }
            }
        } else if (len > 32u && memcmp(p, "SZR6", 4u) == 0) {
            numel = scar_zarr3_decode_f32(p, len, NULL, 0u);
            if (numel > 0u && scar_checked_mul_sz(numel, sizeof(float), &out_bytes) == 0) {
                data = (float*)malloc(out_bytes);
                if (data != NULL && scar_zarr3_decode_f32(p, len, data, numel) == numel) {
                    dec_ok = 1;
                }
            }
        }
        scar_mmap_close(&mv);
        if (!dec_ok || data == NULL || numel == 0u) {
            free(data);
            fprintf(stderr, "Error: failed decoding '%s'\n", argv[2]);
            return 1;
        }
        int rc = write_bytes_to_file(argv[3], (const uint8_t*)data, out_bytes);
        free(data);
        if (rc == 0) {
            printf("Decompressed %zu float32 elements -> '%s'\n", numel, argv[3]);
        }
        return (rc == 0) ? 0 : 1;
    }

    if (strcmp(cmd, "gather") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || scar_cli_is_flag_or_help_arg(argv[2]) || scar_cli_is_flag_or_help_arg(argv[3])) {
            fprintf(stderr, "Error: `gather` requires <in_sci2d.scar> <out_blk64.bin> --row <R> --col-block <CB>\n");
            return 1;
        }
        const char* in_path = argv[2];
        const char* out_path = argv[3];
        uint32_t row_idx = 0u, col_block_idx = 0u;
        int has_row = 0, has_cb = 0;
        for (int i = 4; i < argc; ++i) {
            if (scar_cli_is_help_arg(argv[i])) {
                print_usage(argv[0]);
                return 0;
            } else if (strcmp(argv[i], "--row") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--row", argv[++i], 0u, 0x7FFFFFFFu, &row_idx) != 0) {
                    return 1;
                }
                has_row = 1;
            } else if (strcmp(argv[i], "--col-block") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--col-block", argv[++i], 0u, 0x7FFFFFFFu, &col_block_idx) != 0) {
                    return 1;
                }
                has_cb = 1;
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        if (!has_row || !has_cb) {
            fprintf(stderr, "Error: `gather` requires both '--row' and '--col-block'\n");
            return 1;
        }
        if (scar_paths_may_alias(in_path, out_path)) {
            fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                    in_path, out_path);
            return 1;
        }
        ScarMmapView mv = SCAR_MMAP_VIEW_INIT;
        if (scar_mmap_open(in_path, 0, &mv) != 0 || mv.byte_len < 64u) {
            scar_mmap_close(&mv);
            fprintf(stderr, "Error: failed opening container '%s'\n", in_path);
            return 1;
        }
        ScarBlockViewV6 bv;
        if (scar_block_view_v6_bind_mmap(&mv, 1, &bv) != 0) {
            scar_mmap_close(&mv);
            fprintf(stderr, "Error: '%s' is not a valid SC2DSCAR v2 container (compress with '--rows <R> --cols <C> --sci2d' for O(1) gather)\n",
                    in_path);
            return 1;
        }
        if (row_idx >= bv.rows || col_block_idx >= bv.blocks_per_row) {
            fprintf(stderr, "Error: gather coordinates (row=%u, col_block=%u) out of bounds for (%u rows, %u col_blocks)\n",
                    row_idx, col_block_idx, bv.rows, bv.blocks_per_row);
            scar_mmap_close(&mv);
            return 1;
        }
        float blk64[64];
        if (scar_v6_read_2d_block_o1(&bv, row_idx, col_block_idx, blk64) != 0) {
            fprintf(stderr, "Error: failed reading O(1) 64-float block from '%s'\n", in_path);
            scar_mmap_close(&mv);
            return 1;
        }
        uint32_t valid_cols = bv.cols;
        scar_mmap_close(&mv);
        if (write_bytes_to_file(out_path, (const uint8_t*)blk64, sizeof(blk64)) != 0) {
            fprintf(stderr, "Error: failed writing 64-float block to '%s'\n", out_path);
            return 1;
        }
        printf("Gathered O(1) 64-float block (row=%u, col_block=%u, cols=%u) -> '%s'\n",
               row_idx, col_block_idx, valid_cols, out_path);
        return 0;
    }

    if (strcmp(cmd, "build-v9") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 3 || scar_cli_is_flag_or_help_arg(argv[2])) {
            fprintf(stderr, "Error: `build-v9` requires <out.sfield.scar>\n");
            return 1;
        }
        const char* out_path = argv[2];
        uint32_t dim = 128u;
        uint32_t cycles = 2u;
        uint32_t scar_rank = 0u;
        int      has_scar_rank = 0;
        for (int i = 3; i < argc; ++i) {
            if (scar_cli_is_help_arg(argv[i])) {
                print_usage(argv[0]);
                return 0;
            } else if (strcmp(argv[i], "--dim") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (scar_cli_parse_u32_mult64("Error:", "--dim", argv[++i], 0, &dim) != 0) {
                    return 1;
                }
            } else if (strcmp(argv[i], "--cycles") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--cycles", argv[++i], 1u, SCAR_MAX_MACRO_CYCLES, &cycles) != 0) {
                    return 1;
                }
            } else if (strcmp(argv[i], "--scar-rank") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--scar-rank", argv[++i], 1u, 65535u, &scar_rank) != 0) {
                    return 1;
                }
                has_scar_rank = 1;
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        ScarEngineConfig cfg;
        scar_default_config(&cfg, dim);
        cfg.num_cycles = cycles;
        if (has_scar_rank) {
            cfg.scar_rank = scar_rank;
        }
        if (cfg.scar_rank == 0u) {
            fprintf(stderr, "Error: '--scar-rank' must be >= 1 for .sfield.scar v9\n");
            return 1;
        }
        const char* seed_txt = "Sovereign ScarField v9 Gosset E8 + SCache O(1) + Symplectic Cayley-Woodbury.\n";
        if (scar_build_crystal_model_v9(out_path, &cfg, (const uint8_t*)seed_txt, strlen(seed_txt)) != 0) {
            fprintf(stderr, "Error: failed building model '%s'\n", out_path);
            return 1;
        }
        return cmd_info(out_path);
    }

    if (strcmp(cmd, "pack-shard") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || scar_cli_is_flag_or_help_arg(argv[2]) || scar_cli_is_flag_or_help_arg(argv[3])) {
            fprintf(stderr, "Error: `pack-shard` requires <in_utf8.txt> <out.scarshard>\n");
            return 1;
        }
        uint32_t seq_len = 4096u;
        for (int i = 4; i < argc; ++i) {
            if (scar_cli_is_help_arg(argv[i])) {
                print_usage(argv[0]);
                return 0;
            } else if (strcmp(argv[i], "--seq-len") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--seq-len", argv[++i], 1u, 1073741824u, &seq_len) != 0) {
                    return 1;
                }
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        if (scar_paths_may_alias(argv[2], argv[3])) {
            fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                    argv[2], argv[3]);
            return 1;
        }
        ScarMmapView mv = SCAR_MMAP_VIEW_INIT;
        if (scar_mmap_open(argv[2], 0, &mv) != 0) {
            scar_mmap_close(&mv);
            fprintf(stderr, "Error: failed opening '%s'\n", argv[2]);
            return 1;
        }
        int rc = scar_shard_pack_utf8(argv[3], (const uint8_t*)mv.base_ptr, mv.byte_len, seq_len);
        scar_mmap_close(&mv);
        return (rc == 0) ? cmd_info(argv[3]) : 1;
    }

    if (strcmp(cmd, "infer") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || scar_cli_is_flag_or_help_arg(argv[2])) {
            fprintf(stderr, "Error: `infer` requires <model.sfield.scar> <prompt_utf8>\n");
            return 1;
        }
        const char* sfield_path = argv[2];
        const char* prompt = argv[3];
        const char* uscar_path = NULL;
        for (int i = 4; i < argc; ++i) {
            if (scar_cli_is_help_arg(argv[i])) {
                print_usage(argv[0]);
                return 0;
            } else if (strcmp(argv[i], "--uscar") == 0) {
                if (scar_cli_parse_path_arg("Error:", "--uscar", argc, argv, &i, &uscar_path) != 0) {
                    return 1;
                }
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        ScarCpuEngine* eng = NULL;
        if (scar_cpu_engine_load_mmap(sfield_path, uscar_path, &eng) != 0) {
            fprintf(stderr, "Error: failed loading engine '%s'\n", sfield_path);
            return 1;
        }
        ScarEngineConfig eng_cfg;
        if (scar_cpu_engine_get_config(eng, &eng_cfg) != 0 || eng_cfg.vocab_size == 0u) {
            scar_cpu_engine_free(eng);
            fprintf(stderr, "Error: failed reading config from loaded engine '%s'\n", sfield_path);
            return 1;
        }
        uint32_t vocab_size = eng_cfg.vocab_size;
        ScarBusStateO1 st;
        memset(&st, 0, sizeof(st));
        if (scar_cpu_bus_state_init(eng, 1u, &st) != 0) {
            scar_cpu_engine_free(eng);
            return 1;
        }
        uint32_t T = (uint32_t)strlen(prompt);
        if (T == 0u) T = 1u;
        size_t vec_bytes = 0u;
        if (scar_checked_mul3_sz((size_t)T, (size_t)vocab_size, sizeof(float), &vec_bytes) != 0) {
            scar_cpu_bus_state_free(&st);
            scar_cpu_engine_free(eng);
            return 1;
        }
        float* logits = (float*)malloc(vec_bytes);
        float* probs  = (float*)malloc(vec_bytes);
        uint8_t* acts = (uint8_t*)malloc((size_t)T);
        if (!logits || !probs || !acts) {
            free(logits); free(probs); free(acts);
            scar_cpu_bus_state_free(&st);
            scar_cpu_engine_free(eng);
            return 1;
        }
        uint32_t n_pulses = 0u;
        int rc = scar_cpu_forward_sequence(
            eng, &st, (const uint8_t*)prompt, 1u, T, logits, probs, acts, &n_pulses
        );
        if (rc == 0) {
            printf("Forward OK | T=%u bytes -> T_pulsos=%u | SCache O(1)=%zu B | last_action=0x%02X\n",
                   T, n_pulses, st.total_allocated_bytes, (unsigned)acts[T - 1u]);
        }
        free(logits); free(probs); free(acts);
        scar_cpu_bus_state_free(&st);
        scar_cpu_engine_free(eng);
        return (rc == 0) ? 0 : 1;
    }

    if (strcmp(cmd, "point3d") == 0) {
        if (argc == 3 && scar_cli_is_help_arg(argv[2])) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || scar_cli_is_flag_or_help_arg(argv[2]) || scar_cli_is_flag_or_help_arg(argv[3])) {
            fprintf(stderr, "Error: `point3d` requires <model.sfield.scar> <out_xyz.bin>\n");
            return 1;
        }
        const char* sfield_path = argv[2];
        const char* out_xyz_path = argv[3];
        uint32_t n_pts = 256u;
        uint32_t n_steps = 8u;
        for (int i = 4; i < argc; ++i) {
            if (scar_cli_is_help_arg(argv[i])) {
                print_usage(argv[0]);
                return 0;
            } else if (strcmp(argv[i], "--points") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--points", argv[++i], 1u, 16777216u, &n_pts) != 0) {
                    return 1;
                }
            } else if (strcmp(argv[i], "--steps") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--steps", argv[++i], 1u, 4096u, &n_steps) != 0) {
                    return 1;
                }
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        if (scar_paths_may_alias(sfield_path, out_xyz_path)) {
            fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                    sfield_path, out_xyz_path);
            return 1;
        }
        ScarCpuEngine* eng = NULL;
        if (scar_cpu_engine_load_mmap(sfield_path, NULL, &eng) != 0) return 1;
        ScarEngineConfig eng_cfg;
        if (scar_cpu_engine_get_config(eng, &eng_cfg) != 0 || eng_cfg.d_world == 0u || n_pts == 0u) {
            scar_cpu_engine_free(eng);
            return 1;
        }
        size_t zw_bytes = 0u, xyz_bytes = 0u;
        if (scar_checked_mul_sz((size_t)eng_cfg.d_world, sizeof(float), &zw_bytes) != 0 ||
            scar_checked_mul3_sz((size_t)n_pts, 3u, sizeof(float), &xyz_bytes) != 0) {
            scar_cpu_engine_free(eng);
            return 1;
        }
        float* zw = (float*)malloc(zw_bytes);
        float* xyz = (float*)malloc(xyz_bytes);
        if (!zw || !xyz) {
            free(zw);
            free(xyz);
            scar_cpu_engine_free(eng);
            return 1;
        }
        scar_build_harmonic_unit_frame_f32(zw, 1, (int)eng_cfg.d_world, 777ULL);
        int rc = scar_cpu_point_flow_3d_infer(eng, zw, n_pts, n_steps, xyz);
        if (rc == 0) {
            rc = write_bytes_to_file(out_xyz_path, (const uint8_t*)xyz, xyz_bytes);
            if (rc == 0) {
                printf("PointScarFlow 3D OK | points=%u steps=%u -> '%s'\n", n_pts, n_steps, out_xyz_path);
            }
        }
        free(zw);
        free(xyz);
        scar_cpu_engine_free(eng);
        return (rc == 0) ? 0 : 1;
    }

    print_usage(argv[0]);
    return 1;
}
