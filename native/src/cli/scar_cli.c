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
#include "scar_scientific_codec.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void print_usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s compress   <in_f32.bin> <out> [--e8|--vq4|--codec e8|d4] [--rel-err|--max-rel-err <tol>] [--abs-tol <f64>]\n", prog);
    printf("                [--rows <R> --cols <C> [--scar-rank <0..64>] [--sci2d|--o1-gather] [--max-spikes <N>]]\n");
    printf("                [--nd <D0,D1,D2,...> [--max-spikes <N>]] [--zarr]\n");
    printf("                (Default without --rel-err/--abs-tol/--max-spikes: 0-ULP exact lossless across 1D/2D/ND/Zarr;\n");
    printf("                 use --sci2d for SC2DSCAR v2 O(1) block gather vs bare --rows/--cols for SC2DSCAR v3.)\n");
    printf("  %s decompress <in.scar|.scarnd|.szr6> <out_f32.bin>\n", prog);
    printf("  %s gather     <in_sci2d.scar> <out_blk64.bin> --row <R> --col-block <CB>\n", prog);
    printf("  %s build-v9   <out.sfield.scar> [--dim <D>] [--cycles <M>] [--scar-rank <R>]\n", prog);
    printf("  %s pack-shard <in_utf8.txt> <out.scarshard> [--seq-len <L>]\n", prog);
    printf("  %s infer      <model.sfield.scar> <prompt_utf8> [--uscar <store.uscar>]\n", prog);
    printf("  %s point3d    <model.sfield.scar> <out_xyz.bin> [--points <N>] [--steps <S>]\n", prog);
    printf("  %s info       <container_file>\n", prog);
}

static int cmd_info(const char* path) {
    ScarMmapView mv;
    memset(&mv, 0, sizeof(mv));
    mv.fd = -1;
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
        if ((h.flags & SCAR_V6_FLAG_2D_SCAR) != 0u && mv.byte_len >= 128u) {
            ScarV6Scar2DHeader h2d;
            memcpy(&h2d, p + 64u, sizeof(h2d));
            int is_raw2d = is_raw ||
                           (h2d.version2d == 2u && (h2d.reserved[0] & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u);
            const char* raw2d_tag = is_raw2d ? ", RAW_BYPASS" : "";
            printf("Container: .scar v%u (%s%s) | bytes=%zu | numel=%u | 2d=(v%u, %ux%u, rank=%u, gamma=%.4f) | blocks=%u | spikes=%u | crc=%s\n",
                   h.version, h.codec_mode ? "GOSSET_E8" : "D4_VQ4", raw2d_tag, mv.byte_len,
                   h.orig_numel, h2d.version2d, h2d.rows, h2d.cols, h2d.scar_rank, h2d.gamma_scar,
                   h.num_blocks, h.num_spikes, ok ? "OK" : "FAIL");
        } else {
            printf("Container: .scar v%u (%s%s) | bytes=%zu | numel=%u | blocks=%u | spikes=%u | crc=%s\n",
                   h.version, h.codec_mode ? "GOSSET_E8" : "D4_VQ4", raw_tag, mv.byte_len,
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
        uint16_t zver = 0u;
        memcpy(&zver, p + 4u, sizeof(uint16_t));
        if (memcmp(p + 4u, "<f4\0\0\0\0\0", 8u) == 0) {
            uint32_t ndim = 0u;
            memcpy(&ndim, p + 12u, sizeof(uint32_t));
            size_t z_numel = scar_zarr3_decode_f32(p, mv.byte_len, NULL, 0u);
            int ok = (z_numel > 0u);
            printf("Container: SZR6 v1 (<f4) | bytes=%zu | ndim=%u | numel=%zu | crc=%s\n",
                   mv.byte_len, ndim, z_numel, ok ? "OK" : "FAIL");
            rc = ok ? 0 : 2;
        } else if (mv.byte_len >= 64u && zver == 2u) {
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
    } else if (mv.byte_len >= 64u && memcmp(p, "SCARFDv9", 8u) == 0) {
        ScarFieldHeaderV9 h;
        memcpy(&h, p, sizeof(h));
        int ok = (scar_sfield_v9_verify_layout_bytes(p, mv.byte_len, 1) == 0);
        int is_lean = (h.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1 : 0;
        int has_3d  = (h.flags & SCAR_SFIELD_FLAG_HAS_3D) ? 1 : 0;
        int prop_so2 = (h.flags & SCAR_SFIELD_FLAG_PROPER_TIME_SO2) ? 1 : 0;
        printf("Container: .sfield.scar v%u | bytes=%zu | dims=(%u/%u/%u, k=%u) | cycles=%u | descs=%u | mos=%u | lean=%d | 3d=%d | prop_so2=%d | crc=%s\n",
               h.version, mv.byte_len, h.d_form, h.d_world, h.d_bus, h.d_key,
               h.num_cycles, h.num_descriptors, h.num_mos_experts, is_lean, has_3d, prop_so2, ok ? "OK" : "FAIL");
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

static int has_help_flag(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            return 1;
        }
    }
    return 0;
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

int main(int argc, char** argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        print_usage(argv[0]);
        return (argc < 2) ? 1 : 0;
    }

    const char* cmd = argv[1];

    if (strcmp(cmd, "info") == 0) {
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc != 3) {
            fprintf(stderr, "Error: `info` requires <container_file>\n");
            return 1;
        }
        return cmd_info(argv[2]);
    }

    if (strcmp(cmd, "compress") == 0) {
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || strncmp(argv[2], "--", 2) == 0 || strncmp(argv[3], "--", 2) == 0) {
            fprintf(stderr, "Error: `compress` requires <in_f32.bin> <out.scar>\n");
            return 1;
        }
        const char* in_path = argv[2];
        const char* out_path = argv[3];
        int use_e8 = 1;
        float rel_err = 0.0f;
        double abs_tol = 0.0;
        int has_rows = 0, has_cols = 0, has_scar_rank = 0;
        int has_abs_tol = 0, is_sci2d = 0, has_nd = 0, is_zarr = 0, has_max_spikes = 0;
        uint32_t rows = 0u, cols = 0u, scar_rank = 8u, max_spikes = 0u;
        uint64_t nd_shape[SCAR_ND_MAX_DIMS];
        uint32_t nd_ndim = 0u;
        uint64_t nd_prod = 0ULL;
        memset(nd_shape, 0, sizeof(nd_shape));
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--vq4") == 0) {
                use_e8 = 0;
            } else if (strcmp(argv[i], "--e8") == 0) {
                use_e8 = 1;
            } else if (strcmp(argv[i], "--codec") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                const char* cval = argv[++i];
                if (strcmp(cval, "e8") == 0) {
                    use_e8 = 1;
                } else if (strcmp(cval, "d4") == 0 || strcmp(cval, "vq4") == 0) {
                    use_e8 = 0;
                } else {
                    fprintf(stderr, "Error: '--codec' expects 'e8' or 'd4' (got '%s')\n", cval);
                    return 1;
                }
            } else if (strcmp(argv[i], "--rel-err") == 0 || strcmp(argv[i], "--max-rel-err") == 0) {
                const char* fl = argv[i];
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", fl);
                    return 1;
                }
                if (parse_f32_nonneg(fl, argv[++i], &rel_err) != 0) {
                    return 1;
                }
            } else if (strcmp(argv[i], "--abs-tol") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (scar_cli_parse_f64_nonneg("Error:", "--abs-tol", argv[++i], &abs_tol) != 0) {
                    return 1;
                }
                has_abs_tol = 1;
            } else if (strcmp(argv[i], "--sci2d") == 0 || strcmp(argv[i], "--o1-gather") == 0) {
                is_sci2d = 1;
            } else if (strcmp(argv[i], "--zarr") == 0) {
                is_zarr = 1;
            } else if (strcmp(argv[i], "--nd") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_nd_shape(argv[++i], nd_shape, &nd_ndim, &nd_prod) != 0) {
                    return 1;
                }
                has_nd = 1;
            } else if (strcmp(argv[i], "--rows") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--rows", argv[++i], 1u, 0x7FFFFFFFu, &rows) != 0) {
                    return 1;
                }
                has_rows = 1;
            } else if (strcmp(argv[i], "--cols") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--cols", argv[++i], 1u, 0x7FFFFFFFu, &cols) != 0) {
                    return 1;
                }
                has_cols = 1;
            } else if (strcmp(argv[i], "--scar-rank") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--scar-rank", argv[++i], 0u, 64u, &scar_rank) != 0) {
                    return 1;
                }
                has_scar_rank = 1;
            } else if (strcmp(argv[i], "--max-spikes") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--max-spikes", argv[++i], 0u, 0x7FFFFFFFu, &max_spikes) != 0) {
                    return 1;
                }
                has_max_spikes = 1;
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        if (has_rows != has_cols) {
            fprintf(stderr, "Error: '--rows' and '--cols' must be specified together\n");
            return 1;
        }
        if (has_nd && (has_rows || is_sci2d)) {
            fprintf(stderr, "Error: '--nd' cannot be combined with '--rows'/'--cols' or '--sci2d'\n");
            return 1;
        }
        if (is_sci2d && !has_rows) {
            fprintf(stderr, "Error: '--sci2d'/'--o1-gather' requires both '--rows' and '--cols'\n");
            return 1;
        }
        if (has_scar_rank && !has_rows && !has_nd) {
            fprintf(stderr, "Error: '--scar-rank' requires '--rows'/'--cols' or '--nd'\n");
            return 1;
        }
        if (has_abs_tol && !is_sci2d && !has_nd && !is_zarr) {
            fprintf(stderr, "Error: '--abs-tol' requires '--sci2d', '--nd', or '--zarr'\n");
            return 1;
        }
        if (has_max_spikes && !is_sci2d && !has_nd) {
            fprintf(stderr, "Error: '--max-spikes' requires '--sci2d' or '--nd'\n");
            return 1;
        }
        if (has_max_spikes && is_zarr) {
            fprintf(stderr, "Error: '--max-spikes' cannot be combined with '--zarr'\n");
            return 1;
        }
        if (has_max_spikes && (rel_err > 0.0f || (has_abs_tol && abs_tol > 0.0))) {
            fprintf(stderr, "Error: '--max-spikes' cannot be combined with '--rel-err' > 0 or '--abs-tol' > 0\n");
            return 1;
        }
        if (scar_paths_may_alias(in_path, out_path)) {
            fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                    in_path, out_path);
            return 1;
        }
        ScarMmapView mv;
        memset(&mv, 0, sizeof(mv));
        mv.fd = -1;
        if (scar_mmap_open(in_path, 0, &mv) != 0 || mv.byte_len == 0u || (mv.byte_len % sizeof(float)) != 0u) {
            scar_mmap_close(&mv);
            fprintf(stderr, "Error: input '%s' must be non-empty float32 binary\n", in_path);
            return 1;
        }
        size_t numel = mv.byte_len / sizeof(float);
        int rc = 0;
        if (has_rows && (uint64_t)rows * (uint64_t)cols != (uint64_t)numel) {
            scar_mmap_close(&mv);
            fprintf(stderr, "Error: --rows (%u) * --cols (%u) != input float32 count (%zu)\n", rows, cols, numel);
            return 1;
        }
        if (has_nd && nd_prod != (uint64_t)numel) {
            scar_mmap_close(&mv);
            fprintf(stderr, "Error: --nd product (%llu) != input float32 count (%zu)\n",
                    (unsigned long long)nd_prod, numel);
            return 1;
        }
        const uint32_t sci_codec = use_e8 ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
        if (is_zarr) {
            if (has_nd || is_sci2d || (has_abs_tol && abs_tol > 0.0)) {
                uint64_t zshape[SCAR_ND_MAX_DIMS];
                uint32_t zndim = 1u;
                if (has_nd) {
                    memcpy(zshape, nd_shape, (size_t)nd_ndim * sizeof(uint64_t));
                    zndim = nd_ndim;
                } else if (has_rows) {
                    zshape[0] = (uint64_t)rows;
                    zshape[1] = (uint64_t)cols;
                    zndim = 2u;
                } else {
                    zshape[0] = (uint64_t)numel;
                    zndim = 1u;
                }
                ScarStrideView sv;
                ScarSci2DConfig scfg;
                scar_sci2d_default_config(&scfg, sci_codec);
                if (has_scar_rank) scfg.max_scar_rank = scar_rank;
                scfg.max_rel_err = rel_err;
                scfg.abs_tolerance = abs_tol;
                int exact_lossless = ((!has_abs_tol || abs_tol == 0.0) && rel_err == 0.0f) ? 1 : 0;
                if (scar_stride_view_init_contiguous(&sv, mv.base_ptr, zshape, zndim, SCAR_ZARR_DTYPE_F32, 0) != 0) {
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
            } else if (has_rows) {
                size_t cap = scar_v6_max_encoded_2d_bytes(rows, cols, scar_rank);
                if (cap == 0u || cap > SIZE_MAX - 64u) {
                    rc = -1;
                } else {
                    cap += 64u;
                    uint8_t* out_b = (uint8_t*)malloc(cap);
                    size_t nw = (out_b != NULL)
                        ? scar_zarr3_encode_2d_f32((const float*)mv.base_ptr, rows, cols, use_e8, scar_rank, rel_err, out_b, cap)
                        : 0u;
                    rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
                    free(out_b);
                }
            } else {
                size_t cap = scar_v6_max_encoded_bytes(numel);
                if (cap == 0u || cap > SIZE_MAX - 64u) {
                    rc = -1;
                } else {
                    cap += 64u;
                    uint8_t* out_b = (uint8_t*)malloc(cap);
                    size_t nw = (out_b != NULL)
                        ? scar_zarr3_encode_f32((const float*)mv.base_ptr, numel, use_e8, rel_err, out_b, cap)
                        : 0u;
                    rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
                    free(out_b);
                }
            }
        } else if (has_nd) {
            uint32_t srank = (nd_shape[0] <= 16ULL) ? (uint32_t)nd_shape[0] : 16u;
            ScarNDConfig ncfg;
            scar_nd_default_config(&ncfg, srank, sci_codec);
            if (has_scar_rank) ncfg.spatial_cfg.max_scar_rank = scar_rank;
            if (has_max_spikes) {
                ncfg.max_3d_spikes = max_spikes;
                ncfg.spatial_cfg.max_point_spikes = max_spikes;
            }
            ncfg.spatial_cfg.max_rel_err = rel_err;
            ncfg.spatial_cfg.abs_tolerance = abs_tol;
            ncfg.spatial_cfg.exact_lossless =
                ((!has_abs_tol || abs_tol == 0.0) && rel_err == 0.0f && !has_max_spikes) ? 1 : 0;
            size_t cap = scar_nd_max_encoded_bytes(nd_shape, nd_ndim, &ncfg);
            uint8_t* out_b = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
            size_t nw = (out_b != NULL)
                ? scar_nd_encode_to_buf((const float*)mv.base_ptr, nd_shape, nd_ndim, &ncfg, NULL, out_b, cap)
                : 0u;
            rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
            free(out_b);
        } else if (is_sci2d) {
            ScarSci2DConfig scfg;
            scar_sci2d_default_config(&scfg, sci_codec);
            if (has_scar_rank) scfg.max_scar_rank = scar_rank;
            if (has_max_spikes) scfg.max_point_spikes = max_spikes;
            scfg.max_rel_err = rel_err;
            scfg.abs_tolerance = abs_tol;
            scfg.exact_lossless =
                ((!has_abs_tol || abs_tol == 0.0) && rel_err == 0.0f && !has_max_spikes) ? 1 : 0;
            size_t cap = scar_sci2d_max_encoded_bytes(rows, cols, &scfg);
            uint8_t* out_b = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
            size_t nw = (out_b != NULL)
                ? scar_sci2d_encode_to_buf((const float*)mv.base_ptr, rows, cols, &scfg, NULL, out_b, cap)
                : 0u;
            rc = (nw > 0u) ? write_bytes_to_file(out_path, out_b, nw) : -1;
            free(out_b);
        } else if (has_rows) {
            rc = scar_v6_write_2d_file(out_path, (const float*)mv.base_ptr, rows, cols, use_e8, scar_rank, rel_err);
        } else {
            rc = scar_v6_write_file(out_path, (const float*)mv.base_ptr, numel, use_e8, rel_err);
        }
        scar_mmap_close(&mv);
        if (rc != 0) {
            fprintf(stderr, "Error: failed writing '%s'\n", out_path);
            return 1;
        }
        return cmd_info(out_path);
    }

    if (strcmp(cmd, "decompress") == 0) {
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc != 4 || strncmp(argv[2], "--", 2) == 0 || strncmp(argv[3], "--", 2) == 0) {
            fprintf(stderr, "Error: `decompress` requires <in.scar|.scarnd|.szr6> <out_f32.bin>\n");
            return 1;
        }
        if (scar_paths_may_alias(argv[2], argv[3])) {
            fprintf(stderr, "Error: input and output paths must not alias ('%s' vs '%s')\n",
                    argv[2], argv[3]);
            return 1;
        }
        ScarMmapView mv;
        memset(&mv, 0, sizeof(mv));
        mv.fd = -1;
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

        if (len >= 64u && memcmp(p, "SCARv6\0\0", 8u) == 0) {
            numel = scar_v6_decode_f32_from_buf(p, len, NULL, 0u);
            if (numel > 0u && numel <= SIZE_MAX / sizeof(float)) {
                data = (float*)malloc(numel * sizeof(float));
                if (data != NULL && scar_v6_decode_f32_from_buf(p, len, data, numel) == numel) {
                    dec_ok = 1;
                }
            }
        } else if (len >= 64u && memcmp(p, "SCARNDv1", 8u) == 0) {
            numel = scar_nd_decode_from_buf(p, len, NULL, NULL, 0u, NULL, NULL);
            if (numel > 0u && numel <= SIZE_MAX / sizeof(float)) {
                data = (float*)malloc(numel * sizeof(float));
                if (data != NULL && scar_nd_decode_from_buf(p, len, NULL, data, numel, NULL, NULL) == numel) {
                    dec_ok = 1;
                }
            }
        } else if (len > 32u && memcmp(p, "SZR6", 4u) == 0) {
            numel = scar_zarr3_decode_f32(p, len, NULL, 0u);
            if (numel > 0u && numel <= SIZE_MAX / sizeof(float)) {
                data = (float*)malloc(numel * sizeof(float));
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
        int rc = write_bytes_to_file(argv[3], (const uint8_t*)data, numel * sizeof(float));
        free(data);
        if (rc == 0) {
            printf("Decompressed %zu float32 elements -> '%s'\n", numel, argv[3]);
        }
        return (rc == 0) ? 0 : 1;
    }

    if (strcmp(cmd, "gather") == 0) {
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || strncmp(argv[2], "--", 2) == 0 || strncmp(argv[3], "--", 2) == 0) {
            fprintf(stderr, "Error: `gather` requires <in_sci2d.scar> <out_blk64.bin> --row <R> --col-block <CB>\n");
            return 1;
        }
        const char* in_path = argv[2];
        const char* out_path = argv[3];
        uint32_t row_idx = 0u, col_block_idx = 0u;
        int has_row = 0, has_cb = 0;
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--row") == 0) {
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
        ScarMmapView mv;
        memset(&mv, 0, sizeof(mv));
        mv.fd = -1;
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
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 3 || strncmp(argv[2], "--", 2) == 0) {
            fprintf(stderr, "Error: `build-v9` requires <out.sfield.scar>\n");
            return 1;
        }
        const char* out_path = argv[2];
        uint32_t dim = 128u;
        uint32_t cycles = 2u;
        uint32_t scar_rank = 0u;
        int      has_scar_rank = 0;
        for (int i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--dim") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_u32_bounded("--dim", argv[++i], 64u, 65472u, &dim) != 0 || (dim & 63u) != 0u) {
                    if ((dim & 63u) != 0u) {
                        fprintf(stderr, "Error: '--dim' (%u) must be an exact multiple of 64 in [64, 65472]\n", dim);
                    }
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
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || strncmp(argv[2], "--", 2) == 0 || strncmp(argv[3], "--", 2) == 0) {
            fprintf(stderr, "Error: `pack-shard` requires <in_utf8.txt> <out.scarshard>\n");
            return 1;
        }
        uint32_t seq_len = 4096u;
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--seq-len") == 0) {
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
        ScarMmapView mv;
        memset(&mv, 0, sizeof(mv));
        mv.fd = -1;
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
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || strncmp(argv[2], "--", 2) == 0) {
            fprintf(stderr, "Error: `infer` requires <model.sfield.scar> <prompt_utf8>\n");
            return 1;
        }
        const char* sfield_path = argv[2];
        const char* prompt = argv[3];
        const char* uscar_path = NULL;
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--uscar") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                uscar_path = argv[++i];
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        uint32_t vocab_size = 256u;
        {
            ScarMmapView hmv;
            memset(&hmv, 0, sizeof(hmv));
            hmv.fd = -1;
            if (scar_mmap_open(sfield_path, 0, &hmv) != 0) {
                fprintf(stderr, "Error: failed opening '%s'\n", sfield_path);
                return 1;
            }
            if (hmv.byte_len < 128u) {
                scar_mmap_close(&hmv);
                fprintf(stderr, "Error: invalid or truncated model '%s'\n", sfield_path);
                return 1;
            }
            ScarFieldHeaderV9 h9;
            memcpy(&h9, hmv.base_ptr, sizeof(h9));
            uint32_t exp_crc = scar_crc32_compute(&h9, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
            scar_mmap_close(&hmv);
            if (memcmp(h9.magic, "SCARFDv9", 8u) != 0 || h9.version != 9u || exp_crc != h9.hdr_crc32 ||
                h9.vocab_size == 0u ||
                h9.d_world < 64u || h9.d_world > 65472u || (h9.d_world & 63u) != 0u) {
                fprintf(stderr, "Error: corrupt or unsupported SCARFDv9 header in '%s'\n", sfield_path);
                return 1;
            }
            vocab_size = (uint32_t)h9.vocab_size;
        }
        ScarCpuEngine* eng = NULL;
        if (scar_cpu_engine_load_mmap(sfield_path, uscar_path, &eng) != 0) {
            fprintf(stderr, "Error: failed loading engine '%s'\n", sfield_path);
            return 1;
        }
        ScarBusStateO1 st;
        memset(&st, 0, sizeof(st));
        if (scar_cpu_bus_state_init(eng, 1u, &st) != 0) {
            scar_cpu_engine_free(eng);
            return 1;
        }
        uint32_t T = (uint32_t)strlen(prompt);
        if (T == 0u) T = 1u;
        if ((size_t)T > (SIZE_MAX / (size_t)vocab_size) / sizeof(float)) {
            scar_cpu_bus_state_free(&st);
            scar_cpu_engine_free(eng);
            return 1;
        }
        float* logits = (float*)malloc((size_t)T * (size_t)vocab_size * sizeof(float));
        float* probs  = (float*)malloc((size_t)T * (size_t)vocab_size * sizeof(float));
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
        if (has_help_flag(argc, argv)) {
            print_usage(argv[0]);
            return 0;
        }
        if (argc < 4 || strncmp(argv[2], "--", 2) == 0 || strncmp(argv[3], "--", 2) == 0) {
            fprintf(stderr, "Error: `point3d` requires <model.sfield.scar> <out_xyz.bin>\n");
            return 1;
        }
        const char* sfield_path = argv[2];
        const char* out_xyz_path = argv[3];
        uint32_t n_pts = 256u;
        uint32_t n_steps = 8u;
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--points") == 0) {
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
        ScarFieldHeaderV9 hdr;
        ScarMmapView mv;
        memset(&mv, 0, sizeof(mv));
        mv.fd = -1;
        if (scar_mmap_open(sfield_path, 0, &mv) != 0 || mv.byte_len < sizeof(hdr)) {
            scar_mmap_close(&mv);
            scar_cpu_engine_free(eng);
            return 1;
        }
        memcpy(&hdr, mv.base_ptr, sizeof(hdr));
        scar_mmap_close(&mv);

        if (hdr.d_world == 0u || n_pts == 0u) {
            scar_cpu_engine_free(eng);
            return 1;
        }
#if SIZE_MAX <= UINT32_MAX * 16ULL
        if ((size_t)n_pts > SIZE_MAX / (3u * sizeof(float))) {
            scar_cpu_engine_free(eng);
            return 1;
        }
#endif
        float* zw = (float*)malloc((size_t)hdr.d_world * sizeof(float));
        float* xyz = (float*)malloc((size_t)n_pts * 3u * sizeof(float));
        if (!zw || !xyz) {
            free(zw);
            free(xyz);
            scar_cpu_engine_free(eng);
            return 1;
        }
        scar_build_harmonic_unit_frame_f32(zw, 1, (int)hdr.d_world, 777ULL);
        int rc = scar_cpu_point_flow_3d_infer(eng, zw, n_pts, n_steps, xyz);
        if (rc == 0) {
            rc = write_bytes_to_file(out_xyz_path, (const uint8_t*)xyz, (size_t)n_pts * 3u * sizeof(float));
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
