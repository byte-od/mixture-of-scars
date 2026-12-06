/*
 * native/src/cli/scar_cli.c
 *
 * Sovereign AOT Command-Line Interface for ScarCodec v6, .sfield.scar v9, .uscar v2,
 * .scarshard, .stel, Reference Crystal-Only CPU Inference, and PointScarFlow 3D.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_model_layout.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

extern int scar_v6_write_file(const char* path, const float* src, size_t numel, int codec_mode, float max_rel_err);
extern int scar_v6_read_file_alloc(const char* path, float** out_data, size_t* out_numel);
extern size_t scar_v6_decode_f32_from_buf(const uint8_t* src, size_t src_len, float* dst, size_t dst_numel_cap);
extern int scar_sfield_v9_verify_layout_bytes(const uint8_t* base, size_t byte_len, int verify_crc);
extern int scar_stel_verify_bytes(const uint8_t* base, size_t byte_len);
extern int scar_write_all_fd(int fd, const void* buf, size_t len);
extern int uscar_v2_verify_full_bytes(const uint8_t* base, size_t byte_len);

static void print_usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s compress   <in_f32.bin> <out.scar> [--e8|--vq4] [--rel-err <tol>]\n", prog);
    printf("  %s decompress <in.scar> <out_f32.bin>\n", prog);
    printf("  %s build-v9   <out.sfield.scar> [--dim <D>] [--cycles <M>]\n", prog);
    printf("  %s pack-shard <in_utf8.txt> <out.scarshard> [--seq-len <L>]\n", prog);
    printf("  %s infer      <model.sfield.scar> <prompt_utf8> [--uscar <store.uscar>]\n", prog);
    printf("  %s point3d    <model.sfield.scar> <out_xyz.bin> [--points <N>] [--steps <S>]\n", prog);
    printf("  %s info       <container_file>\n", prog);
}

static int cmd_info(const char* path) {
    ScarMmapView mv;
    memset(&mv, 0, sizeof(mv));
    mv.fd = -1;
    if (scar_mmap_open(path, 0, &mv) != 0 || mv.byte_len < 64u) {
        scar_mmap_close(&mv);
        fprintf(stderr, "Error: failed to open container '%s'\n", path);
        return 1;
    }
    const uint8_t* p = (const uint8_t*)mv.base_ptr;
    int rc = 0;

    if (memcmp(p, "SCARv6\0\0", 8u) == 0) {
        ScarContainerHeaderV6 h;
        memcpy(&h, p, sizeof(h));
        int ok = (scar_v6_decode_f32_from_buf(p, mv.byte_len, NULL, 0) > 0u);
        printf("Container: .scar v%u (%s) | bytes=%zu | numel=%u | blocks=%u | spikes=%u | crc=%s\n",
               h.version, h.codec_mode ? "GOSSET_E8" : "D4_VQ4", mv.byte_len,
               h.orig_numel, h.num_blocks, h.num_spikes, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else if (memcmp(p, "SCARFDv9", 8u) == 0) {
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
    } else if (memcmp(p, "USCARv2\0", 8u) == 0) {
        UScarHeaderV2 h;
        memcpy(&h, p, sizeof(h));
        int ok = (uscar_v2_verify_full_bytes(p, mv.byte_len) == 0);
        printf("Container: .uscar v%u | bytes=%zu | dw=%u db=%u | buckets=%u | carts=%u | crc=%s\n",
               h.version, mv.byte_len, h.d_world, h.d_bus, h.num_buckets, h.num_cartridges, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else if (memcmp(p, "SCSHARD1", 8u) == 0) {
        ScarShardHeaderV1 h;
        memcpy(&h, p, sizeof(h));
        int ok = (scar_shard_verify_mmap(&mv) == 0);
        printf("Container: .scarshard v%u | bytes=%zu | seqs=%llu | total_utf8=%llu | max_seq=%u | crc=%s\n",
               h.version, mv.byte_len, (unsigned long long)h.num_sequences,
               (unsigned long long)h.total_bytes, h.max_seq_len, ok ? "OK" : "FAIL");
        rc = ok ? 0 : 2;
    } else if (memcmp(p, "SCARTEL1", 8u) == 0) {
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
    if (s == NULL || s[0] == '\0' || isspace((unsigned char)s[0])) {
        fprintf(stderr, "Error: invalid numeric value for '%s'\n", flag);
        return -1;
    }
    errno = 0;
    char* endp = NULL;
    float v = strtof(s, &endp);
    if ((errno == ERANGE && !scar_isfinite_f32(v)) || endp == s || *endp != '\0' || !scar_isfinite_f32(v) || v < 0.0f) {
        fprintf(stderr, "Error: '%s' requires a finite non-negative float (got '%s')\n", flag, s);
        return -1;
    }
    if (v == 0.0f) v = 0.0f;
    *out_v = v;
    return 0;
}

static int parse_u32_bounded(
    const char* flag,
    const char* s,
    uint32_t min_v,
    uint32_t max_v,
    uint32_t* out_v
) {
    if (s == NULL || s[0] == '\0' || isspace((unsigned char)s[0]) || s[0] == '-' || s[0] == '+') {
        fprintf(stderr, "Error: '%s' requires an unsigned integer in [%u, %u] (got '%s')\n",
                flag, min_v, max_v, s ? s : "");
        return -1;
    }
    errno = 0;
    char* endp = NULL;
    unsigned long v = strtoul(s, &endp, 10);
    if (errno == ERANGE || endp == s || *endp != '\0' ||
        v < (unsigned long)min_v || v > (unsigned long)max_v) {
        fprintf(stderr, "Error: '%s' requires an unsigned integer in [%u, %u] (got '%s')\n",
                flag, min_v, max_v, s);
        return -1;
    }
    *out_v = (uint32_t)v;
    return 0;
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
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--vq4") == 0) {
                use_e8 = 0;
            } else if (strcmp(argv[i], "--e8") == 0) {
                use_e8 = 1;
            } else if (strcmp(argv[i], "--rel-err") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: missing value for '%s'\n", argv[i]);
                    return 1;
                }
                if (parse_f32_nonneg("--rel-err", argv[++i], &rel_err) != 0) {
                    return 1;
                }
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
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
        int rc = scar_v6_write_file(out_path, (const float*)mv.base_ptr, numel, use_e8, rel_err);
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
            fprintf(stderr, "Error: `decompress` requires <in.scar> <out_f32.bin>\n");
            return 1;
        }
        float* data = NULL;
        size_t numel = 0u;
        if (scar_v6_read_file_alloc(argv[2], &data, &numel) != 0) {
            fprintf(stderr, "Error: failed decoding '%s'\n", argv[2]);
            return 1;
        }
        int fd = open(argv[3], O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd < 0) {
            free(data);
            return 1;
        }
        int rc = scar_write_all_fd(fd, data, numel * sizeof(float));
        close(fd);
        free(data);
        if (rc == 0) {
            printf("Decompressed %zu float32 elements -> '%s'\n", numel, argv[3]);
        }
        return (rc == 0) ? 0 : 1;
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
            } else {
                fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
                return 1;
            }
        }
        ScarEngineConfig cfg;
        scar_default_config(&cfg, dim);
        cfg.num_cycles = cycles;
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
            int fd = open(out_xyz_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (fd >= 0) {
                rc = scar_write_all_fd(fd, xyz, (size_t)n_pts * 3u * sizeof(float));
                close(fd);
            } else {
                rc = -1;
            }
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
