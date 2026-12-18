/*
 * native/src/metal/scar_metal_loader.h
 *
 * Single-Source AOT scar.metallib + Runtime MSL JIT Loader (MTLMathModeSafe / fastMathEnabled=NO)
 * Shared between scar_metal_infer.mm and scar_scientific_metal.mm (PAIR-03 / AGENTS.md §4.1).
 */

#ifndef SCAR_METAL_LOADER_H
#define SCAR_METAL_LOADER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

static inline id<MTLLibrary> scar_metal_load_library_common(
    id<MTLDevice> device,
    const void* anchor_sym,
    const char* log_tag,
    NSArray<NSString*>* required_fns
) {
    if (device == nil) {
        return nil;
    }
    const char* tag = (log_tag != nullptr) ? log_tag : "ScarMetal";
    NSError* err = nil;
    NSFileManager* fm = [NSFileManager defaultManager];

    Dl_info dl_info;
    NSString* dylib_dir = nil;
    if (anchor_sym != nullptr && dladdr(anchor_sym, &dl_info) != 0 && dl_info.dli_fname != nullptr) {
        NSString* dylib_path = [NSString stringWithUTF8String:dl_info.dli_fname];
        dylib_dir = [dylib_path stringByDeletingLastPathComponent];
    }

    const char* force_jit_env = getenv("SCAR_METAL_FORCE_JIT");
    const char* force_emb_env = getenv("SCAR_METAL_FORCE_EMBEDDED");
    const char* log_load_env  = getenv("SCAR_METAL_LOG_LOAD");
    const bool log_load = (log_load_env != nullptr && log_load_env[0] == '1');
    const bool force_source_jit =
        (force_jit_env != nullptr && force_jit_env[0] == '1') ||
        (force_emb_env != nullptr && force_emb_env[0] == '1');

    if (!force_source_jit) {
        NSMutableArray<NSString*>* candidate_metallibs = [NSMutableArray array];
        const char* env_lib = getenv("SCAR_METALLIB_PATH");
        if (env_lib != nullptr && env_lib[0] != '\0') {
            [candidate_metallibs addObject:[NSString stringWithUTF8String:env_lib]];
        }
        if (dylib_dir != nil) {
            [candidate_metallibs addObject:[dylib_dir stringByAppendingPathComponent:@"scar.metallib"]];
        }
        [candidate_metallibs addObject:@"build/scar.metallib"];
        [candidate_metallibs addObject:@"native/build/scar.metallib"];
        [candidate_metallibs addObject:@"scar.metallib"];

        for (NSString* p in candidate_metallibs) {
            if ([fm fileExistsAtPath:p]) {
                err = nil;
                id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
                if (lib != nil) {
                    bool fns_ok = true;
                    if (required_fns != nil) {
                        for (NSString* fn_name in required_fns) {
                            if ([lib newFunctionWithName:fn_name] == nil) {
                                fns_ok = false;
                                break;
                            }
                        }
                    }
                    if (fns_ok) {
                        if (log_load) {
                            fprintf(stderr, "[%s] Loaded AOT metallib: %s\n", tag, [p UTF8String]);
                        }
                        return lib;
                    }
                } else if (env_lib != nullptr && env_lib[0] != '\0' &&
                           [p isEqualToString:[NSString stringWithUTF8String:env_lib]]) {
                    fprintf(stderr, "[%s] Warning: failed to load SCAR_METALLIB_PATH '%s': %s\n",
                            tag, env_lib, err ? [[err localizedDescription] UTF8String] : "unknown");
                }
            }
        }
    }

    NSMutableArray<NSString*>* shader_paths = [NSMutableArray array];
    const char* env_src = getenv("SCAR_METAL_SHADER_PATH");
    if (env_src != nullptr && env_src[0] != '\0') {
        [shader_paths addObject:[NSString stringWithUTF8String:env_src]];
    }
    if (dylib_dir != nil) {
        [shader_paths addObject:[dylib_dir stringByAppendingPathComponent:@"../src/metal/scar_infer_shaders.metal"]];
        [shader_paths addObject:[dylib_dir stringByAppendingPathComponent:@"scar_infer_shaders.metal"]];
    }
    {
        NSString* file_macro = [NSString stringWithUTF8String:__FILE__];
        NSString* src_dir = [file_macro stringByDeletingLastPathComponent];
        if (src_dir != nil && [src_dir length] > 0) {
            [shader_paths addObject:[src_dir stringByAppendingPathComponent:@"scar_infer_shaders.metal"]];
        }
    }
    [shader_paths addObject:@"src/metal/scar_infer_shaders.metal"];
    [shader_paths addObject:@"native/src/metal/scar_infer_shaders.metal"];

    NSString* msl_source = nil;
    NSString* loaded_shader_path = nil;
    for (NSString* sp in shader_paths) {
        if ([fm fileExistsAtPath:sp]) {
            msl_source = [NSString stringWithContentsOfFile:sp encoding:NSUTF8StringEncoding error:nil];
            if (msl_source != nil && [msl_source length] > 0) {
                loaded_shader_path = sp;
                break;
            }
        }
    }
    if (msl_source == nil || [msl_source length] == 0) {
        fprintf(stderr, "[%s] Could not locate scar.metallib or scar_infer_shaders.metal\n", tag);
        return nil;
    }

    /* Resolve #include "*.inc" in-memory for runtime MSL JIT (newLibraryWithSource) */
    NSArray<NSString*>* inc_files = @[ @"scar_gpu_abi_structs.inc", @"scar_math_2e_core.inc" ];
    for (NSString* inc_name in inc_files) {
        NSString* directive = [NSString stringWithFormat:@"#include \"%@\"", inc_name];
        NSRange inc_range = [msl_source rangeOfString:directive];
        if (inc_range.location == NSNotFound) continue;

        NSMutableArray<NSString*>* inc_paths = [NSMutableArray array];
        if (loaded_shader_path != nil) {
            NSString* sh_dir = [loaded_shader_path stringByDeletingLastPathComponent];
            if (sh_dir != nil && [sh_dir length] > 0) {
                [inc_paths addObject:[sh_dir stringByAppendingPathComponent:
                    [NSString stringWithFormat:@"../../include/%@", inc_name]]];
                [inc_paths addObject:[sh_dir stringByAppendingPathComponent:inc_name]];
            }
        }
        if (dylib_dir != nil) {
            [inc_paths addObject:[dylib_dir stringByAppendingPathComponent:
                [NSString stringWithFormat:@"../include/%@", inc_name]]];
            [inc_paths addObject:[dylib_dir stringByAppendingPathComponent:inc_name]];
        }
        {
            NSString* file_macro = [NSString stringWithUTF8String:__FILE__];
            NSString* src_dir = [file_macro stringByDeletingLastPathComponent];
            if (src_dir != nil && [src_dir length] > 0) {
                [inc_paths addObject:[src_dir stringByAppendingPathComponent:
                    [NSString stringWithFormat:@"../../include/%@", inc_name]]];
            }
        }
        [inc_paths addObject:[NSString stringWithFormat:@"include/%@", inc_name]];
        [inc_paths addObject:[NSString stringWithFormat:@"native/include/%@", inc_name]];

        NSString* inc_source = nil;
        for (NSString* ip in inc_paths) {
            if ([fm fileExistsAtPath:ip]) {
                inc_source = [NSString stringWithContentsOfFile:ip encoding:NSUTF8StringEncoding error:nil];
                if (inc_source != nil && [inc_source length] > 0) {
                    break;
                }
            }
        }
        if (inc_source == nil || [inc_source length] == 0) {
            fprintf(stderr, "[%s] Could not locate include/%s for runtime MSL JIT\n",
                    tag, [inc_name UTF8String]);
            return nil;
        }
        msl_source = [msl_source stringByReplacingCharactersInRange:inc_range withString:inc_source];
    }

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe; /* Mandatory FTZ-immune IEEE-754 subnormal / FLT_MAX / NaN parity! */
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    err = nil;
    id<MTLLibrary> jit_lib = [device newLibraryWithSource:msl_source options:opts error:&err];
    if (jit_lib == nil) {
        fprintf(stderr, "[%s] MSL compilation failed: %s\n",
                tag, err ? [[err localizedDescription] UTF8String] : "unknown error");
    } else if (log_load) {
        fprintf(stderr, "[%s] Loaded runtime MSL JIT (MTLMathModeSafe): %s\n",
                tag, loaded_shader_path ? [loaded_shader_path UTF8String] : "<unknown>");
    }
    return jit_lib;
}

/* Single-source Metal compute pipeline state builder shared across scar_metal_infer.mm & scar_scientific_metal.mm. */
static inline id<MTLComputePipelineState> scar_metal_make_pso_common(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    const char* fn_name,
    const char* log_tag
) {
    if (device == nil || lib == nil || fn_name == nullptr) {
        return nil;
    }
    const char* tag = (log_tag != nullptr) ? log_tag : "ScarMetal";
    NSString* ns_name = [NSString stringWithUTF8String:fn_name];
    if (ns_name == nil) {
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
    if (fn == nil) {
        fprintf(stderr, "[%s] Missing MSL kernel function: %s\n", tag, fn_name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        fprintf(stderr, "[%s] Pipeline state failed for %s: %s\n",
                tag, fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

/* Single-source Metal command buffer commit/wait/status check (shared by scar_metal_infer.mm & scar_scientific_metal.mm). */
static inline int scar_metal_commit_and_wait_common(
    id<MTLCommandBuffer> cmd,
    int err_code
) {
    if (cmd == nil) return err_code;
    [cmd commit];
    [cmd waitUntilCompleted];
    if ([cmd status] != MTLCommandBufferStatusCompleted) return err_code;
    return 0;
}

#endif /* SCAR_METAL_LOADER_H */
