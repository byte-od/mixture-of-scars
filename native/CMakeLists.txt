cmake_minimum_required(VERSION 3.20)
project(scar_native_titan VERSION 7.2.3 LANGUAGES C CXX)

include(GNUInstallDirs)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_MACOSX_RPATH ON)

file(RELATIVE_PATH _SCAR_BIN_TO_LIB "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
if(APPLE)
    set(_SCAR_EXE_INSTALL_RPATH "@loader_path/${_SCAR_BIN_TO_LIB}")
    set(_SCAR_LIB_INSTALL_RPATH "@loader_path")
else()
    set(_SCAR_EXE_INSTALL_RPATH "$ORIGIN/${_SCAR_BIN_TO_LIB}")
    set(_SCAR_LIB_INSTALL_RPATH "$ORIGIN")
endif()

option(SCAR_ENABLE_CUDA  "Build libscar_scientific_cuda and libscar_qw4_cuda (NVIDIA CUDA Scientific ScarCodec & Qwen4 Inference)" OFF)
if(APPLE)
    option(SCAR_ENABLE_METAL "Build Apple Silicon Metal Zero-Copy libraries (codec, titan, qw4)" ON)
else()
    option(SCAR_ENABLE_METAL "Build Apple Silicon Metal Zero-Copy libraries (codec, titan, qw4)" OFF)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Strict IEEE-754 & Native SIMD Flags
set(SCAR_OPT_FLAG "$<$<NOT:$<CONFIG:Debug>>:-O3>")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(SCAR_SIMD_FLAGS "${SCAR_OPT_FLAG}" "-ffp-contract=off" "-Wall" "-Wextra" "-Wno-unused-parameter" "-Werror")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(SCAR_SIMD_FLAGS "${SCAR_OPT_FLAG}" "-mavx2" "-mfma" "-ffp-contract=off" "-Wall" "-Wextra" "-Wno-unused-parameter" "-Werror")
else()
    set(SCAR_SIMD_FLAGS "${SCAR_OPT_FLAG}" "-ffp-contract=off" "-Wall" "-Wextra" "-Wno-unused-parameter" "-Werror")
endif()

if(UNIX AND NOT APPLE)
    set(_SCAR_HOST_LIBS m pthread)
else()
    set(_SCAR_HOST_LIBS m)
endif()

# =============================================================================
# 1. Four Acyclic Core/Domain Shared Libraries + Internal Serve Object Target
# =============================================================================
add_library(scar_core SHARED
    src/c99/scar_codec_simd.c
    src/c99/scar_operator_core.c
    src/c99/scar_container.c
    src/c99/scar_uscar_v2.c
)
target_include_directories(scar_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/scar>
)
set_target_properties(scar_core PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_options(scar_core PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_core PRIVATE ${_SCAR_HOST_LIBS})

add_library(scar_codec SHARED
    src/c99/scar_v6_codec.c
    src/c99/scar_zarr3_codec.c
    src/c99/scar_scientific_2d.c
    src/c99/scar_scientific_nd_zarr.c
    src/c99/scar_scientific_scache_proj.c
    src/physics/scar_deflate_sha256.c
    src/physics/scar_physics_io.c
    src/physics/scar_physics_dsp_synth.c
)
set_target_properties(scar_codec PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_options(scar_codec PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_codec PUBLIC scar_core PRIVATE ${_SCAR_HOST_LIBS})

add_library(scar_titan SHARED
    src/c99/scar_titan_ops.c
    src/c99/scar_sfield_v9.c
    src/c99/scar_engine_cpu.c
    src/c99/scar_lean_cpu.c
    src/corpus/scar_corpus_ppmi.c
)
set_target_properties(scar_titan PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_options(scar_titan PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_titan PUBLIC scar_core PRIVATE ${_SCAR_HOST_LIBS})

add_library(scar_qw4 SHARED
    src/c99/scar_safetensors.c
    src/c99/scar_qw4_containers.c
    src/c99/scar_qw4_engine_cpu.c
)
set_target_properties(scar_qw4 PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_options(scar_qw4 PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_qw4 PUBLIC scar_codec PRIVATE ${_SCAR_HOST_LIBS})

# App/Serve agent layer (HTTP/OpenAI JSON/SSE/ChatML/PrefixCache) compiled strictly OUTSIDE all shared libs!
add_library(scar_qw4_serve OBJECT
    src/c99/scar_qw4_agent.c
)
target_include_directories(scar_qw4_serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(scar_qw4_serve PRIVATE ${SCAR_SIMD_FLAGS})

# =============================================================================
# 2. CPU CLI, Tools & Tests (Strict Minimal Reverse-DAG Link Lists)
# =============================================================================
add_executable(scar-cli src/cli/scar_cli.c)
set_target_properties(scar-cli PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar-cli PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar-cli PRIVATE scar_titan scar_codec ${_SCAR_HOST_LIBS})

add_executable(scar_lean_cpu src/cli/scar_lean_main.c)
target_compile_options(scar_lean_cpu PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_lean_cpu PRIVATE scar_titan ${_SCAR_HOST_LIBS})
if(NOT (APPLE AND SCAR_ENABLE_METAL))
    add_custom_command(TARGET scar_lean_cpu POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:scar_lean_cpu> "${CMAKE_CURRENT_BINARY_DIR}/scar_lean.tmp"
        COMMAND ${CMAKE_COMMAND} -E rename "${CMAKE_CURRENT_BINARY_DIR}/scar_lean.tmp" "${CMAKE_CURRENT_BINARY_DIR}/scar_lean"
        VERBATIM
        COMMENT "Atomically installing scar_lean_cpu -> scar_lean"
    )
endif()

add_executable(scar_expand_isometric tools/scar_expand_isometric.c)
set_target_properties(scar_expand_isometric PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar_expand_isometric PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_expand_isometric PRIVATE scar_titan ${_SCAR_HOST_LIBS})

add_executable(scar-qw4-convert tools/scar_qw4_convert.c)
set_target_properties(scar-qw4-convert PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar-qw4-convert PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar-qw4-convert PRIVATE scar_qw4 ${_SCAR_HOST_LIBS})

if(NOT (APPLE AND SCAR_ENABLE_METAL))
    add_executable(scar-physics-bench tools/scar_physics_bench.c)
    set_target_properties(scar-physics-bench PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-physics-bench PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-physics-bench PRIVATE scar_codec ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-infer tools/scar_qw4_infer.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-infer PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-infer PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-qw4-infer PRIVATE scar_qw4 ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-serve tools/scar_qw4_serve.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-serve PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-serve PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-qw4-serve PRIVATE scar_qw4 ${_SCAR_HOST_LIBS})
endif()

enable_testing()
add_executable(test_c99_phase0 tests/test_c99_phase0.c $<TARGET_OBJECTS:scar_qw4_serve>)
target_compile_options(test_c99_phase0 PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(test_c99_phase0 PRIVATE scar_qw4 scar_titan ${_SCAR_HOST_LIBS})
add_dependencies(test_c99_phase0 scar-cli scar_expand_isometric scar-qw4-convert)
add_test(NAME test_c99_phase0 COMMAND test_c99_phase0 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_c99_phase0 PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:test_c99_phase0>")

add_executable(test_scar_lean_native tests/test_scar_lean_native.c)
target_compile_options(test_scar_lean_native PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(test_scar_lean_native PRIVATE scar_titan ${_SCAR_HOST_LIBS})
add_dependencies(test_scar_lean_native scar_lean_cpu)
add_test(NAME test_scar_lean_native COMMAND test_scar_lean_native WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_scar_lean_native PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:test_scar_lean_native>")

if(NOT (APPLE AND SCAR_ENABLE_METAL))
    add_executable(test_scar_scientific_adversarial tests/test_scar_scientific_adversarial.c)
    target_compile_options(test_scar_scientific_adversarial PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(test_scar_scientific_adversarial PRIVATE scar_codec ${_SCAR_HOST_LIBS})
    add_test(NAME test_scar_scientific_adversarial COMMAND test_scar_scientific_adversarial WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# =============================================================================
# 3. Three Independent Apple Metal Metallibs & Shared Libraries (macOS)
# =============================================================================
set(_SCAR_METAL_LIBS_INSTALL "")
set(_SCAR_METALLIBS_INSTALL "")
if(APPLE AND SCAR_ENABLE_METAL)
    enable_language(OBJCXX)
    set(_SCAR_OBJCXX_FLAGS "$<$<NOT:$<CONFIG:Debug>>:-O3>" -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror -fobjc-arc)
    execute_process(COMMAND xcrun -sdk macosx metal --version RESULT_VARIABLE SCAR_METAL_RC OUTPUT_QUIET ERROR_QUIET)

    function(scar_add_metallib domain)
        if(SCAR_METAL_RC EQUAL 0)
            set(_mlib "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.metallib")
            set(_mair "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.air")
            add_custom_command(
                OUTPUT "${_mair}" "${_mlib}"
                COMMAND xcrun -sdk macosx metal -fno-fast-math
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/src/metal"
                    -c "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/scar_${domain}_shaders.metal"
                    -o "${_mair}"
                COMMAND xcrun -sdk macosx metallib "${_mair}" -o "${_mlib}"
                DEPENDS
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/scar_${domain}_shaders.metal"
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/scar_metal_common.metal.inc"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/scar_math_2e_core.inc"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/scar_gpu_abi_structs.inc"
                    ${ARGN}
                VERBATIM
                COMMENT "Compiling AOT scar_${domain}.metallib with strict IEEE-754 (-fno-fast-math)"
            )
            add_custom_target(scar_${domain}_metallib_aot ALL DEPENDS "${_mlib}")
        else()
            file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.air" "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.metallib")
        endif()
    endfunction()

    scar_add_metallib(codec)
    scar_add_metallib(titan)
    scar_add_metallib(qw4
        "${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_math.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_gpu_abi.inc"
    )

    add_library(scar_codec_metal SHARED src/metal/scar_scientific_metal.mm)
    if(TARGET scar_codec_metallib_aot)
        add_dependencies(scar_codec_metal scar_codec_metallib_aot)
        list(APPEND _SCAR_METALLIBS_INSTALL "${CMAKE_CURRENT_BINARY_DIR}/scar_codec.metallib")
    endif()
    set_target_properties(scar_codec_metal PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_compile_options(scar_codec_metal PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(scar_codec_metal PUBLIC scar_codec PRIVATE "-framework Metal" "-framework Foundation")

    add_library(scar_titan_metal SHARED src/metal/scar_metal_infer.mm)
    if(TARGET scar_titan_metallib_aot)
        add_dependencies(scar_titan_metal scar_titan_metallib_aot)
        list(APPEND _SCAR_METALLIBS_INSTALL "${CMAKE_CURRENT_BINARY_DIR}/scar_titan.metallib")
    endif()
    set_target_properties(scar_titan_metal PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_compile_options(scar_titan_metal PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(scar_titan_metal PUBLIC scar_titan PRIVATE "-framework Metal" "-framework Foundation")

    add_library(scar_qw4_metal SHARED src/metal/scar_qw4_metal.mm)
    if(TARGET scar_qw4_metallib_aot)
        add_dependencies(scar_qw4_metal scar_qw4_metallib_aot)
        list(APPEND _SCAR_METALLIBS_INSTALL "${CMAKE_CURRENT_BINARY_DIR}/scar_qw4.metallib")
    endif()
    set_target_properties(scar_qw4_metal PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_compile_options(scar_qw4_metal PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(scar_qw4_metal PUBLIC scar_qw4 PRIVATE "-framework Metal" "-framework Foundation")

    list(APPEND _SCAR_METAL_LIBS_INSTALL scar_codec_metal scar_titan_metal scar_qw4_metal)

    add_executable(test_metal_phase1 tests/test_metal_phase1.mm $<TARGET_OBJECTS:scar_qw4_serve>)
    target_compile_options(test_metal_phase1 PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(test_metal_phase1 PRIVATE scar_qw4_metal scar_titan_metal scar_codec_metal "-framework Metal" "-framework Foundation")
    add_test(NAME test_metal_phase1 COMMAND /usr/bin/lockf -k /tmp/scar_mps_gpu.lock $<TARGET_FILE:test_metal_phase1> WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(scar-physics-bench tools/scar_physics_bench.c)
    set_target_properties(scar-physics-bench PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-physics-bench PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-physics-bench PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-physics-bench PRIVATE scar_codec_metal ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-infer tools/scar_qw4_infer.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-infer PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-infer PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-infer PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-qw4-infer PRIVATE scar_qw4_metal ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-serve tools/scar_qw4_serve.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-serve PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-serve PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-serve PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-qw4-serve PRIVATE scar_qw4_metal ${_SCAR_HOST_LIBS})

    add_executable(test_scar_scientific_adversarial tests/test_scar_scientific_adversarial.c)
    target_compile_options(test_scar_scientific_adversarial PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(test_scar_scientific_adversarial PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(test_scar_scientific_adversarial PRIVATE scar_codec_metal ${_SCAR_HOST_LIBS})
    add_test(NAME test_scar_scientific_adversarial COMMAND /usr/bin/lockf -k /tmp/scar_mps_gpu.lock $<TARGET_FILE:test_scar_scientific_adversarial> WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(scar_lean_metal src/cli/scar_lean_main.c)
    target_compile_options(scar_lean_metal PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar_lean_metal PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar_lean_metal PRIVATE scar_titan_metal ${_SCAR_HOST_LIBS})
    add_dependencies(test_scar_lean_native scar_lean_metal)
    add_custom_command(TARGET scar_lean_metal POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:scar_lean_metal> "${CMAKE_CURRENT_BINARY_DIR}/scar_lean.tmp"
        COMMAND ${CMAKE_COMMAND} -E rename "${CMAKE_CURRENT_BINARY_DIR}/scar_lean.tmp" "${CMAKE_CURRENT_BINARY_DIR}/scar_lean"
        VERBATIM
        COMMENT "Atomically installing scar_lean_metal -> scar_lean"
    )
endif()

add_dependencies(test_c99_phase0 scar-qw4-infer scar-qw4-serve)

# =============================================================================
# 4. Open-Core CUDA Libraries (NVIDIA CUDA C++20)
# =============================================================================
if(SCAR_ENABLE_CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(_SCAR_DEFAULT_CUDA_ARCH OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
        set(_SCAR_DEFAULT_CUDA_ARCH ON)
    endif()
    enable_language(CUDA)
    execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-arch OUTPUT_VARIABLE _SCAR_NVCC_ARCHS ERROR_QUIET)
    execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader OUTPUT_VARIABLE _SCAR_HOST_GPU_CC ERROR_QUIET)
    if(_SCAR_DEFAULT_CUDA_ARCH AND "${_SCAR_NVCC_ARCHS}" MATCHES "compute_120" AND "${_SCAR_HOST_GPU_CC}" MATCHES "(^|\n)12\\.")
        list(APPEND CMAKE_CUDA_ARCHITECTURES 120)
    endif()

    set(_SCAR_CUDA_FLAGS
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-O3>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>"
    )

    add_library(scar_scientific_cuda SHARED src/cuda/scar_scientific_cuda.cu)
    target_compile_options(scar_scientific_cuda PRIVATE ${_SCAR_CUDA_FLAGS})
    set_target_properties(scar_scientific_cuda PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_link_libraries(scar_scientific_cuda PUBLIC scar_codec)

    add_library(scar_qw4_cuda SHARED src/cuda/scar_qw4_cuda.cu)
    target_compile_options(scar_qw4_cuda PRIVATE ${_SCAR_CUDA_FLAGS})
    set_target_properties(scar_qw4_cuda PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_link_libraries(scar_qw4_cuda PUBLIC scar_qw4)

    add_executable(scar-qw4-infer_cuda tools/scar_qw4_infer.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-infer_cuda PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-infer_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-infer_cuda PRIVATE SCAR_HAS_CUDA=1)
    target_link_libraries(scar-qw4-infer_cuda PRIVATE scar_qw4_cuda ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-serve_cuda tools/scar_qw4_serve.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-serve_cuda PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-serve_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-serve_cuda PRIVATE SCAR_HAS_CUDA=1)
    target_link_libraries(scar-qw4-serve_cuda PRIVATE scar_qw4_cuda ${_SCAR_HOST_LIBS})

    add_executable(test_qw4_cuda tests/test_qw4_cuda.c $<TARGET_OBJECTS:scar_qw4_serve>)
    target_compile_options(test_qw4_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(test_qw4_cuda PRIVATE SCAR_HAS_CUDA=1)
    target_link_libraries(test_qw4_cuda PRIVATE scar_qw4_cuda ${_SCAR_HOST_LIBS})
    add_dependencies(test_qw4_cuda scar-qw4-infer_cuda scar-qw4-serve_cuda)
    add_test(NAME test_qw4_cuda COMMAND test_qw4_cuda WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_qw4_cuda PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:scar-qw4-infer_cuda>")
endif()

# =============================================================================
# 5. Standard System Installation & pkg-config (Public Header Closure Only)
# =============================================================================
set(SCAR_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_api.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_containers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_math_2e.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_math_2e_core.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_gpu_abi_structs.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_operator_core.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_model_layout.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_scientific_codec.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_gpu_abi.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_math.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_containers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_engine.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_physics_lab.h
)

set(_SCAR_INSTALL_TARGETS scar_core scar_codec scar_titan scar_qw4 scar-cli scar-physics-bench scar_expand_isometric scar-qw4-convert scar-qw4-infer scar-qw4-serve)
if(APPLE AND SCAR_ENABLE_METAL)
    list(APPEND _SCAR_INSTALL_TARGETS ${_SCAR_METAL_LIBS_INSTALL})
endif()
if(SCAR_ENABLE_CUDA)
    list(APPEND _SCAR_INSTALL_TARGETS scar_scientific_cuda scar_qw4_cuda scar-qw4-infer_cuda scar-qw4-serve_cuda)
endif()

install(TARGETS ${_SCAR_INSTALL_TARGETS}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${SCAR_PUBLIC_HEADERS}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/scar
)
if(APPLE AND SCAR_ENABLE_METAL AND _SCAR_METALLIBS_INSTALL)
    install(FILES ${_SCAR_METALLIBS_INSTALL}
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(SCAR_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
    set(SCAR_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()
if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(SCAR_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
    set(SCAR_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()
if(UNIX AND NOT APPLE)
    set(SCAR_PC_LIBS_PRIVATE "-lpthread")
else()
    set(SCAR_PC_LIBS_PRIVATE "")
endif()

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/scar_codec.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/scar_codec.pc
    @ONLY
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/scar_codec.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
