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

option(SCAR_ENABLE_V1    "Enable legacy v1 PoC codecs (D4_VQ4, Dual/Race4/Holo4-E8) and Metal Wave-LRU/Slab-Stream" OFF)
option(SCAR_ENABLE_CUDA  "Build libscar_scientific_cuda and libscar_qw4_cuda (NVIDIA CUDA Scientific ScarCodec & Qwen4 Inference)" OFF)
if(APPLE)
    option(SCAR_ENABLE_METAL "Build Apple Silicon Metal Zero-Copy libraries (codec, titan, qw4)" ON)
else()
    option(SCAR_ENABLE_METAL "Build Apple Silicon Metal Zero-Copy libraries (codec, titan, qw4)" OFF)
endif()
if(SCAR_ENABLE_V1)
    set(_SCAR_V1_INT 1)
else()
    set(_SCAR_V1_INT 0)
endif()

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
#    (Transitive PUBLIC target_include_directories enforce compile-time DAG!)
# =============================================================================
add_library(scar_core SHARED
    src/core/cpu/scar_codec_simd.c
    src/core/cpu/scar_operator_core.c
    src/core/cpu/scar_container.c
    src/core/cpu/scar_uscar_v2.c
)
target_include_directories(scar_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/core>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/scar>
)
set_target_properties(scar_core PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_definitions(scar_core PUBLIC SCAR_ENABLE_V1=${_SCAR_V1_INT})
target_compile_options(scar_core PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_core PRIVATE ${_SCAR_HOST_LIBS})

add_library(scar_codec SHARED
    src/codec/cpu/scar_v6_codec.c
    src/codec/cpu/scar_zarr3_codec.c
    src/codec/cpu/scar_scientific_2d.c
    src/codec/cpu/scar_scientific_nd_zarr.c
    src/codec/cpu/scar_scientific_scache_proj.c
    src/codec/physics/scar_deflate_sha256.c
    src/codec/physics/scar_physics_io.c
    src/codec/physics/scar_physics_dsp_synth.c
)
target_include_directories(scar_codec PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/codec>
)
set_target_properties(scar_codec PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_options(scar_codec PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_codec PUBLIC scar_core PRIVATE ${_SCAR_HOST_LIBS})

add_library(scar_titan SHARED
    src/ai/titan/cpu/scar_titan_ops.c
    src/ai/titan/cpu/scar_sfield_v9.c
    src/ai/titan/cpu/scar_engine_cpu.c
    src/ai/titan/cpu/scar_lean_cpu.c
    src/ai/titan/corpus/scar_corpus_ppmi.c
)
target_include_directories(scar_titan PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/ai/titan>
)
set_target_properties(scar_titan PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_options(scar_titan PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_titan PUBLIC scar_core PRIVATE ${_SCAR_HOST_LIBS})

add_library(scar_qw4 SHARED
    src/ai/poc/cpu/scar_safetensors.c
    src/ai/poc/cpu/scar_qw4_containers.c
    src/ai/poc/cpu/scar_qw4_engine_cpu.c
)
target_include_directories(scar_qw4 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc>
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
    src/ai/poc/serve/scar_qw4_agent.c
)
target_include_directories(scar_qw4_serve PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core
    ${CMAKE_CURRENT_SOURCE_DIR}/include/codec
    ${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc
)
target_compile_definitions(scar_qw4_serve PRIVATE SCAR_ENABLE_V1=${_SCAR_V1_INT})
target_compile_options(scar_qw4_serve PRIVATE ${SCAR_SIMD_FLAGS})

# =============================================================================
# 2. CPU CLI, Tools & Tests (Strict Minimal Reverse-DAG Link Lists)
# =============================================================================
add_executable(scar-cli tools/scar_cli.c)
set_target_properties(scar-cli PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar-cli PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar-cli PRIVATE scar_titan scar_codec ${_SCAR_HOST_LIBS})

add_executable(scar_lean_cpu tools/titan/scar_lean_main.c)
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

add_executable(scar_expand_isometric tools/titan/scar_expand_isometric.c)
set_target_properties(scar_expand_isometric PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar_expand_isometric PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_expand_isometric PRIVATE scar_titan ${_SCAR_HOST_LIBS})

add_executable(scar-qw4-convert tools/poc/scar_qw4_convert.c)
set_target_properties(scar-qw4-convert PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar-qw4-convert PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar-qw4-convert PRIVATE scar_qw4 ${_SCAR_HOST_LIBS})

if(NOT (APPLE AND SCAR_ENABLE_METAL))
    add_executable(scar-physics-bench tools/codec/scar_physics_bench.c)
    set_target_properties(scar-physics-bench PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-physics-bench PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-physics-bench PRIVATE scar_codec ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-infer tools/poc/scar_qw4_infer.c tools/poc/scar_qw4_agent_gates.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-infer PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_include_directories(scar-qw4-infer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/poc)
    target_compile_options(scar-qw4-infer PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-qw4-infer PRIVATE scar_qw4 ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-serve tools/poc/scar_qw4_serve.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-serve PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_include_directories(scar-qw4-serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/poc)
    target_compile_options(scar-qw4-serve PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-qw4-serve PRIVATE scar_qw4 ${_SCAR_HOST_LIBS})
endif()

enable_testing()
add_executable(test_c99_phase0 tests/test_c99_phase0.c $<TARGET_OBJECTS:scar_qw4_serve>)
target_include_directories(test_c99_phase0 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/core
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/poc
)
target_compile_options(test_c99_phase0 PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(test_c99_phase0 PRIVATE scar_qw4 scar_titan ${_SCAR_HOST_LIBS})
add_dependencies(test_c99_phase0 scar-cli scar_expand_isometric scar-qw4-convert)
add_test(NAME test_c99_phase0 COMMAND test_c99_phase0 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_c99_phase0 PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:test_c99_phase0>")

add_executable(test_scar_lean_native tests/titan/test_scar_lean_native.c)
target_include_directories(test_scar_lean_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/core)
target_compile_options(test_scar_lean_native PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(test_scar_lean_native PRIVATE scar_titan ${_SCAR_HOST_LIBS})
add_dependencies(test_scar_lean_native scar_lean_cpu)
add_test(NAME test_scar_lean_native COMMAND test_scar_lean_native WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_scar_lean_native PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:test_scar_lean_native>")

if(NOT (APPLE AND SCAR_ENABLE_METAL))
    add_executable(test_scar_scientific_adversarial tests/codec/test_scar_scientific_adversarial.c)
    target_include_directories(test_scar_scientific_adversarial PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/core)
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
    set(_SCAR_OBJCXX_FLAGS "$<$<NOT:$<CONFIG:Debug>>:-O3>" -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror -fobjc-arc -fvisibility-inlines-hidden)
    execute_process(COMMAND xcrun -sdk macosx metal --version RESULT_VARIABLE SCAR_METAL_RC OUTPUT_QUIET ERROR_QUIET)

    function(scar_add_metallib domain shader_rel extra_inc)
        if(SCAR_METAL_RC EQUAL 0)
            set(_mlib "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.metallib")
            set(_mair "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.air")
            set(_inc_flags
                -I "${CMAKE_CURRENT_SOURCE_DIR}/include/core"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/src/core/metal"
            )
            if(NOT "${extra_inc}" STREQUAL "")
                list(APPEND _inc_flags -I "${extra_inc}")
            endif()
            add_custom_command(
                OUTPUT "${_mair}" "${_mlib}"
                COMMAND xcrun -sdk macosx metal -fno-fast-math
                    ${_inc_flags}
                    -c "${CMAKE_CURRENT_SOURCE_DIR}/${shader_rel}"
                    -o "${_mair}"
                COMMAND xcrun -sdk macosx metallib "${_mair}" -o "${_mlib}"
                DEPENDS
                    "${CMAKE_CURRENT_SOURCE_DIR}/${shader_rel}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/core/metal/scar_metal_common.metal.inc"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_math_2e_core.inc"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_gpu_abi_structs.inc"
                    ${ARGN}
                VERBATIM
                COMMENT "Compiling AOT scar_${domain}.metallib with strict IEEE-754 (-fno-fast-math)"
            )
            add_custom_target(scar_${domain}_metallib_aot ALL DEPENDS "${_mlib}")
        else()
            file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.air" "${CMAKE_CURRENT_BINARY_DIR}/scar_${domain}.metallib")
        endif()
    endfunction()

    scar_add_metallib(codec src/codec/metal/scar_codec_shaders.metal "")
    scar_add_metallib(titan src/ai/titan/metal/scar_titan_shaders.metal "")
    scar_add_metallib(qw4   src/ai/poc/metal/scar_qw4_shaders.metal "${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc/scar_qw4_math.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc/scar_qw4_gpu_abi.inc"
    )

    add_library(scar_codec_metal SHARED src/codec/metal/scar_scientific_metal.mm)
    if(TARGET scar_codec_metallib_aot)
        add_dependencies(scar_codec_metal scar_codec_metallib_aot)
        list(APPEND _SCAR_METALLIBS_INSTALL "${CMAKE_CURRENT_BINARY_DIR}/scar_codec.metallib")
    endif()
    target_include_directories(scar_codec_metal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core/metal)
    set_target_properties(scar_codec_metal PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_compile_options(scar_codec_metal PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(scar_codec_metal PUBLIC scar_codec PRIVATE "-framework Metal" "-framework Foundation")

    add_library(scar_titan_metal SHARED src/ai/titan/metal/scar_metal_infer.mm)
    if(TARGET scar_titan_metallib_aot)
        add_dependencies(scar_titan_metal scar_titan_metallib_aot)
        list(APPEND _SCAR_METALLIBS_INSTALL "${CMAKE_CURRENT_BINARY_DIR}/scar_titan.metallib")
    endif()
    target_include_directories(scar_titan_metal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core/metal)
    set_target_properties(scar_titan_metal PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_compile_options(scar_titan_metal PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(scar_titan_metal PUBLIC scar_titan PRIVATE "-framework Metal" "-framework Foundation")

    if(SCAR_ENABLE_V1)
        set(_SCAR_QW4_METAL_LRU_SRC src/ai/poc/v1/scar_qw4_metal_lru_v1.mm)
    else()
        set(_SCAR_QW4_METAL_LRU_SRC src/ai/poc/metal/scar_qw4_metal_lru_stub.mm)
    endif()
    add_library(scar_qw4_metal SHARED src/ai/poc/metal/scar_qw4_metal.mm ${_SCAR_QW4_METAL_LRU_SRC})
    if(TARGET scar_qw4_metallib_aot)
        add_dependencies(scar_qw4_metal scar_qw4_metallib_aot)
        list(APPEND _SCAR_METALLIBS_INSTALL "${CMAKE_CURRENT_BINARY_DIR}/scar_qw4.metallib")
    endif()
    target_include_directories(scar_qw4_metal PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core/metal
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ai/poc/metal
    )
    set_target_properties(scar_qw4_metal PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_compile_options(scar_qw4_metal PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(scar_qw4_metal PUBLIC scar_qw4 PRIVATE "-framework Metal" "-framework Foundation")

    list(APPEND _SCAR_METAL_LIBS_INSTALL scar_codec_metal scar_titan_metal scar_qw4_metal)

    add_executable(test_metal_phase1 tests/test_metal_phase1.mm $<TARGET_OBJECTS:scar_qw4_serve>)
    target_include_directories(test_metal_phase1 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core/metal
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/core
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/poc
    )
    target_compile_options(test_metal_phase1 PRIVATE ${_SCAR_OBJCXX_FLAGS})
    target_link_libraries(test_metal_phase1 PRIVATE scar_qw4_metal scar_titan_metal scar_codec_metal "-framework Metal" "-framework Foundation")
    add_test(NAME test_metal_phase1 COMMAND /usr/bin/lockf -k /tmp/scar_mps_gpu.lock $<TARGET_FILE:test_metal_phase1> WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(scar-physics-bench tools/codec/scar_physics_bench.c)
    set_target_properties(scar-physics-bench PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-physics-bench PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-physics-bench PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-physics-bench PRIVATE scar_codec_metal ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-infer tools/poc/scar_qw4_infer.c tools/poc/scar_qw4_agent_gates.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-infer PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_include_directories(scar-qw4-infer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/poc)
    target_compile_options(scar-qw4-infer PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-infer PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-qw4-infer PRIVATE scar_qw4_metal ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-serve tools/poc/scar_qw4_serve.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-serve PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_include_directories(scar-qw4-serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/poc)
    target_compile_options(scar-qw4-serve PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-serve PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-qw4-serve PRIVATE scar_qw4_metal ${_SCAR_HOST_LIBS})

    add_executable(test_scar_scientific_adversarial tests/codec/test_scar_scientific_adversarial.c)
    target_include_directories(test_scar_scientific_adversarial PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/core)
    target_compile_options(test_scar_scientific_adversarial PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(test_scar_scientific_adversarial PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(test_scar_scientific_adversarial PRIVATE scar_codec_metal ${_SCAR_HOST_LIBS})
    add_test(NAME test_scar_scientific_adversarial COMMAND /usr/bin/lockf -k /tmp/scar_mps_gpu.lock $<TARGET_FILE:test_scar_scientific_adversarial> WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(scar_lean_metal tools/titan/scar_lean_main.c)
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

    add_library(scar_scientific_cuda SHARED src/codec/cuda/scar_scientific_cuda.cu)
    target_include_directories(scar_scientific_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core/cuda)
    target_compile_options(scar_scientific_cuda PRIVATE ${_SCAR_CUDA_FLAGS})
    set_target_properties(scar_scientific_cuda PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_link_libraries(scar_scientific_cuda PUBLIC scar_codec)

    add_library(scar_qw4_cuda SHARED src/ai/poc/cuda/scar_qw4_cuda.cu)
    target_include_directories(scar_qw4_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core/cuda)
    target_compile_options(scar_qw4_cuda PRIVATE ${_SCAR_CUDA_FLAGS})
    set_target_properties(scar_qw4_cuda PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR} INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}")
    target_link_libraries(scar_qw4_cuda PUBLIC scar_qw4)

    add_executable(scar-qw4-infer_cuda tools/poc/scar_qw4_infer.c tools/poc/scar_qw4_agent_gates.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-infer_cuda PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_include_directories(scar-qw4-infer_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/poc)
    target_compile_options(scar-qw4-infer_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-infer_cuda PRIVATE SCAR_HAS_CUDA=1)
    target_link_libraries(scar-qw4-infer_cuda PRIVATE scar_qw4_cuda ${_SCAR_HOST_LIBS})

    add_executable(scar-qw4-serve_cuda tools/poc/scar_qw4_serve.c $<TARGET_OBJECTS:scar_qw4_serve>)
    set_target_properties(scar-qw4-serve_cuda PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_include_directories(scar-qw4-serve_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/poc)
    target_compile_options(scar-qw4-serve_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-serve_cuda PRIVATE SCAR_HAS_CUDA=1)
    target_link_libraries(scar-qw4-serve_cuda PRIVATE scar_qw4_cuda ${_SCAR_HOST_LIBS})

    add_executable(test_qw4_cuda tests/poc/test_qw4_cuda.c $<TARGET_OBJECTS:scar_qw4_serve>)
    target_include_directories(test_qw4_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/core
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/poc
    )
    target_compile_options(test_qw4_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(test_qw4_cuda PRIVATE SCAR_HAS_CUDA=1)
    target_link_libraries(test_qw4_cuda PRIVATE scar_qw4_cuda ${_SCAR_HOST_LIBS})
    add_dependencies(test_qw4_cuda scar-qw4-infer_cuda scar-qw4-serve_cuda)
    add_test(NAME test_qw4_cuda COMMAND test_qw4_cuda WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_qw4_cuda PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:scar-qw4-infer_cuda>")
endif()

# =============================================================================
# 5. Standard System Installation & pkg-config (Public Flat Header Closure)
# =============================================================================
set(SCAR_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_api.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_containers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_math_2e.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_math_2e_core.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_gpu_abi_structs.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core/scar_operator_core.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/codec/scar_scientific_codec.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/codec/scar_physics_lab.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/ai/titan/scar_model_layout.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc/scar_qw4_gpu_abi.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc/scar_qw4_math.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc/scar_qw4_containers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/ai/poc/scar_qw4_engine.h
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
set(SCAR_PC_V1_CFLAG "-DSCAR_ENABLE_V1=${_SCAR_V1_INT}")

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/scar_codec.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/scar_codec.pc
    @ONLY
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/scar_codec.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
