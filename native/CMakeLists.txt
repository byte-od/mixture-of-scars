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
    option(SCAR_ENABLE_METAL "Build libscar_metal_infer (Apple Silicon Metal Zero-Copy)" ON)
else()
    option(SCAR_ENABLE_METAL "Build libscar_metal_infer (Apple Silicon Metal Zero-Copy)" OFF)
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

# 1. libscar_codec + libscar_corpus (C99/C11 SIMD + Containers + Corpus + CPU Reference Engine)
add_library(scar_codec SHARED
    src/c99/scar_codec_simd.c
    src/c99/scar_operator_core.c
    src/c99/scar_container.c
    src/c99/scar_zarr3_codec.c
    src/c99/scar_uscar_v2.c
    src/c99/scar_engine_cpu.c
    src/c99/scar_lean_cpu.c
    src/c99/scar_scientific_2d.c
    src/c99/scar_scientific_nd_zarr.c
    src/c99/scar_scientific_scache_proj.c
    src/c99/scar_qw4_containers.c
    src/c99/scar_qw4_engine_cpu.c
    src/c99/scar_qw4_agent.c
    src/c99/scar_safetensors.c
    src/physics/scar_deflate_sha256.c
    src/physics/scar_physics_io.c
    src/physics/scar_physics_dsp_synth.c
    src/corpus/scar_corpus_ppmi.c
)
target_include_directories(scar_codec PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/scar>
)
set_target_properties(scar_codec PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
)
target_compile_options(scar_codec PRIVATE ${SCAR_SIMD_FLAGS})
if(UNIX AND NOT APPLE)
    target_link_libraries(scar_codec PRIVATE m pthread)
endif()

# CLI, Scar Lean CLI & Isometric Geodesic Expansion Tool
add_executable(scar-cli src/cli/scar_cli.c)
set_target_properties(scar-cli PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar-cli PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar-cli PRIVATE scar_codec m)

add_executable(scar_lean_cpu src/cli/scar_lean_main.c)
target_compile_options(scar_lean_cpu PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar_lean_cpu PRIVATE scar_codec m)
if(NOT SCAR_ENABLE_CUDA AND NOT (APPLE AND SCAR_ENABLE_METAL))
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
target_link_libraries(scar_expand_isometric PRIVATE scar_codec m)

add_executable(scar-qw4-convert tools/scar_qw4_convert.c)
set_target_properties(scar-qw4-convert PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
target_compile_options(scar-qw4-convert PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(scar-qw4-convert PRIVATE scar_codec m)

if(NOT (APPLE AND SCAR_ENABLE_METAL))
    add_executable(scar-physics-bench tools/scar_physics_bench.c)
    set_target_properties(scar-physics-bench PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-physics-bench PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-physics-bench PRIVATE scar_codec m)

    add_executable(scar-qw4-infer tools/scar_qw4_infer.c)
    set_target_properties(scar-qw4-infer PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-infer PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(scar-qw4-infer PRIVATE scar_codec m)

    add_executable(scar-qw4-serve tools/scar_qw4_serve.c)
    set_target_properties(scar-qw4-serve PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-serve PRIVATE ${SCAR_SIMD_FLAGS})
    if(UNIX AND NOT APPLE)
        target_link_libraries(scar-qw4-serve PRIVATE scar_codec m pthread)
    else()
        target_link_libraries(scar-qw4-serve PRIVATE scar_codec m)
    endif()
endif()

enable_testing()
add_executable(test_c99_phase0 tests/test_c99_phase0.c)
target_compile_options(test_c99_phase0 PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(test_c99_phase0 PRIVATE scar_codec m)
add_dependencies(test_c99_phase0 scar-cli scar_expand_isometric scar-qw4-convert)
add_test(NAME test_c99_phase0 COMMAND test_c99_phase0 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_c99_phase0 PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:test_c99_phase0>")

add_executable(test_scar_lean_native tests/test_scar_lean_native.c)
target_compile_options(test_scar_lean_native PRIVATE ${SCAR_SIMD_FLAGS})
target_link_libraries(test_scar_lean_native PRIVATE scar_codec m)
add_dependencies(test_scar_lean_native scar_lean_cpu)
add_test(NAME test_scar_lean_native COMMAND test_scar_lean_native WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_scar_lean_native PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:test_scar_lean_native>")

if(NOT (APPLE AND SCAR_ENABLE_METAL))
    add_executable(test_scar_scientific_adversarial tests/test_scar_scientific_adversarial.c)
    target_compile_options(test_scar_scientific_adversarial PRIVATE ${SCAR_SIMD_FLAGS})
    target_link_libraries(test_scar_scientific_adversarial PRIVATE scar_codec m)
    add_test(NAME test_scar_scientific_adversarial COMMAND test_scar_scientific_adversarial WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# 2. libscar_metal_infer (macOS Apple Silicon Zero-Copy Crystal-Only)
if(APPLE AND SCAR_ENABLE_METAL)
    enable_language(OBJCXX)
    execute_process(COMMAND xcrun -sdk macosx metal --version RESULT_VARIABLE SCAR_METAL_RC OUTPUT_QUIET ERROR_QUIET)
    if(SCAR_METAL_RC EQUAL 0)
        add_custom_command(
            OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/scar.air ${CMAKE_CURRENT_BINARY_DIR}/scar.metallib
            COMMAND xcrun -sdk macosx metal -fno-fast-math -I "${CMAKE_CURRENT_SOURCE_DIR}/include" -c "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/scar_infer_shaders.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/scar.air"
            COMMAND xcrun -sdk macosx metallib "${CMAKE_CURRENT_BINARY_DIR}/scar.air" -o "${CMAKE_CURRENT_BINARY_DIR}/scar.metallib"
            DEPENDS
                ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/scar_infer_shaders.metal
                ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_math_2e_core.inc
                ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_gpu_abi_structs.inc
            VERBATIM
            COMMENT "Compiling AOT scar.metallib with strict IEEE-754 (-fno-fast-math)"
        )
        add_custom_target(scar_metallib_aot ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/scar.metallib)
    else()
        file(REMOVE ${CMAKE_CURRENT_BINARY_DIR}/scar.air ${CMAKE_CURRENT_BINARY_DIR}/scar.metallib)
    endif()
    add_library(scar_metal_infer SHARED
        src/metal/scar_metal_infer.mm
        src/metal/scar_scientific_metal.mm
        src/metal/scar_qw4_metal.mm
    )
    if(TARGET scar_metallib_aot)
        add_dependencies(scar_metal_infer scar_metallib_aot)
    endif()
    set_target_properties(scar_metal_infer PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
    )
    target_compile_options(scar_metal_infer PRIVATE "$<$<NOT:$<CONFIG:Debug>>:-O3>" -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror -fobjc-arc)
    target_link_libraries(scar_metal_infer PRIVATE scar_codec "-framework Metal" "-framework Foundation")

    add_executable(test_metal_phase1 tests/test_metal_phase1.mm)
    target_compile_options(test_metal_phase1 PRIVATE "$<$<NOT:$<CONFIG:Debug>>:-O3>" -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror -fobjc-arc)
    target_link_libraries(test_metal_phase1 PRIVATE scar_metal_infer scar_codec "-framework Metal" "-framework Foundation")
    add_test(NAME test_metal_phase1 COMMAND /usr/bin/lockf -k /tmp/scar_mps_gpu.lock $<TARGET_FILE:test_metal_phase1> WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(scar-physics-bench tools/scar_physics_bench.c)
    set_target_properties(scar-physics-bench PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-physics-bench PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-physics-bench PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-physics-bench PRIVATE scar_metal_infer scar_codec "-framework Metal" "-framework Foundation" m)

    add_executable(scar-qw4-infer tools/scar_qw4_infer.c)
    set_target_properties(scar-qw4-infer PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-infer PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-infer PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-qw4-infer PRIVATE scar_metal_infer scar_codec "-framework Metal" "-framework Foundation" m)

    add_executable(scar-qw4-serve tools/scar_qw4_serve.c)
    set_target_properties(scar-qw4-serve PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-serve PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-serve PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar-qw4-serve PRIVATE scar_metal_infer scar_codec "-framework Metal" "-framework Foundation" m)

    add_executable(test_scar_scientific_adversarial tests/test_scar_scientific_adversarial.c)
    target_compile_options(test_scar_scientific_adversarial PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(test_scar_scientific_adversarial PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(test_scar_scientific_adversarial PRIVATE scar_metal_infer scar_codec "-framework Metal" "-framework Foundation" m)
    add_test(NAME test_scar_scientific_adversarial COMMAND /usr/bin/lockf -k /tmp/scar_mps_gpu.lock $<TARGET_FILE:test_scar_scientific_adversarial> WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(scar_lean_metal src/cli/scar_lean_main.c)
    target_compile_options(scar_lean_metal PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar_lean_metal PRIVATE SCAR_HAS_METAL=1)
    target_link_libraries(scar_lean_metal PRIVATE scar_metal_infer scar_codec "-framework Metal" "-framework Foundation" m)
    add_dependencies(test_scar_lean_native scar_lean_metal)
    if(NOT SCAR_ENABLE_CUDA)
        add_custom_command(TARGET scar_lean_metal POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:scar_lean_metal> "${CMAKE_CURRENT_BINARY_DIR}/scar_lean.tmp"
            COMMAND ${CMAKE_COMMAND} -E rename "${CMAKE_CURRENT_BINARY_DIR}/scar_lean.tmp" "${CMAKE_CURRENT_BINARY_DIR}/scar_lean"
            VERBATIM
            COMMENT "Atomically installing scar_lean_metal -> scar_lean"
        )
    endif()
endif()

add_dependencies(test_c99_phase0 scar-qw4-infer scar-qw4-serve)

# 3. libscar_scientific_cuda (NVIDIA CUDA C++20 Scientific ScarCodec)
if(SCAR_ENABLE_CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(_SCAR_DEFAULT_CUDA_ARCH OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
        set(_SCAR_DEFAULT_CUDA_ARCH ON)
    endif()
    enable_language(CUDA)
    execute_process(
        COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-arch
        OUTPUT_VARIABLE _SCAR_NVCC_ARCHS
        ERROR_QUIET
    )
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _SCAR_HOST_GPU_CC
        ERROR_QUIET
    )
    if(_SCAR_DEFAULT_CUDA_ARCH AND "${_SCAR_NVCC_ARCHS}" MATCHES "compute_120" AND "${_SCAR_HOST_GPU_CC}" MATCHES "(^|\n)12\\.")
        list(APPEND CMAKE_CUDA_ARCHITECTURES 120)
    endif()

    add_library(scar_scientific_cuda SHARED
        src/cuda/scar_scientific_cuda.cu
    )
    target_compile_options(scar_scientific_cuda PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-O3>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>"
    )
    set_target_properties(scar_scientific_cuda PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
    )
    target_link_libraries(scar_scientific_cuda PRIVATE scar_codec)

    add_library(scar_qw4_cuda SHARED
        src/cuda/scar_qw4_cuda.cu
    )
    target_compile_options(scar_qw4_cuda PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-O3>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>"
    )
    set_target_properties(scar_qw4_cuda PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        INSTALL_RPATH "${_SCAR_LIB_INSTALL_RPATH}"
    )
    target_link_libraries(scar_qw4_cuda PRIVATE scar_codec)

    add_executable(scar-qw4-infer_cuda tools/scar_qw4_infer.c)
    set_target_properties(scar-qw4-infer_cuda PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-infer_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-infer_cuda PRIVATE SCAR_HAS_CUDA=1)
    target_link_libraries(scar-qw4-infer_cuda PRIVATE scar_qw4_cuda scar_codec m)

    add_executable(scar-qw4-serve_cuda tools/scar_qw4_serve.c)
    set_target_properties(scar-qw4-serve_cuda PROPERTIES INSTALL_RPATH "${_SCAR_EXE_INSTALL_RPATH}")
    target_compile_options(scar-qw4-serve_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(scar-qw4-serve_cuda PRIVATE SCAR_HAS_CUDA=1)
    if(UNIX AND NOT APPLE)
        target_link_libraries(scar-qw4-serve_cuda PRIVATE scar_qw4_cuda scar_codec m pthread)
    else()
        target_link_libraries(scar-qw4-serve_cuda PRIVATE scar_qw4_cuda scar_codec m)
    endif()

    add_executable(test_qw4_cuda tests/test_qw4_cuda.c)
    target_compile_options(test_qw4_cuda PRIVATE ${SCAR_SIMD_FLAGS})
    target_compile_definitions(test_qw4_cuda PRIVATE SCAR_HAS_CUDA=1)
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_qw4_cuda PRIVATE scar_qw4_cuda scar_codec m pthread)
    else()
        target_link_libraries(test_qw4_cuda PRIVATE scar_qw4_cuda scar_codec m)
    endif()
    add_dependencies(test_qw4_cuda scar-qw4-infer_cuda scar-qw4-serve_cuda)
    add_test(NAME test_qw4_cuda COMMAND test_qw4_cuda WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_qw4_cuda PROPERTIES ENVIRONMENT "SCAR_TEST_BIN_DIR=$<TARGET_FILE_DIR:scar-qw4-infer_cuda>")
endif()

# 4. Standard System Installation & pkg-config (Public Header Closure Only; Excludes Internal Headers)
set(SCAR_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_api.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_containers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_math_2e.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_math_2e_core.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_gpu_abi_structs.inc
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_operator_core.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_model_layout.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_scientific_codec.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_containers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_engine.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_qw4_agent.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scar_physics_lab.h
)

set(_SCAR_INSTALL_TARGETS scar_codec scar-cli scar-physics-bench scar_expand_isometric scar-qw4-convert scar-qw4-infer scar-qw4-serve)
if(APPLE AND SCAR_ENABLE_METAL)
    list(APPEND _SCAR_INSTALL_TARGETS scar_metal_infer)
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
if(APPLE AND SCAR_ENABLE_METAL AND TARGET scar_metallib_aot)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/scar.metallib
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
