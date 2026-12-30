set(HYDRA3_BC_DIR "${CMAKE_SOURCE_DIR}/native/bc")
set(HYDRA3_BC_MANIFEST "${HYDRA3_BC_DIR}/Cargo.toml")
set(HYDRA3_BC_STATICLIB "${HYDRA3_BC_DIR}/target/release/libhydra3_bc.a")
find_program(HYDRA3_CARGO cargo)
if(HYDRA3_ENABLE_BC_RUST AND (EXISTS "${HYDRA3_BC_STATICLIB}" OR (HYDRA3_CARGO AND EXISTS "${HYDRA3_BC_MANIFEST}")))
    add_library(hydra3_bc_rust STATIC IMPORTED GLOBAL)
    set_target_properties(hydra3_bc_rust PROPERTIES
        IMPORTED_LOCATION "${HYDRA3_BC_STATICLIB}"
    )
    if(HYDRA3_CARGO AND EXISTS "${HYDRA3_BC_MANIFEST}")
        file(GLOB_RECURSE HYDRA3_BC_RUST_SOURCES CONFIGURE_DEPENDS
            "${HYDRA3_BC_DIR}/src/*.rs"
        )
        set(HYDRA3_BC_RUST_DEPS
            "${HYDRA3_BC_MANIFEST}"
            ${HYDRA3_BC_RUST_SOURCES}
        )
        if(EXISTS "${HYDRA3_BC_DIR}/Cargo.lock")
            list(APPEND HYDRA3_BC_RUST_DEPS "${HYDRA3_BC_DIR}/Cargo.lock")
        endif()
        if(EXISTS "${CMAKE_SOURCE_DIR}/.cargo/config.toml")
            list(APPEND HYDRA3_BC_RUST_DEPS "${CMAKE_SOURCE_DIR}/.cargo/config.toml")
        endif()
        add_custom_command(
            OUTPUT "${HYDRA3_BC_STATICLIB}"
            COMMAND ${HYDRA3_CARGO} build --release --manifest-path "${HYDRA3_BC_MANIFEST}"
            COMMAND ${CMAKE_COMMAND} -E touch "${HYDRA3_BC_STATICLIB}"
            DEPENDS ${HYDRA3_BC_RUST_DEPS}
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            COMMENT "Building Rust staticlib libhydra3_bc.a"
            VERBATIM
        )
        add_custom_target(hydra3_bc_rust_build
            DEPENDS "${HYDRA3_BC_STATICLIB}"
        )
        add_dependencies(hydra3_bc_rust hydra3_bc_rust_build)
    endif()
    set(HYDRA3_HAS_BC_RUST_LIB TRUE)
else()
    set(HYDRA3_HAS_BC_RUST_LIB FALSE)
endif()

if(NOT DEFINED HYDRA3_BUILD_INFO_GEN)
    string(REPLACE ";" "," HYDRA3_BUILD_INFO_CUDA_ARCHS "${HYDRA3_CUDA_ARCHS}")
    set(HYDRA3_BUILD_INFO_GEN "${CMAKE_BINARY_DIR}/generated/build_info_gen.cpp")
    execute_process(
        COMMAND ${HYDRA3_PYTHON3} "${CMAKE_SOURCE_DIR}/scripts/gen_build_info.py"
            --repo-dir "${CMAKE_SOURCE_DIR}"
            --out "${HYDRA3_BUILD_INFO_GEN}"
            --build-type "${CMAKE_BUILD_TYPE}"
            --cuda-archs "${HYDRA3_BUILD_INFO_CUDA_ARCHS}"
        RESULT_VARIABLE _hydra3_build_info_rc
    )
    if(NOT _hydra3_build_info_rc EQUAL 0)
        message(FATAL_ERROR "scripts/gen_build_info.py failed with exit code ${_hydra3_build_info_rc}")
    endif()
    set_source_files_properties("${HYDRA3_BUILD_INFO_GEN}" PROPERTIES GENERATED TRUE)
endif()

set(_hydra3_build_info_always "${CMAKE_BINARY_DIR}/generated/.build_info_always")
set_source_files_properties("${_hydra3_build_info_always}" PROPERTIES SYMBOLIC TRUE)
add_custom_command(
    OUTPUT "${_hydra3_build_info_always}"
    COMMAND ${CMAKE_COMMAND} -E true
)
add_custom_command(
    OUTPUT "${HYDRA3_BUILD_INFO_GEN}"
    DEPENDS "${_hydra3_build_info_always}"
    COMMAND ${HYDRA3_PYTHON3} "${CMAKE_SOURCE_DIR}/scripts/gen_build_info.py"
        --repo-dir "${CMAKE_SOURCE_DIR}"
        --out "${HYDRA3_BUILD_INFO_GEN}"
        --build-type "${CMAKE_BUILD_TYPE}"
        --cuda-archs "${HYDRA3_BUILD_INFO_CUDA_ARCHS}"
    COMMENT "Checking Hydra3 build provenance"
    VERBATIM
)

add_library(hydra3_build_info STATIC
    ${HYDRA3_BUILD_INFO_GEN}
)
target_compile_features(hydra3_build_info PUBLIC cxx_std_20)
target_compile_options(hydra3_build_info PRIVATE ${HYDRA3_CXX_WARNINGS})
# Keep build_info_gen.cpp as native ELF so ThinLTO cannot inline kGitDirty into .text
# across commits, preserving bit-identical semantic ELF hashes for sanitizer_cache.
if(MAHCU_THIN_LTO)
    target_compile_options(hydra3_build_info PRIVATE -fno-lto)
endif()

add_library(hydra3_host STATIC
    src/seed.cpp
    src/io_safetensors.cpp
    src/io_safetensors_parse.cpp
    src/io_safetensors_write.cpp
    src/io_corpus.cpp
    src/telemetry.cpp
    src/build_info.cpp
    src/checkpoint_meta.cpp
    src/cli_args.cpp
    src/ppo_cli_parse.cpp
    src/shared/v71_checkpoint_meta.cpp
)
target_include_directories(hydra3_host PUBLIC include)
target_include_directories(hydra3_host SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/mahcu/include ${CUDAToolkit_INCLUDE_DIRS})
target_compile_features(hydra3_host PUBLIC cxx_std_20)
target_link_libraries(hydra3_host PUBLIC Threads::Threads hydra3_build_info)
target_compile_options(hydra3_host PRIVATE ${HYDRA3_CXX_WARNINGS})
# Keep cold host I/O & metadata TUs as native ELF under ThinLTO so mold 3.0.0 never drops
# archive members pulled transitively through nvcc ELF archives (e.g. hydra3_v72_bc -> hydra3_nn).
if(MAHCU_THIN_LTO)
    target_compile_options(hydra3_host PRIVATE -fno-lto)
endif()

# Quarantined legacy v7.1 BC option parser (legacy BC CLI/tests only; not part of active host API).
add_library(hydra3_legacy_v71_bc_parse STATIC
    legacy/src/v71_bc_parse.cpp
)
target_include_directories(hydra3_legacy_v71_bc_parse PUBLIC include PRIVATE legacy/include)
target_include_directories(hydra3_legacy_v71_bc_parse SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/mahcu/include ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_features(hydra3_legacy_v71_bc_parse PUBLIC cxx_std_20)
target_link_libraries(hydra3_legacy_v71_bc_parse PUBLIC hydra3_host)
target_compile_options(hydra3_legacy_v71_bc_parse PRIVATE ${HYDRA3_CXX_WARNINGS})
if(MAHCU_THIN_LTO)
    target_compile_options(hydra3_legacy_v71_bc_parse PRIVATE -fno-lto)
endif()

# Quarantined legacy v7.0 PPO telemetry/JSON/manifest helpers (legacy CLI/tests only).
add_library(hydra3_legacy_ppo_telemetry STATIC
    legacy/src/ppo_telemetry_json.cpp
)
target_include_directories(hydra3_legacy_ppo_telemetry PUBLIC include PRIVATE src legacy/include)
target_include_directories(hydra3_legacy_ppo_telemetry SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/mahcu/include ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_features(hydra3_legacy_ppo_telemetry PUBLIC cxx_std_20)
target_link_libraries(hydra3_legacy_ppo_telemetry PUBLIC hydra3_host)
target_compile_options(hydra3_legacy_ppo_telemetry PRIVATE ${HYDRA3_CXX_WARNINGS})
if(MAHCU_THIN_LTO)
    target_compile_options(hydra3_legacy_ppo_telemetry PRIVATE -fno-lto)
endif()

add_library(hydra3_device_profile STATIC
    cuda/shared/device_profile.cu
)
target_include_directories(hydra3_device_profile PUBLIC include)
target_compile_features(hydra3_device_profile PUBLIC cxx_std_20)
target_link_libraries(hydra3_device_profile PUBLIC CUDA::cudart)
set_target_properties(hydra3_device_profile PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_device_profile PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
