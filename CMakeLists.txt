cmake_minimum_required(VERSION 3.20)
project(shard VERSION 0.6.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SHARD_BUILD_WORKER "Build the llama.cpp-backed inference worker" ON)
option(SHARD_BUILD_TESTS "Build Shard tests" ON)
option(SHARD_ENABLE_CUDA "Build the worker with CUDA offload" OFF)
set(SHARD_CUDA_ARCHITECTURES "120" CACHE STRING
    "CUDA architectures for the worker (Blackwell is 120)")

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)

add_library(shard_common
    common/protocol.cpp
    common/network.cpp
    common/partition.cpp
    common/tls.cpp
)
target_include_directories(shard_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(shard_common PUBLIC Threads::Threads OpenSSL::SSL OpenSSL::Crypto)
target_compile_options(shard_common PRIVATE -Wall -Wextra -Wpedantic)

add_executable(shard-coordinator coordinator/main.cpp)
add_library(shard_coordinator
    coordinator/registry.cpp
    coordinator/registration.cpp
    coordinator/scheduler.cpp
    coordinator/session_journal.cpp
    coordinator/pipeline_jobs.cpp
)
target_include_directories(shard_coordinator PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(shard_coordinator PUBLIC shard_common)
target_compile_options(shard_coordinator PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(shard-coordinator PRIVATE shard_coordinator)
target_compile_options(shard-coordinator PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS shard-coordinator RUNTIME DESTINATION bin)
install(PROGRAMS scripts/generate-dev-certs.sh
    DESTINATION bin
    RENAME shard-generate-dev-certs)
install(FILES README.md LICENSE DESTINATION share/doc/shard)
install(FILES docs/validation.md DESTINATION share/doc/shard/docs)
install(FILES docs/gpu-validation.md DESTINATION share/doc/shard/docs)
install(FILES docs/pipeline-validation.md DESTINATION share/doc/shard/docs)
install(FILES docs/fault-tolerance.md DESTINATION share/doc/shard/docs)
install(FILES docs/multi-host-validation.md DESTINATION share/doc/shard/docs)

if(SHARD_BUILD_WORKER)
    set(LLAMA_CPP_SOURCE "$ENV{LLAMA_CPP_SOURCE}" CACHE PATH
        "Path to the pinned llama.cpp source tree")
    if(NOT LLAMA_CPP_SOURCE OR NOT EXISTS "${LLAMA_CPP_SOURCE}/CMakeLists.txt")
        message(FATAL_ERROR
            "llama.cpp source not found. Enter `nix develop` or pass "
            "-DLLAMA_CPP_SOURCE=/path/to/llama.cpp. For protocol-only builds, "
            "pass -DSHARD_BUILD_WORKER=OFF.")
    endif()

    # The pipeline engine needs layer-range and hidden-state hooks. Apply the
    # vendored patch to a writable copy when the source is still upstream.
    set(SHARD_LLAMA_SOURCE "${LLAMA_CPP_SOURCE}")
    file(READ "${LLAMA_CPP_SOURCE}/include/llama.h" SHARD_LLAMA_HEADER)
    if(NOT SHARD_LLAMA_HEADER MATCHES "pipeline_first_layer")
        set(SHARD_LLAMA_PATCHED "${CMAKE_BINARY_DIR}/llama-patched")
        message(STATUS "Applying llama pipeline patch to ${SHARD_LLAMA_PATCHED}")
        file(REMOVE_RECURSE "${SHARD_LLAMA_PATCHED}")
        file(COPY "${LLAMA_CPP_SOURCE}/" DESTINATION "${SHARD_LLAMA_PATCHED}")
        execute_process(COMMAND chmod -R u+w "${SHARD_LLAMA_PATCHED}")
        execute_process(
            COMMAND patch -p1 -d "${SHARD_LLAMA_PATCHED}"
            INPUT_FILE "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-pipeline.patch"
            RESULT_VARIABLE SHARD_PATCH_RESULT)
        if(NOT SHARD_PATCH_RESULT EQUAL 0)
            message(FATAL_ERROR
                "Could not apply patches/llama-pipeline.patch to llama.cpp")
        endif()
        set(SHARD_LLAMA_SOURCE "${SHARD_LLAMA_PATCHED}")
    endif()

    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(SHARD_ENABLE_CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(GGML_CUDA ON CACHE BOOL "" FORCE)
        if(NOT CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "${SHARD_CUDA_ARCHITECTURES}"
                CACHE STRING "" FORCE)
        endif()
    endif()
    add_subdirectory("${SHARD_LLAMA_SOURCE}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)

    add_executable(shard-worker
        worker/main.cpp
        worker/options.cpp
        worker/inference.cpp
        worker/pipeline.cpp
    )
    target_link_libraries(shard-worker PRIVATE shard_common llama)
    target_compile_options(shard-worker PRIVATE -Wall -Wextra -Wpedantic)
    install(TARGETS shard-worker RUNTIME DESTINATION bin)
endif()
if(SHARD_BUILD_TESTS)
    enable_testing()

    add_executable(protocol-tests tests/protocol_test.cpp)
    target_link_libraries(protocol-tests PRIVATE shard_common)
    target_compile_options(protocol-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME protocol COMMAND protocol-tests)

    add_executable(partition-tests tests/partition_test.cpp)
    target_link_libraries(partition-tests PRIVATE shard_common)
    target_compile_options(partition-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME partition COMMAND partition-tests)

    add_executable(network-tests tests/network_test.cpp)
    target_link_libraries(network-tests PRIVATE shard_common)
    target_compile_options(network-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME network COMMAND network-tests)

    add_executable(worker-options-tests tests/worker_options_test.cpp worker/options.cpp)
    target_link_libraries(worker-options-tests PRIVATE shard_common)
    target_compile_options(worker-options-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME worker-options COMMAND worker-options-tests)

    add_executable(pipeline-protocol-tests tests/pipeline_protocol_test.cpp)
    target_link_libraries(pipeline-protocol-tests PRIVATE shard_common)
    target_compile_options(pipeline-protocol-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME pipeline-protocol COMMAND pipeline-protocol-tests)

    if(SHARD_BUILD_WORKER AND NOT SHARD_ENABLE_CUDA)
        add_executable(inference-guard-tests
            tests/inference_guard_test.cpp
            worker/inference.cpp)
        target_link_libraries(inference-guard-tests PRIVATE shard_common llama)
        target_compile_options(inference-guard-tests PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME inference-guard COMMAND inference-guard-tests)
        set_tests_properties(inference-guard PROPERTIES TIMEOUT 10)
    endif()

    add_executable(registry-tests tests/registry_test.cpp)
    target_link_libraries(registry-tests PRIVATE shard_coordinator)
    target_compile_options(registry-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME registry COMMAND registry-tests)

    add_executable(scheduler-tests tests/scheduler_test.cpp)
    target_link_libraries(scheduler-tests PRIVATE shard_coordinator)
    target_compile_options(scheduler-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME scheduler COMMAND scheduler-tests)

    add_executable(session-journal-tests tests/session_journal_test.cpp)
    target_link_libraries(session-journal-tests PRIVATE shard_coordinator)
    target_compile_options(session-journal-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME session-journal COMMAND session-journal-tests)

    add_executable(pipeline-jobs-tests tests/pipeline_jobs_test.cpp)
    target_link_libraries(pipeline-jobs-tests PRIVATE shard_coordinator)
    target_compile_options(pipeline-jobs-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME pipeline-jobs COMMAND pipeline-jobs-tests)

    add_executable(tls-tests tests/tls_test.cpp)
    target_link_libraries(tls-tests PRIVATE shard_common)
    target_compile_options(tls-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME tls-certificates
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate-dev-certs.sh
            ${CMAKE_CURRENT_BINARY_DIR}/test-certs)
    set_tests_properties(tls-certificates PROPERTIES FIXTURES_SETUP tls_certificates)
    add_test(NAME tls COMMAND tls-tests ${CMAKE_CURRENT_BINARY_DIR}/test-certs)
    set_tests_properties(tls PROPERTIES FIXTURES_REQUIRED tls_certificates)

    add_executable(registration-tests tests/registration_test.cpp)
    target_link_libraries(registration-tests PRIVATE shard_coordinator)
    target_compile_options(registration-tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME registration
        COMMAND registration-tests ${CMAKE_CURRENT_BINARY_DIR}/test-certs)
    set_tests_properties(registration PROPERTIES FIXTURES_REQUIRED tls_certificates)

    set_tests_properties(protocol partition network worker-options pipeline-protocol registry scheduler session-journal pipeline-jobs tls-certificates tls registration
        PROPERTIES TIMEOUT 10)
endif()
