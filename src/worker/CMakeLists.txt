# Linux: srup-worker, the program on the rented machine (PROTOCOL.md), its tests, and the engine's smoke test.
#
# In the main build (preset linux) it runs on the engine. On its own, without CUDA, it has the fake engine only
# (serve --fake), which is enough for every test:
#   cmake -S src/worker -B build/worker && cmake --build build/worker && ctest --test-dir build/worker
cmake_minimum_required(VERSION 3.26)

set(SRUP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    file(STRINGS ${SRUP_ROOT}/CMakeLists.txt SRUP_VERSION_LINE REGEX "^project\\(SRUpscale VERSION")
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" SRUP_VERSION "${SRUP_VERSION_LINE}")
    project(srup_worker VERSION ${SRUP_VERSION} LANGUAGES C CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
    set(SRUP_THIRD_PARTY ${SRUP_ROOT}/third_party)
endif()
include(${SRUP_ROOT}/cmake/libwebp.cmake)
include(${SRUP_ROOT}/cmake/libjpeg.cmake)
find_package(Threads REQUIRED)
set(SRUP_WORKER_FLAGS $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -ffp-contract=off>)

# The protocol without sockets, threads or CUDA: also for the application, so it stays free of Linux code.
add_library(srup_wire STATIC wire_json.cpp wire_frame.cpp wire_parts.cpp wire_jpeg.cpp
    ${SRUP_ROOT}/src/engine/$<IF:$<BOOL:${WIN32}>,hash.cpp,hash_linux.cpp>)
target_include_directories(srup_wire PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${SRUP_ROOT}/src/engine)
target_link_libraries(srup_wire PRIVATE webp srup_jpeg $<$<BOOL:${WIN32}>:bcrypt>)
target_compile_options(srup_wire PRIVATE ${SRUP_WORKER_FLAGS})

add_library(srup_worker_core STATIC worker.cpp server.cpp connection.cpp encode.cpp models.cpp fake_backend.cpp)
target_include_directories(srup_worker_core PUBLIC ${SRUP_ROOT}/include)
target_link_libraries(srup_worker_core PUBLIC srup_wire Threads::Threads)
target_compile_definitions(srup_worker_core PUBLIC SRUP_WORKER_VERSION="${PROJECT_VERSION}")
target_compile_options(srup_worker_core PRIVATE ${SRUP_WORKER_FLAGS})

add_executable(srup-worker main.cpp)
target_link_libraries(srup-worker PRIVATE srup_worker_core)
target_compile_options(srup-worker PRIVATE ${SRUP_WORKER_FLAGS})
if(TARGET srup_engine)
    target_sources(srup-worker PRIVATE engine_backend.cpp)
    target_compile_definitions(srup-worker PRIVATE SRUP_WORKER_ENGINE=1)
    target_link_libraries(srup-worker PRIVATE srup_engine)
    set_target_properties(srup-worker PROPERTIES LINKER_LANGUAGE CXX)

    # a small program that links the static engine and checks it
    add_executable(srup_smoke smoke.cpp)
    target_link_libraries(srup_smoke PRIVATE srup_engine)
    target_compile_options(srup_smoke PRIVATE ${SRUP_WORKER_FLAGS})
    set_target_properties(srup_smoke PROPERTIES LINKER_LANGUAGE CXX)
endif()

option(SRUP_WORKER_TESTS "Build the worker's tests (no GPU needed)" ON)
if(SRUP_WORKER_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
