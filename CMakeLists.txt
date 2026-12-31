cmake_minimum_required(VERSION 3.26)

# RTX 30 (8.6), RTX 40 (8.9), RTX 50 (12.0), unless the configure names its own (a preset, -D or CUDAARCHS). Set before
# project(), which otherwise fills in the CUDA compiler's own default (sm_52 before CUDA 13, sm_75 from it), on which
# the FlashAttention and INT8 kernels do not build.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
endif()

project(SRUpscale VERSION 0.6.1 LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(SRUP_FLASH_ATTENTION "Build the FlashAttention-2 forward kernel" ON)
option(SRUP_INT8 "Build the fused INT8 ConvRot path (comfy-kitchen kernels)" ON)
option(SRUP_OLD_COLOR "Build the earlier color methods too, for comparison: coloring after the upscale, the LoRA adapters of that time, DDColor, the small color models" OFF)
option(SRUP_CLI "Linux: build the command-line program (needs libpng, libjpeg-turbo, libtiff and LittleCMS), not the remote worker" OFF)
option(SRUP_CONVROT_FAST "With SRUP_INT8: comfy-kitchen's fast ConvRot quantizer for rows of 3072 to 16384 columns" ON)

find_package(CUDAToolkit 12.8 REQUIRED)

set(SRUP_THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
set(CUTLASS_DIR ${SRUP_THIRD_PARTY}/cutlass)
if(NOT EXISTS ${CUTLASS_DIR}/include/cutlass/cutlass.h)
    message(FATAL_ERROR "CUTLASS not found. Run: git submodule update --init third_party/cutlass third_party/flash-attention third_party/comfy-kitchen third_party/libwebp third_party/libjpeg-turbo")
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# Optional cache of the prebuilt CUDA kernel objects (SRUP_KERNEL_CACHE_DIR); off when the variable is empty
include(cmake/KernelCache.cmake)

if(WIN32 OR SRUP_CLI)
    # libwebp for lossless WebP output
    include(cmake/libwebp.cmake)
    # FFmpeg (LGPL, shared, on Windows delay-loaded) for the video module
    include(cmake/ffmpeg.cmake)
endif()

add_subdirectory(src/engine)
if(WIN32)
    add_subdirectory(src/dll)
    add_subdirectory(src/video)
    add_subdirectory(src/cli)
elseif(SRUP_CLI)
    add_subdirectory(src/video)
    add_subdirectory(src/cli)  # Linux: the static engine with image files, and the command-line program on it
else()
    add_subdirectory(src/worker)  # Linux: the static engine, the remote worker on it, and their tests
endif()

# The deliverable folder, filled by the release preset: the command-line program and the licence texts at the top, the engine DLL in res\ beside the desktop application (src\app\build-app.cmd puts
# the application there and its launcher at the top). Whatever else is there (the application's files, settings, models) is left alone; package_release makes the archive from it, leaving out settings, logs
# and the models folder.
set(SRUP_RELEASE_DIR "" CACHE PATH "Folder to fill with the release files; empty for none")
if(SRUP_RELEASE_DIR)
    # the built-in colour models: the one that tells Auto whether a photo is faded; for comparison also those that restore
    # the colours themselves, and the colorizers (435 MiB each, git-ignored like every large model) when the checkout has them
    set(SRUP_COLOR_COPY copy_if_different "${CMAKE_SOURCE_DIR}/assets/color/faded-prints-1.safetensors")
    if(SRUP_OLD_COLOR)
        set(SRUP_COLOR_COPY copy_directory_if_different "${CMAKE_SOURCE_DIR}/assets/color")
    endif()
    set(SRUP_COLORIZE_COPY "")
    if(SRUP_OLD_COLOR AND EXISTS "${CMAKE_SOURCE_DIR}/assets/colorize")
        set(SRUP_COLORIZE_COPY COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/assets/colorize" "${SRUP_RELEASE_DIR}/res/colorize")
    endif()
    # The selection model is too large for the repository. build.cmd package fetches it (cmake/fetch-selection.ps1); other builds take the
    # copy that is there already, if any, and need none.
    set(SRUP_SELECTION "${CMAKE_SOURCE_DIR}/build/selection/selection-1.safetensors")
    set(SRUP_SELECTION_COPY COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SRUP_SELECTION}" "${SRUP_RELEASE_DIR}/res/selection")
    set(SRUP_SELECTION_THERE "")
    if(EXISTS "${SRUP_SELECTION}")
        set(SRUP_SELECTION_THERE ${SRUP_SELECTION_COPY})
    else()
        message(STATUS "The selection model is not in build/selection, so this build does not add it to the release folder (cmake/fetch-selection.ps1 gets it)")
    endif()
    add_custom_target(release_folder ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SRUP_RELEASE_DIR}"
        # earlier builds shipped cuBLASLt; the engine no longer uses it, so a copy left from them is removed
        COMMAND ${CMAKE_COMMAND} -E rm -f "${SRUP_RELEASE_DIR}/cublasLt64_${CUDAToolkit_VERSION_MAJOR}.dll"
        # the engine DLL used to sit at the top level; now it is in res\ only
        COMMAND ${CMAKE_COMMAND} -E rm -f "${SRUP_RELEASE_DIR}/srupengine.dll"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SRUP_RELEASE_DIR}/res/color" "${SRUP_RELEASE_DIR}/res/skin" "${SRUP_RELEASE_DIR}/res/faces" "${SRUP_RELEASE_DIR}/res/selection"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:srupengine>" "${SRUP_RELEASE_DIR}/res"
        COMMAND ${CMAKE_COMMAND} -E ${SRUP_COLOR_COPY} "${SRUP_RELEASE_DIR}/res/color"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/assets/skin/skin-1.safetensors" "${SRUP_RELEASE_DIR}/res/skin" # finds skin, for Skin tones
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/assets/faces/faces-1.safetensors" "${SRUP_RELEASE_DIR}/res/faces" # finds faces, for Rebuild small faces
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/assets/selection/sky-1.safetensors" "${SRUP_RELEASE_DIR}/res/selection" # finds the sky, for Fill
        ${SRUP_SELECTION_THERE}
        ${SRUP_COLORIZE_COPY}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:srupscale>"
                "${CMAKE_SOURCE_DIR}/LICENSE" "${CMAKE_SOURCE_DIR}/THIRD_PARTY_NOTICES.md" "${CMAKE_SOURCE_DIR}/README.md"
                "${CMAKE_SOURCE_DIR}/COLORIZE.md" "${CMAKE_SOURCE_DIR}/RESTORE.md" "${CMAKE_SOURCE_DIR}/TRAIN.md" "${CMAKE_SOURCE_DIR}/VIDEO.md"
                "${CMAKE_SOURCE_DIR}/SR Upscale test mode.cmd" "${SRUP_RELEASE_DIR}"
        # the README's pictures, at the same relative path as in the repository
        COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/img" "${SRUP_RELEASE_DIR}/img"
        DEPENDS srupscale srupengine
        VERBATIM)
    add_custom_target(package_release
        COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File "${CMAKE_SOURCE_DIR}/cmake/fetch-selection.ps1"
        ${SRUP_SELECTION_COPY}
        COMMAND ${CMAKE_COMMAND} -DSRC=${SRUP_RELEASE_DIR} -DOUT_DIR=${CMAKE_BINARY_DIR}/package
                -DOLD_COLOR=${SRUP_OLD_COLOR} -DSIGNALS=${CMAKE_SOURCE_DIR}/assets/signals
                -DNAME=SR-Upscale-${PROJECT_VERSION}-win-x64 -P ${CMAKE_SOURCE_DIR}/cmake/package.cmake
        DEPENDS release_folder
        VERBATIM)
endif()
if(WIN32 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/apihost/CMakeLists.txt)
    add_subdirectory(tests/apihost)
endif()
if(WIN32 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/video/CMakeLists.txt)
    add_subdirectory(tests/video)
endif()
# Unit tests that need no GPU (tests/unit); run them with ctest from the build folder
option(SRUP_TESTS "Build the unit tests in tests/unit" OFF)
if(SRUP_TESTS)
    enable_testing()
    add_subdirectory(tests/unit)
endif()
