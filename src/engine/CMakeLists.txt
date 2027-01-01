# Flags for the host compiler nvcc runs on .cu files
if(MSVC)
    set(SRUP_CUDA_HOST_PREPROC -Xcompiler=/Zc:preprocessor)
    set(SRUP_CUDA_HOST_FLAGS ${SRUP_CUDA_HOST_PREPROC} -Xcompiler=/utf-8)
else()
    # no fused multiply-add in host code, as the MSVC build (job.cpp)
    set(SRUP_CUDA_HOST_PREPROC -Xcompiler=-ffp-contract=off)
    set(SRUP_CUDA_HOST_FLAGS ${SRUP_CUDA_HOST_PREPROC})
endif()

set(SRUP_CUDA_FLAGS
    --expt-relaxed-constexpr
    --expt-extended-lambda
    -U__CUDA_NO_HALF_OPERATORS__
    -U__CUDA_NO_HALF_CONVERSIONS__
    -U__CUDA_NO_BFLOAT16_OPERATORS__
    -U__CUDA_NO_BFLOAT16_CONVERSIONS__
    -U__CUDA_NO_BFLOAT162_OPERATORS__
    -U__CUDA_NO_BFLOAT162_CONVERSIONS__
    ${SRUP_CUDA_HOST_FLAGS}
    --diag-suppress=177,186,550
)

add_library(srup_engine STATIC
    common.cpp
    json.cpp
    safetensors.cpp
    model_info.cpp
    device.cpp
    conv2d.cu
    kernels.cu
    vae.cpp
    vae_weights.cpp
    taef1.cpp
    taef1_kernels.cu
    dit.cpp
    adapter.cpp
    adapter_palette.cpp
    color_hold.cpp
    hint_hold.cpp
    adapter_pass.cpp
    adapter_fields.cpp
    film_grain.cpp
    dit_kernels.cu
    flash_kernels.cu
    flash_pipeline.cpp
    flash_pipeline_kernels.cu
    upscaler.cpp
    upscale_kernels.cu
    w8a8.cpp
    linear_backend.cpp
    int8_attention.cpp
    tiling.cpp
    area_plan.cpp
    seam_texture.cpp
    tile_tones.cpp
    match_tile.cpp
    finer_kernels.cu
    wavelet.cpp
    api_memory.cpp
    api_query.cpp
    api_engine.cpp
    api_tile.cpp
    api_merge.cpp
    whole_parts.cpp
    area_parts.cpp
    api_finer.cpp
    finer.cpp
    merge_kernels.cu
    api_color.cpp
    api_colorize.cpp
    colorize_apply.cpp
    api_adapter.cpp
    api_draw.cpp
    api_touch.cpp
    touch.cpp
    touch_move.cpp
    touch_lanes8.cpp
    stroke_colors.cpp
    adapter_strokes.cpp
    color_restore.cpp
    color_restore_kernels.cu
    api_skin.cpp
    skin_tones.cpp
    skin_finder.cpp
    skin_finder_kernels.cu
    api_selection.cpp
    selection_net.cpp
    selection_net_kernels.cu
    api_sky.cpp
    sky_net.cpp
    sky_net_kernels.cu
    api_card.cpp
    soft_mix.cpp
    soft_kernels.cu
    color_match.cpp
    match_kernels.cu
    blend_kernels.cu
    blend_card.cpp
    job_card.cpp
    between_blur.cpp
    between_kernels.cu
    picture_resize.cpp
    picture_resize_kernels.cu
    finish_card.cpp
    finish_masks.cpp
    finish_paint.cpp
    finish_kernels.cu
    job.cpp
)
# Platform code. Image files, metadata and records are for the application and the command-line program; the engine of the
# remote worker on Linux does without them, and without the libraries they need.
if(WIN32)
    target_sources(srup_engine PRIVATE platform_win.cpp hash.cpp image_io.cpp image_write.cpp png_write_win.cpp)
else()
    target_sources(srup_engine PRIVATE platform_linux.cpp hash_linux.cpp)
endif()
if(WIN32 OR SRUP_CLI)
    target_sources(srup_engine PRIVATE
        image_load.cpp
        image_color.cpp
        image_encode.cpp
        ai_mark.cpp
        metadata.cpp
        record.cpp
        record_xmp.cpp
        record_json.cpp)
    # libwebp: its headers for the image files only (a static library passes the link on to the DLL and the CLI)
    target_link_libraries(srup_engine PRIVATE webp)
else()
    target_sources(srup_engine PRIVATE image_load_none.cpp)
endif()
if(SRUP_CLI AND NOT WIN32)
    # The system's libraries, not the submodule libjpeg-turbo: libtiff uses the system's own.
    find_package(PNG REQUIRED)
    find_package(ZLIB REQUIRED)
    find_package(JPEG REQUIRED)
    find_package(TIFF REQUIRED)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(LCMS2 REQUIRED IMPORTED_TARGET lcms2)
    target_sources(srup_engine PRIVATE image_io_linux.cpp image_write_linux.cpp)
    target_link_libraries(srup_engine PRIVATE PNG::PNG ZLIB::ZLIB JPEG::JPEG TIFF::TIFF PkgConfig::LCMS2)
endif()

# The earlier colour methods (old_color.h). The definition is for the C++ sources only: in the CUDA files it would change
# nothing, and in the kernel libraries below the key of the kernel cache.
if(SRUP_OLD_COLOR)
    target_sources(srup_engine PRIVATE adapter_colorize.cpp api_colorize_model.cpp colorize.cpp colorize_kernels.cu)
else()
    target_sources(srup_engine PRIVATE api_old_color_off.cpp)
endif()
target_compile_definitions(srup_engine PUBLIC $<$<COMPILE_LANGUAGE:CXX>:SRUP_OLD_COLOR=$<BOOL:${SRUP_OLD_COLOR}>>)

if(SRUP_FLASH_ATTENTION)
    # FlashAttention-2 forward, built from the pinned flash-attention sources with comfy-kitchen's
    # small ATen shims (flash_compat) so that no PyTorch headers are needed.
    add_library(srup_flash2 OBJECT vendor/flash2_fwd_hdim128_bf16.cu)
    target_include_directories(srup_flash2 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${SRUP_THIRD_PARTY}/flash-attention/csrc/flash_attn/src
        ${SRUP_THIRD_PARTY}/comfy-kitchen/comfy_kitchen/backends/cuda/flash_compat
        ${CUTLASS_DIR}/include)
    target_compile_options(srup_flash2 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} --use_fast_math -O3>)
    srup_link_kernel_objects(srup_flash2 srup_engine)
    target_compile_definitions(srup_engine PUBLIC SRUP_HAVE_FLASH2=1)
endif()

if(SRUP_INT8)
    # INT8 ConvRot linears: comfy-kitchen's activation quantizer and CUTLASS INT8 GEMM, compiled unchanged from
    # the pinned submodule with the compiler flags of comfy-kitchen's own build (fast math), so that the
    # kernels compute what the reference's wheel computes. comfy-kitchen's fast TMA quantizer is added below
    # (SRUP_CONVROT_FAST); its results are byte-identical to the standard quantizer's.
    set(CK_CUDA ${SRUP_THIRD_PARTY}/comfy-kitchen/comfy_kitchen/backends/cuda)
    # INT8 attention (--attention int8): comfy-kitchen's SageAttention quantizers and kernel launcher
    add_library(srup_ck_int8 OBJECT ${CK_CUDA}/ops/int8_linear.cu ${CK_CUDA}/ops/cutlass_gemm_int8.cu
        ${CK_CUDA}/sage_attention/quant_qk_int8.cu ${CK_CUDA}/sage_attention/quant_v_int8.cu
        ${CK_CUDA}/sage_attention/sage_attn_launcher.cu)
    target_include_directories(srup_ck_int8 PRIVATE ${CK_CUDA} ${CK_CUDA}/sage_attention ${CUTLASS_DIR}/include
        ${CUTLASS_DIR}/tools/util/include)
    target_compile_definitions(srup_ck_int8 PRIVATE COMFY_HAVE_CUTLASS)
    set(CK_NVCC_FLAGS
        -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__
        -U__CUDA_NO_BFLOAT16_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__
        -U__CUDA_NO_BFLOAT162_OPERATORS__ -U__CUDA_NO_BFLOAT162_CONVERSIONS__
        --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
        ${SRUP_CUDA_HOST_PREPROC} --diag-suppress=177 -O3)
    target_compile_options(srup_ck_int8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>)
    if(SRUP_CONVROT_FAST)
        # comfy-kitchen's fast ConvRot quantizer for rows of 3072 to 16384 columns, built as its own CMakeLists.txt
        # builds it (int8_linear.cu a second time with COMFY_BUILD_CONVROT_FAST; the standard quantizer dispatches to
        # it) but with the RTX 50 image made from the sm_89 code (cp.async loads, scalar arithmetic) instead of
        # sm_120a's: there the TMA load compiles to a driver syscall that needs 13 KB of stack per thread, and the
        # driver then reserves that for every thread the GPU holds (3.1 GiB on an RTX 5090, kept until the process
        # ends). The paths give the same bits.
        add_library(srup_ck_convrot_fast OBJECT ${CK_CUDA}/ops/int8_linear.cu)
        set_target_properties(srup_ck_convrot_fast PROPERTIES CUDA_ARCHITECTURES "86-real;89-real")
        target_compile_definitions(srup_ck_convrot_fast PRIVATE COMFY_BUILD_CONVROT_FAST
            "COMFY_CONVROT_CCS=86\\,89\\,120")
        target_include_directories(srup_ck_convrot_fast PRIVATE ${CK_CUDA})
        target_compile_options(srup_ck_convrot_fast PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>
            $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_89$<COMMA>code=sm_120>)
        target_compile_definitions(srup_ck_int8 PRIVATE COMFY_HAVE_CONVROT_BF16)
        srup_link_kernel_objects(srup_ck_convrot_fast srup_engine)
    endif()
    srup_link_kernel_objects(srup_ck_int8 srup_engine)
    # The feed-forward input GEMM with the exact-erf GELU in its epilogue (w8a8_gelu.cu): comfy-kitchen's GEMM and
    # visitor tree with one node more, built with the same flags as comfy-kitchen's GEMM
    add_library(srup_w8a8_gelu OBJECT w8a8_gelu.cu)
    target_include_directories(srup_w8a8_gelu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CK_CUDA}/ops
        ${CUTLASS_DIR}/include ${CUTLASS_DIR}/tools/util/include)
    target_compile_options(srup_w8a8_gelu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>)
    srup_link_kernel_objects(srup_w8a8_gelu srup_engine)
    target_compile_definitions(srup_engine PUBLIC SRUP_HAVE_INT8=1)
endif()

# Every matrix multiply on CUTLASS (gemm.cu: the general GEMM and the transformer's per-tile linears), its own object
# so that it compiles in parallel with the engine's other CUDA files
add_library(srup_gemm OBJECT gemm.cu)
target_include_directories(srup_gemm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CUTLASS_DIR}/include)
target_compile_options(srup_gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
srup_link_kernel_objects(srup_gemm srup_engine)

# Memory-efficient attention (the kernel behind PyTorch's SDPA "efficient" backend), compiled from CUTLASS
# example 41 in the pinned submodule; its own include directory keeps the example's header names apart.
add_library(srup_mea OBJECT mea_attention.cu)
target_include_directories(srup_mea PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUTLASS_DIR}/examples/41_fused_multi_head_attention
    ${CUTLASS_DIR}/include)
target_compile_options(srup_mea PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
target_compile_definitions(srup_mea PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
srup_link_kernel_objects(srup_mea srup_engine)

target_include_directories(srup_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_include_directories(srup_engine PRIVATE ${CUTLASS_DIR}/include ${CUTLASS_DIR}/tools/util/include)
if(WIN32)
    target_link_libraries(srup_engine PUBLIC CUDA::cudart_static windowscodecs ole32 mscms bcrypt)
    target_compile_definitions(srup_engine PUBLIC UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN SRUP_STATIC)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(srup_engine PUBLIC CUDA::cudart_static Threads::Threads ${CMAKE_DL_LIBS})
    target_compile_definitions(srup_engine PUBLIC SRUP_STATIC)
endif()
# Test-only switches (the environment variable SRUP_TEST_NO_MEMORY_CHECK): on in the dev preset, never in a release.
option(SRUP_TEST_SWITCHES "Compile the test-only environment switches into the engine" OFF)
if(SRUP_TEST_SWITCHES)
    set_source_files_properties(device.cpp PROPERTIES COMPILE_DEFINITIONS SRUP_TEST_SWITCHES=1)
endif()
# For processors with AVX2 alone; TouchMove::eight asks for it.
if(MSVC)
    set_source_files_properties(touch_lanes8.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
else()
    set_source_files_properties(touch_lanes8.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
endif()
target_compile_definitions(srup_engine PRIVATE SRUP_VERSION_STRING="${PROJECT_VERSION}")
target_compile_options(srup_engine PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4 /utf-8 /permissive- /Zc:__cplusplus>
    $<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wall -Wextra -ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
set_target_properties(srup_engine PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
