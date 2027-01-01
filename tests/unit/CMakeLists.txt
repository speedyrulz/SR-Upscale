# Unit tests that need no GPU.
#
# srup_unit_cpu: the plain C++ logic of the app and the engine (test_cpu_*.cpp), compiled from their sources without
# the CUDA compiler, so that it builds on its own on any Windows machine with Visual Studio:
#   tests\unit\run.cmd        (finds Visual Studio, then configures, builds and runs it in build\unit)
# The pull-request workflow (.github/workflows/tests.yml) runs exactly that.
#
# srup_unit_api: the engine's C API on the CPU (test_api_*.cpp: image loading, tile grids, model file checks) and the video
# module (test_video_*.cpp), linked with their libraries. Built only inside the main build with SRUP_TESTS=ON (on in the dev and ci presets), which needs the
# CUDA toolkit to compile the engine; it runs on any machine, a GPU is not used.
cmake_minimum_required(VERSION 3.26)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(srup_unit LANGUAGES C CXX) # C: libwebp, libjpeg-turbo
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    enable_testing()
endif()

set(SRUP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)

if(NOT WIN32)
    # Linux, inside the build of the command-line program (preset linux-cli with SRUP_TESTS=ON): the tests of srup_unit_api, those of
    # the metadata and of what is this system's own. srup_unit_cpu is the application's and stays on Windows.
    file(GLOB SRUP_LINUX_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_api_*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/test_linux_*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/test_video_*.cpp)
    add_executable(srup_unit_linux main.cpp ${SRUP_LINUX_TESTS} test_cpu_xmp.cpp test_cpu_redeyes.cpp test_cpu_imageops.cpp
        ${SRUP_ROOT}/src/cli/os_linux.cpp)
    foreach(_name IN LISTS SRUP_CLI_APP_SOURCES)
        target_sources(srup_unit_linux PRIVATE ${_name})
    endforeach()
    set_source_files_properties(${SRUP_ROOT}/src/app/FaceLanes8.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    target_include_directories(srup_unit_linux PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SRUP_ROOT}/include ${SRUP_ROOT}/src/engine ${SRUP_ROOT}/src/app)
    target_compile_definitions(srup_unit_linux PRIVATE SRUP_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
    target_compile_options(srup_unit_linux PRIVATE -ffp-contract=off)
    find_package(PNG REQUIRED)
    find_package(JPEG REQUIRED)
    find_package(TIFF REQUIRED)
    target_link_libraries(srup_unit_linux PRIVATE srup_engine srup_video PNG::PNG JPEG::JPEG TIFF::TIFF webp)
    target_link_options(srup_unit_linux PRIVATE LINKER:--exclude-libs,ALL)
    set_target_properties(srup_unit_linux PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME srup_unit_linux COMMAND srup_unit_linux)
    return()
endif()

if(NOT TARGET webp) # the main build has it already
    set(SRUP_THIRD_PARTY ${SRUP_ROOT}/third_party)
    include(${SRUP_ROOT}/cmake/libwebp.cmake)
endif()
include(${SRUP_ROOT}/cmake/libjpeg.cmake)

file(GLOB SRUP_CPU_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_cpu_*.cpp)
add_executable(srup_unit_cpu
    main.cpp
    ${SRUP_CPU_TESTS}
    # engine sources that need no CUDA
    ${SRUP_ROOT}/src/engine/json.cpp
    ${SRUP_ROOT}/src/engine/record_json.cpp
    ${SRUP_ROOT}/src/engine/ai_mark.cpp
    ${SRUP_ROOT}/src/engine/metadata.cpp
    ${SRUP_ROOT}/src/engine/record_xmp.cpp
    ${SRUP_ROOT}/src/engine/hash.cpp
    ${SRUP_ROOT}/src/engine/area_plan.cpp
    # the worker protocol, shared with the application
    ${SRUP_ROOT}/src/worker/wire_json.cpp
    ${SRUP_ROOT}/src/worker/wire_frame.cpp
    ${SRUP_ROOT}/src/worker/wire_parts.cpp
    ${SRUP_ROOT}/src/worker/wire_jpeg.cpp
    # app sources that need no WinRT (compiled the way SRUpscale.vcxproj compiles them)
    ${SRUP_ROOT}/src/app/Settings.cpp
    ${SRUP_ROOT}/src/app/Engine.cpp
    ${SRUP_ROOT}/src/app/ImageOps.cpp
    ${SRUP_ROOT}/src/app/Compose.cpp
    ${SRUP_ROOT}/src/app/Adapters.cpp
    ${SRUP_ROOT}/src/app/Blur.cpp
    ${SRUP_ROOT}/src/app/Buckets.cpp
    ${SRUP_ROOT}/src/app/ColorMatch.cpp
    ${SRUP_ROOT}/src/app/Colorize.cpp
    ${SRUP_ROOT}/src/app/FaceFinder.cpp
    ${SRUP_ROOT}/src/app/FaceFinish.cpp
    ${SRUP_ROOT}/src/app/FaceLanes.cpp
    ${SRUP_ROOT}/src/app/FaceLanes8.cpp
    ${SRUP_ROOT}/src/app/FaceRules.cpp
    ${SRUP_ROOT}/src/app/FillBorder.cpp
    ${SRUP_ROOT}/src/app/FillGrow.cpp
    ${SRUP_ROOT}/src/app/FillSky.cpp
    ${SRUP_ROOT}/src/app/GrayStrokes.cpp
    ${SRUP_ROOT}/src/app/Grey.cpp
    ${SRUP_ROOT}/src/app/LayBack.cpp
    ${SRUP_ROOT}/src/app/Measures.cpp
    ${SRUP_ROOT}/src/app/ObjectFinder.cpp
    ${SRUP_ROOT}/src/app/OutputSize.cpp
    ${SRUP_ROOT}/src/app/Redraw.cpp
    ${SRUP_ROOT}/src/app/RedrawLayer.cpp
    ${SRUP_ROOT}/src/app/RedrawRun.cpp
    ${SRUP_ROOT}/src/app/SelectionModel.cpp
    ${SRUP_ROOT}/src/app/SmallFaces.cpp
    ${SRUP_ROOT}/src/app/SoftCard.cpp
    ${SRUP_ROOT}/src/app/SoftLayer.cpp
    ${SRUP_ROOT}/src/app/SoftParts.cpp
    ${SRUP_ROOT}/src/app/SoftRun.cpp
    ${SRUP_ROOT}/src/app/SoftSteps.cpp
    ${SRUP_ROOT}/src/app/TileJoin.cpp
    ${SRUP_ROOT}/src/app/RedEyes.cpp
    ${SRUP_ROOT}/src/app/StrokesOnGrey.cpp
    ${SRUP_ROOT}/src/app/StrokeWishes.cpp
    ${SRUP_ROOT}/src/app/TouchMerge.cpp
    ${SRUP_ROOT}/src/app/TouchPanel.cpp
    ${SRUP_ROOT}/src/app/TouchPicture.cpp
    ${SRUP_ROOT}/src/app/TouchRecord.cpp
    ${SRUP_ROOT}/src/app/TouchRules.cpp
    ${SRUP_ROOT}/src/app/TouchUp.cpp
    ${SRUP_ROOT}/src/app/TouchView.cpp
    ${SRUP_ROOT}/src/app/TrueSize.cpp
    ${SRUP_ROOT}/src/app/Ultra.cpp
    ${SRUP_ROOT}/src/app/ImageDecode.cpp
    ${SRUP_ROOT}/src/app/Sizes.cpp
    ${SRUP_ROOT}/src/app/EngineApi.cpp
    ${SRUP_ROOT}/src/app/EngineBridge.cpp
    ${SRUP_ROOT}/src/app/CrashLog.cpp
    ${SRUP_ROOT}/src/app/Gpus.cpp
    ${SRUP_ROOT}/src/app/Restore.cpp
    ${SRUP_ROOT}/src/app/Progress.cpp
    ${SRUP_ROOT}/src/app/VideoPlayer.cpp
    ${SRUP_ROOT}/src/app/SendTo.cpp
    ${SRUP_ROOT}/src/app/Queue.cpp
    ${SRUP_ROOT}/src/app/ResultNames.cpp
    ${SRUP_ROOT}/src/app/TreeCopy.cpp
    ${SRUP_ROOT}/src/app/Downloader.cpp
    ${SRUP_ROOT}/src/app/Vast.cpp
    ${SRUP_ROOT}/src/app/VastWin.cpp
    ${SRUP_ROOT}/src/app/RemoteSession.cpp
    ${SRUP_ROOT}/src/app/RemoteRun.cpp
    ${SRUP_ROOT}/src/app/RunRecord.cpp
    ${SRUP_ROOT}/src/app/SshLink.cpp
    ${SRUP_ROOT}/src/app/RemotePlan.cpp
    ${SRUP_ROOT}/src/app/RunPipeline.cpp
    ${SRUP_ROOT}/src/app/SplitRun.cpp
    ${SRUP_ROOT}/src/app/RemoteImport.cpp
    ${SRUP_ROOT}/src/app/RemoteFake.cpp)
set_source_files_properties(${SRUP_ROOT}/src/app/FaceLanes8.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2) # called only where the processor has it
# These call the engine by name; EngineBridge.cpp stands for it, as in the app. No test here has an engine for them.
set_source_files_properties(
    ${SRUP_ROOT}/src/app/EngineBridge.cpp
    ${SRUP_ROOT}/src/app/ColorMatch.cpp
    ${SRUP_ROOT}/src/app/SoftCard.cpp
    ${SRUP_ROOT}/src/app/SoftSteps.cpp
    ${SRUP_ROOT}/src/app/SoftLayer.cpp
    ${SRUP_ROOT}/src/app/TileJoin.cpp
    PROPERTIES COMPILE_DEFINITIONS SRUP_STATIC)
target_include_directories(srup_unit_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SRUP_ROOT}/include ${SRUP_ROOT}/src/engine
                                                 ${SRUP_ROOT}/src/app)
file(TO_CMAKE_PATH "${SRUP_ROOT}/src/app/Strings/en-US/Resources.resw" SRUP_RESOURCES_RESW) # test_cpu_remoteplan.cpp
target_compile_definitions(srup_unit_cpu PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE
                                                 SRUP_RESOURCES_RESW="${SRUP_RESOURCES_RESW}")
target_compile_options(srup_unit_cpu PRIVATE /utf-8 /permissive- /W3)
target_link_libraries(srup_unit_cpu PRIVATE webp srup_jpeg bcrypt shlwapi winhttp advapi32 ws2_32 ole32 windowscodecs propsys)
add_test(NAME srup_unit_cpu COMMAND srup_unit_cpu)

# The app's side of the video module, compiled only: without FFmpeg and the module's library, the App workflow builds
# the app with the test backend in its place, and an error here showed first in a release.
add_library(srup_app_video OBJECT
    ${SRUP_ROOT}/src/app/ModuleVideo.cpp
    ${SRUP_ROOT}/src/app/EngineBridge.cpp
    ${SRUP_ROOT}/src/video/F0Processor.cpp)
target_include_directories(srup_app_video PRIVATE ${SRUP_ROOT}/include ${SRUP_ROOT}/src ${SRUP_ROOT}/src/app)
target_compile_definitions(srup_app_video PRIVATE SRUP_HAVE_VIDEO_MODULE=1 SRUP_STATIC NOMINMAX WIN32_LEAN_AND_MEAN
                                                  UNICODE _UNICODE)
target_compile_options(srup_app_video PRIVATE /utf-8 /permissive- /bigobj /W4)

if(TARGET srup_engine)
    file(GLOB SRUP_API_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_api_*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/test_video_*.cpp)
    if(SRUP_API_TESTS)
        add_executable(srup_unit_api main.cpp ${SRUP_API_TESTS})
        target_include_directories(srup_unit_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SRUP_ROOT}/include ${SRUP_ROOT}/src/engine)
        target_compile_options(srup_unit_api PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
        file(TO_CMAKE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/data" SRUP_TEST_DATA_DIR)
        target_compile_definitions(srup_unit_api PRIVATE SRUP_TEST_DATA="${SRUP_TEST_DATA_DIR}")
        target_link_libraries(srup_unit_api PRIVATE srup_engine srup_video)
        srup_copy_ffmpeg_dlls(srup_unit_api)
        add_test(NAME srup_unit_api COMMAND srup_unit_api)
    endif()
endif()
