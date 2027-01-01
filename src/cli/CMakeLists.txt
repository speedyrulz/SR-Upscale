# the manifest: paths longer than 260 characters where Windows allows them, as in the application and its launcher
# ResultNames.cpp: the application's rules for naming results, so that a batch (--out-dir) names them alike;
# Grey.cpp: its measure of black-and-white photos (--grey auto);
# SmallFaces.cpp, RedEyes.cpp and those they are made of: --small-faces and --red-eye, the last two lines for the reader of JSON in Restore.cpp and the strokes in Redraw.cpp;
# TrueSize.cpp, Blur.cpp: --true-size; Ultra.cpp: --ultra; OutputSize.cpp: --output-size, --scale auto
set(_app_sources ResultNames Grey
    SmallFaces RedEyes SoftParts SoftCard TileJoin SoftSteps SoftLayer FaceFinish FaceFinder FaceRules FaceLanes FaceLanes8 Redraw LayBack Buckets
    Restore Settings Gpus TouchRecord TouchPanel
    TouchUp ImageOps Sizes
    TrueSize Ultra Blur OutputSize)
list(TRANSFORM _app_sources PREPEND ${CMAKE_SOURCE_DIR}/src/app/)
list(TRANSFORM _app_sources APPEND .cpp)
set(SRUP_CLI_APP_SOURCES ${_app_sources} PARENT_SCOPE)  # for its tests on Linux
if(WIN32)
    add_executable(srupscale main.cpp os_win.cpp small_faces.cpp video_cmd.cpp video_models.cpp ${_app_sources} srupscale.rc srupscale-cli.manifest)
    target_link_libraries(srupscale PRIVATE srup_engine srup_video srup_video_f0 shlwapi)
else()
    add_executable(srupscale main.cpp os_linux.cpp small_faces.cpp video_cmd.cpp video_models.cpp ${_app_sources})
    target_link_libraries(srupscale PRIVATE srup_engine srup_video srup_video_f0)
    # libwebp stays inside: the system's libtiff has its own
    target_link_options(srupscale PRIVATE LINKER:--exclude-libs,ALL)
    set_target_properties(srupscale PROPERTIES LINKER_LANGUAGE CXX)
endif()
set_target_properties(srupscale PROPERTIES OUTPUT_NAME srupscale-cli RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
if(MSVC)
    # Only for the C++ source: CMake passes compile options to the resource compiler too, which knows none of these.
    target_compile_options(srupscale PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8;/permissive->")
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/app/FaceLanes8.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2) # called only where the processor has it
else()
    target_compile_options(srupscale PRIVATE -Wall -Wextra -ffp-contract=off)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/app/FaceLanes8.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma") # as above
endif()
srup_copy_ffmpeg_dlls(srupscale)
if(NOT WIN32)
    # what the program looks for beside itself: the network that finds faces
    add_custom_command(TARGET srupscale POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/bin/res/faces
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_SOURCE_DIR}/assets/faces/faces-1.safetensors ${CMAKE_BINARY_DIR}/bin/res/faces
        VERBATIM)
endif()
