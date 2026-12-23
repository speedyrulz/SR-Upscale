# the manifest: paths longer than 260 characters where Windows allows them, as in the application and its launcher
# ResultNames.cpp: the application's rules for naming results, so that a batch (--out-dir) names them alike;
# Grey.cpp: its measure of black-and-white photos (--grey auto)
add_executable(srupscale main.cpp video_cmd.cpp video_models.cpp ${CMAKE_SOURCE_DIR}/src/app/ResultNames.cpp ${CMAKE_SOURCE_DIR}/src/app/Grey.cpp srupscale.rc srupscale-cli.manifest)
target_link_libraries(srupscale PRIVATE srup_engine srup_video srup_video_f0 shlwapi)
set_target_properties(srupscale PROPERTIES OUTPUT_NAME srupscale-cli RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
if(MSVC)
    # Only for the C++ source: CMake passes compile options to the resource compiler too, which knows none of these.
    target_compile_options(srupscale PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8;/permissive->")
endif()
srup_copy_ffmpeg_dlls(srupscale)
