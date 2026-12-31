# The video module (plain C++, no WinRT, no engine): reader, writer, resumable jobs, output modes. It links FFmpeg
# (cmake/ffmpeg.cmake) delay-loaded, so programs that link it load the FFmpeg DLLs only when a video is opened (on Linux: when they start).
add_library(srup_video STATIC
    VideoTypes.cpp
    Internal.cpp
    $<IF:$<BOOL:${WIN32}>,Files_win.cpp,Files_linux.cpp>
    FFmpegRuntime.cpp
    Reader.cpp
    Pieces.cpp
    Writer.cpp
    Modes.cpp
    Job.cpp
    Resample.cpp)
# Users include the headers as "video/Job.h" (the engine has a job.h of its own; Windows file names ignore case).
target_include_directories(srup_video PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(srup_video PUBLIC srup_ffmpeg)
if(MSVC)
    target_compile_options(srup_video PRIVATE /W4 /utf-8 /permissive-)
else()
    target_compile_options(srup_video PRIVATE -Wall -Wextra)
endif()

# F0, the frame function through the engine's C API (F0Processor.h): compiled into each program that uses it, with
# that program's way of linking the engine, and not into srup_video, which does not depend on the engine.
add_library(srup_video_f0 INTERFACE)
target_sources(srup_video_f0 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/F0Processor.cpp)
target_link_libraries(srup_video_f0 INTERFACE srup_video)
