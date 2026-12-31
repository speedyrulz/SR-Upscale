# FFmpeg for the video module: headers, import libraries and DLLs of the LGPL shared build in SRUP_FFMPEG_DIR
# (cmake/fetch-ffmpeg.ps1 puts the pinned development package in build\ffmpeg). Linked dynamically only, and
# delay-loaded: a program that opens no video never loads the DLLs (src/video/FFmpegRuntime.h loads them on first use).
#
# The package's own import libraries are made by MinGW; MSVC's delay-load helper wants its own, so they are made again
# here from the package's .def files with lib.exe. srup_ffmpeg is an INTERFACE target: whatever links it gets the
# headers, the import libraries and the /DELAYLOAD options. srup_copy_ffmpeg_dlls(<target>) copies the DLLs beside a
# program after each build, for running it from the build folder.
#
# Linux: the package's shared libraries, put in build/ffmpeg-linux by cmake/fetch-ffmpeg.sh, are linked as usual: the program starts with them.
# srup_copy_ffmpeg_dlls copies them into the folder lib beside the program, where it looks for them.
if(NOT WIN32)
    set(SRUP_FFMPEG_DIR "${CMAKE_SOURCE_DIR}/build/ffmpeg-linux" CACHE PATH "FFmpeg LGPL shared build: include, lib (shared libraries)")
    if(NOT EXISTS "${SRUP_FFMPEG_DIR}/include/libavcodec/avcodec.h")
        message(FATAL_ERROR "FFmpeg not found in ${SRUP_FFMPEG_DIR}. Run: cmake/fetch-ffmpeg.sh")
    endif()
    add_library(srup_ffmpeg INTERFACE)
    target_include_directories(srup_ffmpeg SYSTEM INTERFACE "${SRUP_FFMPEG_DIR}/include")
    set(SRUP_FFMPEG_DLLS "")
    foreach(_lib avfilter avformat avcodec swscale swresample avutil)
        file(GLOB _so "${SRUP_FFMPEG_DIR}/lib/lib${_lib}.so.*") # under the one name that programs ask for: libavcodec.so.62
        list(LENGTH _so _n)
        if(NOT _n EQUAL 1)
            message(FATAL_ERROR "FFmpeg: expected one lib${_lib}.so.<major> in ${SRUP_FFMPEG_DIR}/lib")
        endif()
        target_link_libraries(srup_ffmpeg INTERFACE "${_so}")
        list(APPEND SRUP_FFMPEG_DLLS "${_so}")
    endforeach()
    function(srup_copy_ffmpeg_dlls target)
        set_target_properties(${target} PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN/lib")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>/lib"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SRUP_FFMPEG_DLLS} "${SRUP_FFMPEG_DIR}/FFMPEG-LICENSE.txt" "$<TARGET_FILE_DIR:${target}>/lib"
            VERBATIM)
    endfunction()
    return()
endif()

set(SRUP_FFMPEG_DIR "${CMAKE_SOURCE_DIR}/build/ffmpeg" CACHE PATH "FFmpeg LGPL shared build: include, lib (.def), bin (DLLs)")
if(NOT EXISTS "${SRUP_FFMPEG_DIR}/include/libavcodec/avcodec.h")
    message(FATAL_ERROR "FFmpeg not found in ${SRUP_FFMPEG_DIR}. Run: powershell -NoProfile -ExecutionPolicy Bypass -File cmake\\fetch-ffmpeg.ps1")
endif()

set(_srup_ffmpeg_libdir "${CMAKE_BINARY_DIR}/ffmpeg-lib")
file(MAKE_DIRECTORY "${_srup_ffmpeg_libdir}")
add_library(srup_ffmpeg INTERFACE)
target_include_directories(srup_ffmpeg SYSTEM INTERFACE "${SRUP_FFMPEG_DIR}/include")
set(SRUP_FFMPEG_DLLS "")
foreach(_lib avutil swresample swscale avcodec avformat avfilter)
    file(GLOB _def "${SRUP_FFMPEG_DIR}/lib/${_lib}-*.def")
    list(LENGTH _def _n)
    if(NOT _n EQUAL 1)
        message(FATAL_ERROR "FFmpeg: expected one ${_lib}-<major>.def in ${SRUP_FFMPEG_DIR}/lib")
    endif()
    get_filename_component(_name "${_def}" NAME_WE) # avcodec-62
    set(_dll "${_name}.dll")
    if(NOT EXISTS "${SRUP_FFMPEG_DIR}/bin/${_dll}")
        message(FATAL_ERROR "FFmpeg: ${_dll} missing in ${SRUP_FFMPEG_DIR}/bin")
    endif()
    set(_implib "${_srup_ffmpeg_libdir}/${_lib}.lib")
    if(NOT EXISTS "${_implib}" OR "${_def}" IS_NEWER_THAN "${_implib}")
        execute_process(COMMAND "${CMAKE_AR}" /nologo /machine:x64 "/def:${_def}" "/name:${_dll}" "/out:${_implib}"
                        RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
        if(NOT _rc EQUAL 0)
            message(FATAL_ERROR "FFmpeg: making the import library for ${_dll} failed: ${_out}")
        endif()
    endif()
    target_link_libraries(srup_ffmpeg INTERFACE "${_implib}")
    target_link_options(srup_ffmpeg INTERFACE "/DELAYLOAD:${_dll}")
    list(APPEND SRUP_FFMPEG_DLLS "${SRUP_FFMPEG_DIR}/bin/${_dll}")
endforeach()
target_link_libraries(srup_ffmpeg INTERFACE delayimp)

# The other DLLs of the package that these depend on at load time (none in the BtbN shared build besides each other).
function(srup_copy_ffmpeg_dlls target)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SRUP_FFMPEG_DLLS} "$<TARGET_FILE_DIR:${target}>"
        VERBATIM)
endfunction()
