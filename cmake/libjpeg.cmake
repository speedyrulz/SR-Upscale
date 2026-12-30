# libjpeg-turbo (IJG License, submodule third_party/libjpeg-turbo at a release tag): the JPEG encoder and decoder behind
# the results of a rented GPU that are fetched as JPEG (src/worker/wire_jpeg.cpp). Its own CMake refuses to be part of
# another project, so its libjpeg library is compiled here from the same list of files, without the assembler code: the
# parts of a result are few, and several are made at once. Its configuration headers are in src/worker/libjpeg, written by
# hand because the application's project (src/app/SRUpscale.vcxproj) compiles the same files without CMake.
if(TARGET srup_jpeg)
    return()
endif()
set(SRUP_LIBJPEG_DIR ${SRUP_THIRD_PARTY}/libjpeg-turbo)
if(NOT EXISTS ${SRUP_LIBJPEG_DIR}/src/jpeglib.h)
    message(FATAL_ERROR "libjpeg-turbo not found. Run: git submodule update --init third_party/libjpeg-turbo")
endif()

# JPEG_SOURCES of its CMakeLists.txt, without arithmetic coding. The files in wrapper are for 8, 12 and 16 bits a sample;
# the library refers to all of them.
set(_files jcapimin jchuff jcicc jcinit jclhuff jcmarker jcmaster jcomapi jcparam jcphuff jctrans jdapimin jdatadst jdatasrc
    jdhuff jdicc jdinput jdlhuff jdmarker jdmaster jdphuff jdtrans jerror jfdctflt jmemmgr jmemnobs jpeg_nbits)
list(TRANSFORM _files PREPEND ${SRUP_LIBJPEG_DIR}/src/)
list(TRANSFORM _files APPEND .c)
file(GLOB _wrappers CONFIGURE_DEPENDS ${SRUP_LIBJPEG_DIR}/src/wrapper/j*.c)

add_library(srup_jpeg STATIC EXCLUDE_FROM_ALL ${_files} ${_wrappers})
target_include_directories(srup_jpeg SYSTEM PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../src/worker/libjpeg ${SRUP_LIBJPEG_DIR}/src)
target_compile_options(srup_jpeg PRIVATE $<IF:$<BOOL:${MSVC}>,/w,-w>)
