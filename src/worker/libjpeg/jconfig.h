// The configuration of libjpeg-turbo (third_party/libjpeg-turbo/src/jconfig.h.in), for x64 Windows and Linux: the classic
// libjpeg interface, no arithmetic coding, no SIMD. Its version numbers must be those of the submodule.
#define JPEG_LIB_VERSION 62
#define LIBJPEG_TURBO_VERSION 3.2.2
#define LIBJPEG_TURBO_VERSION_NUMBER 3002002
#define MEM_SRCDST_SUPPORTED 1

#ifndef BITS_IN_JSAMPLE
#define BITS_IN_JSAMPLE 8
#endif

#ifdef _WIN32
#ifndef __RPCNDR_H__
typedef unsigned char boolean;
#endif
#define HAVE_BOOLEAN
#if !(defined(_BASETSD_H_) || defined(_BASETSD_H))
typedef short INT16;
typedef signed int INT32;
#endif
#define XMD_H
#endif
