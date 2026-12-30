// The inner configuration of libjpeg-turbo (third_party/libjpeg-turbo/src/jconfigint.h.in), see jconfig.h.
#define BUILD "SR Upscale"
#undef inline
#ifdef _MSC_VER
#define HIDDEN
#define INLINE __forceinline
#define THREAD_LOCAL __declspec(thread)
#define HAVE_INTRIN_H
#define HAVE_BITSCANFORWARD64
#define FALLTHROUGH
#else
#define HIDDEN __attribute__((visibility("hidden")))
#define INLINE __inline__ __attribute__((always_inline))
#define THREAD_LOCAL __thread
#define HAVE_BUILTIN_CTZL
#define FALLTHROUGH __attribute__((fallthrough));
#endif
#define PACKAGE_NAME "libjpeg-turbo"
#define VERSION "3.2.2"
#define SIZEOF_SIZE_T 8

#ifndef BITS_IN_JSAMPLE
#define BITS_IN_JSAMPLE 8
#endif
#undef C_ARITH_CODING_SUPPORTED
#undef D_ARITH_CODING_SUPPORTED
#undef WITH_SIMD
#if BITS_IN_JSAMPLE == 8
#define SIMD_ARCHITECTURE NONE
#endif
