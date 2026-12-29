#include "hash.h"

#include <windows.h>

#include <bcrypt.h>

#include <stdexcept>

namespace srup {

namespace {
void check(NTSTATUS s, const char* what) {
    if (s < 0) throw std::runtime_error(std::string("SHA-256 (CNG) failed in ") + what);
}

std::string digits(const UCHAR* d, size_t n, const char* k) {
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += k[d[i] >> 4];
        s += k[d[i] & 15];
    }
    return s;
}
}  // namespace

Sha256::Sha256() {
    BCRYPT_ALG_HANDLE a = nullptr;
    check(BCryptOpenAlgorithmProvider(&a, BCRYPT_SHA256_ALGORITHM, nullptr, 0), "open");
    alg_ = a;
    BCRYPT_HASH_HANDLE h = nullptr;
    if (const NTSTATUS s = BCryptCreateHash(a, &h, nullptr, 0, nullptr, 0, 0); s < 0) {
        BCryptCloseAlgorithmProvider(a, 0);  // the destructor does not run for a constructor that throws
        alg_ = nullptr;
        check(s, "create");
    }
    hash_ = h;
}

Sha256::~Sha256() {
    if (hash_) BCryptDestroyHash(static_cast<BCRYPT_HASH_HANDLE>(hash_));
    if (alg_) BCryptCloseAlgorithmProvider(static_cast<BCRYPT_ALG_HANDLE>(alg_), 0);
}

void Sha256::update(const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (bytes > 0) {
        const ULONG n = static_cast<ULONG>(bytes > 0x40000000u ? 0x40000000u : bytes);
        check(BCryptHashData(static_cast<BCRYPT_HASH_HANDLE>(hash_), const_cast<PUCHAR>(p), n, 0), "update");
        p += n;
        bytes -= n;
    }
}

std::string Sha256::hex() {
    UCHAR d[32];
    check(BCryptFinishHash(static_cast<BCRYPT_HASH_HANDLE>(hash_), d, sizeof d, 0), "finish");
    return digits(d, sizeof d, "0123456789abcdef");
}

std::string md5_name(const void* data, size_t bytes) {
    UCHAR d[16];
    if (bytes > 0x40000000u || BCryptHash(BCRYPT_MD5_ALG_HANDLE, nullptr, 0, static_cast<PUCHAR>(const_cast<void*>(data)), static_cast<ULONG>(bytes), d, sizeof d) < 0)
        throw std::runtime_error("MD5 (CNG) failed");
    return digits(d, sizeof d, "0123456789ABCDEF");
}

}  // namespace srup
