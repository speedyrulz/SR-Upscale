// SHA-256 and MD5 through Windows CNG (no third-party code).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace srup {

class Sha256 {
public:
    Sha256();
    ~Sha256();
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;
    void update(const void* data, size_t bytes);
    std::string hex();  // finishes the hash: 64 lowercase hex digits

private:
    void* alg_ = nullptr;   // BCRYPT_ALG_HANDLE
    void* hash_ = nullptr;  // BCRYPT_HASH_HANDLE
};

// The MD5 of some bytes as 32 uppercase hex digits: the name that the XMP standard gives to an extended packet, not for safety.
// Windows only (hash.cpp): the Linux build writes no metadata.
std::string md5_name(const void* data, size_t bytes);

}  // namespace srup
