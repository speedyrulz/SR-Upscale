// SHA-256 (FIPS 180-4) for Linux; Windows uses CNG (hash.cpp).
#include "hash.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace srup {

namespace {

constexpr uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

struct State {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t block[64];
    size_t used = 0;
    uint64_t total = 0;
    bool finished = false;
};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void compress(State& s, const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = static_cast<uint32_t>(p[4 * i]) << 24 | static_cast<uint32_t>(p[4 * i + 1]) << 16 |
               static_cast<uint32_t>(p[4 * i + 2]) << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
        const uint32_t a = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t b = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + a + w[i - 7] + b;
    }
    uint32_t v[8];
    std::memcpy(v, s.h, sizeof v);
    for (int i = 0; i < 64; ++i) {
        const uint32_t e1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
        const uint32_t ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
        const uint32_t t1 = v[7] + e1 + ch + kK[i] + w[i];
        const uint32_t e0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
        const uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        const uint32_t t2 = e0 + maj;
        for (int k = 7; k > 0; --k) v[k] = v[k - 1];
        v[4] += t1;
        v[0] = t1 + t2;
    }
    for (int i = 0; i < 8; ++i) s.h[i] += v[i];
}

}  // namespace

// alg_ holds the state; hash_ is not used.
Sha256::Sha256() { alg_ = new State; }

Sha256::~Sha256() { delete static_cast<State*>(alg_); }

void Sha256::update(const void* data, size_t bytes) {
    State& s = *static_cast<State*>(alg_);
    if (s.finished) throw std::runtime_error("SHA-256 failed in update");
    const auto* p = static_cast<const uint8_t*>(data);
    s.total += bytes;
    while (bytes > 0) {
        const size_t n = std::min(bytes, sizeof s.block - s.used);
        std::memcpy(s.block + s.used, p, n);
        s.used += n, p += n, bytes -= n;
        if (s.used == sizeof s.block) {
            compress(s, s.block);
            s.used = 0;
        }
    }
}

std::string Sha256::hex() {
    State& s = *static_cast<State*>(alg_);
    if (s.finished) throw std::runtime_error("SHA-256 failed in finish");
    const uint64_t bits = s.total * 8;
    const uint8_t one = 0x80, zero = 0;
    update(&one, 1);
    while (s.used != 56) update(&zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    update(len, 8);
    s.finished = true;
    static const char* k = "0123456789abcdef";
    std::string out;
    for (uint32_t h : s.h)
        for (int i = 28; i >= 0; i -= 4) out += k[(h >> i) & 15];
    return out;
}

}  // namespace srup
