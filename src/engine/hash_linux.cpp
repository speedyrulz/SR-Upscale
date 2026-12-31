// SHA-256 (FIPS 180-4) and MD5 (RFC 1321) for Linux; Windows uses CNG (hash.cpp).
#include "hash.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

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

#if defined(__x86_64__)
// The processor's SHA extensions (AMD since Zen, Intel since Ice Lake): about 4 times as fast.
bool have_sha_ni() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b >> 29 & 1) && __builtin_cpu_supports("sse4.1");
}

__attribute__((target("sha,sse4.1"))) void compress_ni(State& s, const uint8_t* p, size_t blocks) {
    const __m128i swap = _mm_set_epi64x(0x0c0d0e0f08090a0bll, 0x0405060700010203ll);
    __m128i t = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s.h)), 0xB1);          // CDAB
    __m128i cdgh = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s.h + 4)), 0x1B);  // EFGH
    __m128i abef = _mm_alignr_epi8(t, cdgh, 8);
    cdgh = _mm_blend_epi16(cdgh, t, 0xF0);
    for (; blocks; --blocks, p += 64) {
        const __m128i abef0 = abef, cdgh0 = cdgh;
        __m128i w[4];
        for (int i = 0; i < 4; ++i) w[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), swap);
        for (int i = 0; i < 16; ++i) {  // four rounds each
            if (i >= 4) {
                __m128i x = _mm_add_epi32(_mm_sha256msg1_epu32(w[i & 3], w[(i + 1) & 3]), _mm_alignr_epi8(w[(i + 3) & 3], w[(i + 2) & 3], 4));
                w[i & 3] = _mm_sha256msg2_epu32(x, w[(i + 3) & 3]);
            }
            const __m128i k = _mm_add_epi32(w[i & 3], _mm_loadu_si128(reinterpret_cast<const __m128i*>(kK + 4 * i)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, k);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(k, 0x0E));
        }
        abef = _mm_add_epi32(abef, abef0);
        cdgh = _mm_add_epi32(cdgh, cdgh0);
    }
    t = _mm_shuffle_epi32(abef, 0x1B);                                                                    // FEBA
    cdgh = _mm_shuffle_epi32(cdgh, 0xB1);                                                                 // DCHG
    _mm_storeu_si128(reinterpret_cast<__m128i*>(s.h), _mm_blend_epi16(t, cdgh, 0xF0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(s.h + 4), _mm_alignr_epi8(cdgh, t, 8));
}
#endif

void compress_blocks(State& s, const uint8_t* p, size_t blocks) {
#if defined(__x86_64__)
    static const bool ni = have_sha_ni();
    if (ni) return compress_ni(s, p, blocks);
#endif
    for (; blocks; --blocks, p += 64) compress(s, p);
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
        if (s.used == 0 && bytes >= sizeof s.block) {  // whole blocks, without a copy
            const size_t blocks = bytes / sizeof s.block;
            compress_blocks(s, p, blocks);
            p += blocks * sizeof s.block, bytes -= blocks * sizeof s.block;
            continue;
        }
        const size_t n = std::min(bytes, sizeof s.block - s.used);
        std::memcpy(s.block + s.used, p, n);
        s.used += n, p += n, bytes -= n;
        if (s.used == sizeof s.block) {
            compress_blocks(s, s.block, 1);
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

std::string md5_name(const void* data, size_t bytes) {
    static const auto k = [] {
        struct {
            uint32_t v[64];
        } t;
        for (int i = 0; i < 64; ++i) t.v[i] = static_cast<uint32_t>(std::floor(std::fabs(std::sin(i + 1.0)) * 4294967296.0));  // as RFC 1321 has it
        return t;
    }();
    constexpr int kTurn[4][4] = {{7, 12, 17, 22}, {5, 9, 14, 20}, {4, 11, 16, 23}, {6, 10, 15, 21}};
    uint32_t h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    const auto block = [&](const uint8_t* p) {
        uint32_t w[16];
        for (int i = 0; i < 16; ++i)
            w[i] = static_cast<uint32_t>(p[4 * i]) | static_cast<uint32_t>(p[4 * i + 1]) << 8 | static_cast<uint32_t>(p[4 * i + 2]) << 16 |
                   static_cast<uint32_t>(p[4 * i + 3]) << 24;
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        for (int i = 0; i < 64; ++i) {
            const int round = i / 16;
            const uint32_t f = round == 0 ? (b & c) | (~b & d) : round == 1 ? (d & b) | (~d & c) : round == 2 ? b ^ c ^ d : c ^ (b | ~d);
            const int at = round == 0 ? i : round == 1 ? (5 * i + 1) % 16 : round == 2 ? (3 * i + 5) % 16 : 7 * i % 16;
            const uint32_t next = b + std::rotl(a + f + k.v[i] + w[at], kTurn[round][i % 4]);
            a = d, d = c, c = b, b = next;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d;
    };
    const auto* p = static_cast<const uint8_t*>(data);
    const size_t whole = bytes / 64 * 64, rest = bytes - whole;
    for (size_t i = 0; i < whole; i += 64) block(p + i);
    uint8_t end[128] = {};
    if (rest) std::memcpy(end, p + whole, rest);
    end[rest] = 0x80;
    const size_t padded = rest < 56 ? 64 : 128;
    for (int i = 0; i < 8; ++i) end[padded - 8 + i] = static_cast<uint8_t>(static_cast<uint64_t>(bytes) * 8 >> (8 * i));
    for (size_t i = 0; i < padded; i += 64) block(end + i);
    std::string out;
    for (uint32_t v : h)
        for (int i = 0; i < 4; ++i, v >>= 8) out += "0123456789ABCDEF"[v >> 4 & 15], out += "0123456789ABCDEF"[v & 15];
    return out;
}

}  // namespace srup
