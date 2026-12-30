// The model files' values: a part of a tensor, and the 16-bit conversions that the VAE's loader runs on several threads.
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "device.h"
#include "safetensors.h"
#include "test.h"

namespace fs = std::filesystem;
using namespace srup;

namespace {
template <typename F>
bool refused(F&& fn) {
    try {
        fn();
    } catch (const std::out_of_range&) {
        return true;
    }
    return false;
}
}  // namespace

TEST(a_part_of_a_tensor_reads_as_that_part_of_the_whole) {
    const fs::path file = fs::temp_directory_path() / ("srup_unit_load_" + std::to_string(std::random_device{}()) + ".safetensors");
    constexpr size_t kN = 300;
    std::vector<uint8_t> bytes(kN * 4);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 37 + i / 256);
    const DType types[] = {DType::F32, DType::F16, DType::BF16, DType::I8, DType::U8};
    {
        SafeTensorsWriter w;
        for (DType d : types) w.add(dtype_name(d), d, {kN / 3, 3}, bytes.data(), kN * dtype_size(d));
        w.write(file);
    }
    {
        SafeTensors st(file);
        for (DType d : types) {
            const TensorInfo& t = st.info(dtype_name(d));
            const std::vector<float> all = st.read_f32(t.name);
            CHECK(all.size() == kN);
            for (const auto& [first, n] : {std::pair<size_t, size_t>{0, kN}, {0, 1}, {7, 100}, {kN - 1, 1}, {kN, 0}}) {
                std::vector<float> part(n + 1, 42.0f);
                st.read_f32(t, first, n, part.data());
                CHECK(std::memcmp(part.data(), all.data() + first, n * 4) == 0);
                CHECK(part[n] == 42.0f);
            }
            std::vector<float> out(kN + 1);
            CHECK(refused([&] { st.read_f32(t, 1, kN, out.data()); }));
            CHECK(refused([&] { st.read_f32(t, kN + 1, 0, out.data()); }));
        }
    }
    fs::remove(file);
}

TEST(the_16_bit_conversions_round_every_float_once) {
    std::vector<float> v{0.0f, -0.0f, 65519.0f, 65520.0f, -1e9f, 5.9e-8f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    for (uint32_t u = 0; u < 0x80000000u - 9973u; u += 9973u) {
        float f;
        std::memcpy(&f, &u, 4);
        if (std::isfinite(f)) v.push_back(f), v.push_back(-f);
    }
    std::vector<uint16_t> f16(v.size()), bf16(v.size());
    to_f16_host(v.data(), v.size(), f16.data());
    to_bf16_host(v.data(), v.size(), bf16.data());
    CHECK(f16 == to_f16_host(v));
    CHECK(bf16 == to_bf16_host(v));
    int wrong = 0;
    for (size_t i = 0; i < v.size(); ++i) wrong += f16[i] != f64_to_f16(v[i]) || bf16[i] != f32_to_bf16(v[i]);
    CHECK(wrong == 0);
}
