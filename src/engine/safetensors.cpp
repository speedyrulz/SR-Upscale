#include "safetensors.h"


#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "common.h"
#include "json.h"
#include "platform.h"

namespace srup {

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::I32: return "I32";
        case DType::I64: return "I64";
        case DType::F64: return "F64";
        case DType::BOOL: return "BOOL";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        default: return "?";
    }
}

size_t dtype_size(DType t) {
    switch (t) {
        case DType::F64:
        case DType::I64: return 8;
        case DType::F32:
        case DType::I32: return 4;
        case DType::F16:
        case DType::BF16: return 2;
        case DType::I8:
        case DType::U8:
        case DType::BOOL:
        case DType::F8_E4M3:
        case DType::F8_E5M2: return 1;
        default: return 0;
    }
}

DType dtype_from_name(const std::string& s) {
    static const std::pair<const char*, DType> table[] = {
        {"F32", DType::F32}, {"F16", DType::F16},   {"BF16", DType::BF16}, {"I8", DType::I8},
        {"U8", DType::U8},   {"I32", DType::I32},   {"I64", DType::I64},   {"F64", DType::F64},
        {"BOOL", DType::BOOL}, {"F8_E4M3", DType::F8_E4M3}, {"F8_E5M2", DType::F8_E5M2}};
    for (auto& [n, t] : table)
        if (s == n) return t;
    return DType::Unknown;
}

std::string TensorInfo::shape_str() const {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < shape.size(); ++i) o << (i ? ", " : "") << shape[i];
    o << "]";
    return o.str();
}

void SafeTensors::open(const std::filesystem::path& path) {
    close();
    path_ = path;
    const FileMapping m = map_file(path);
    file_ = m.file;
    mapping_ = m.mapping;
    base_ = m.base;
    file_size_ = m.size;

    uint64_t header_len = 0;
    std::memcpy(&header_len, base_, 8);
    if (header_len == 0 || header_len > 100'000'000ull || 8 + header_len > file_size_) {
        close();
        throw std::runtime_error(utf8_from_wide(path.wstring()) + " is not a safetensors file (bad header length)");
    }
    data_offset_ = 8 + header_len;
    Json header;
    try {
        header = Json::parse(std::string_view(reinterpret_cast<const char*>(base_ + 8), header_len));
    } catch (const std::bad_alloc&) {
        close();
        throw;
    } catch (const std::exception& e) {
        close();
        throw std::runtime_error(utf8_from_wide(path.wstring()) + ": bad safetensors header: " + e.what());
    }
    if (!header.is_object()) {
        close();
        throw std::runtime_error(utf8_from_wide(path.wstring()) + ": safetensors header is not an object");
    }
    const uint64_t data_size = file_size_ - data_offset_;
    for (const auto& [key, value] : header.object()) {
        if (key == "__metadata__") {
            if (value.is_object())
                for (const auto& [mk, mv] : value.object())
                    if (mv.is_string()) metadata_[mk] = mv.str();
            continue;
        }
        TensorInfo t;
        t.name = key;
        t.dtype = dtype_from_name(value["dtype"].str());
        // A dimension must be a whole number from 0 up, and the element count must not overflow: a wrapped product
        // could otherwise pass the size check below with a shape that does not fit the data.
        uint64_t numel = 1;
        bool shape_ok = true;
        for (const auto& d : value["shape"].array()) {
            const double v = d.number();
            if (!(v >= 0.0 && v <= 9.0e15 && v == std::floor(v))) {
                shape_ok = false;
                break;
            }
            const uint64_t dim = static_cast<uint64_t>(v);
            if (dim != 0 && numel > static_cast<uint64_t>(INT64_MAX) / dim) shape_ok = false;
            if (!shape_ok) break;
            numel *= dim;
            t.shape.push_back(static_cast<int64_t>(dim));
        }
        if (!shape_ok) {
            close();
            throw std::runtime_error("tensor " + key + " has an invalid shape");
        }
        const auto& off = value["data_offsets"].array();
        if (off.size() != 2) {
            close();
            throw std::runtime_error("bad data_offsets for " + key);
        }
        // the offsets are whole numbers from 0 up, as the dimensions are (a cast of anything else is undefined)
        const double ob = off[0].number(), oe = off[1].number();
        if (!(ob >= 0.0 && ob <= 9.0e15 && ob == std::floor(ob) && oe >= 0.0 && oe <= 9.0e15 && oe == std::floor(oe))) {
            close();
            throw std::runtime_error("tensor " + key + " has invalid offsets");
        }
        t.begin = static_cast<uint64_t>(ob);
        t.end = static_cast<uint64_t>(oe);
        const uint64_t esize = dtype_size(t.dtype);
        if (t.end < t.begin || t.end > data_size ||
            (t.dtype != DType::Unknown && (numel > UINT64_MAX / esize || t.bytes() != numel * esize))) {
            close();
            throw std::runtime_error("tensor " + key + " has inconsistent offsets");
        }
        tensors_.emplace(key, std::move(t));
    }
}

void SafeTensors::close() {
    unmap_file({file_, mapping_, base_, file_size_});
    base_ = nullptr;
    mapping_ = nullptr;
    file_ = nullptr;
    tensors_.clear();
    metadata_.clear();
}

const TensorInfo* SafeTensors::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo& SafeTensors::info(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (!t) throw std::runtime_error("tensor not found: " + name);
    return *t;
}

const void* SafeTensors::data(const TensorInfo& t) const {
    if (!base_) throw std::runtime_error("safetensors file is closed");
    load_point(t.bytes());
    return base_ + data_offset_ + t.begin;
}

std::vector<float> SafeTensors::read_f32(const std::string& name) const {
    const TensorInfo& t = info(name);
    std::vector<float> out(static_cast<size_t>(t.numel()));
    read_f32(t, 0, out.size(), out.data());
    return out;
}

void SafeTensors::read_f32(const TensorInfo& t, size_t first, size_t n, float* out) const {
    const size_t all = static_cast<size_t>(t.numel());
    if (first > all || n > all - first) throw std::out_of_range("read_f32: " + t.name + " has fewer values");
    const uint8_t* p = static_cast<const uint8_t*>(data(t)) + first * dtype_size(t.dtype);
    switch (t.dtype) {
        case DType::F32: std::memcpy(out, p, n * 4); break;
        case DType::BF16:
            for (size_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                out[i] = bf16_to_f32(h);
            }
            break;
        case DType::F16:
            for (size_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, u;
                if (exp == 0) {
                    if (man == 0) u = sign;
                    else {
                        exp = 127 - 15 + 1;
                        while (!(man & 0x400)) { man <<= 1; --exp; }
                        man &= 0x3ff;
                        u = sign | (exp << 23) | (man << 13);
                    }
                } else if (exp == 31) u = sign | 0x7f800000u | (man << 13);
                else u = sign | ((exp - 15 + 127) << 23) | (man << 13);
                std::memcpy(&out[i], &u, 4);
            }
            break;
        case DType::I8:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(reinterpret_cast<const int8_t*>(p)[i]);
            break;
        case DType::U8:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
            break;
        default: throw std::runtime_error("read_f32: unsupported dtype for " + t.name);
    }
}

std::vector<uint8_t> SafeTensors::read_bytes(const std::string& name) const {
    const TensorInfo& t = info(name);
    const uint8_t* p = static_cast<const uint8_t*>(data(t));
    return std::vector<uint8_t>(p, p + t.bytes());
}

void SafeTensorsWriter::add(const std::string& name, DType dtype, std::vector<int64_t> shape, const void* data,
                            size_t bytes) {
    Entry e{name, dtype, std::move(shape), {}};
    e.data.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + bytes);
    entries_.push_back(std::move(e));
}

static std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            o += buf;
        } else {
            o += c;
        }
    }
    return o;
}

void SafeTensorsWriter::write(const std::filesystem::path& path) const {
    std::ostringstream h;
    h << "{";
    bool first = true;
    if (!metadata_.empty()) {
        h << "\"__metadata__\":{";
        bool f2 = true;
        for (auto& [k, v] : metadata_) {
            h << (f2 ? "" : ",") << "\"" << json_escape(k) << "\":\"" << json_escape(v) << "\"";
            f2 = false;
        }
        h << "}";
        first = false;
    }
    uint64_t offset = 0;
    for (const auto& e : entries_) {
        h << (first ? "" : ",") << "\"" << json_escape(e.name) << "\":{\"dtype\":\"" << dtype_name(e.dtype)
          << "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) h << (i ? "," : "") << e.shape[i];
        h << "],\"data_offsets\":[" << offset << "," << offset + e.data.size() << "]}";
        offset += e.data.size();
        first = false;
    }
    h << "}";
    std::string header = h.str();
    while ((8 + header.size()) % 8) header += ' ';
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + utf8_from_wide(path.wstring()));
    uint64_t n = header.size();
    out.write(reinterpret_cast<const char*>(&n), 8);
    out.write(header.data(), header.size());
    for (const auto& e : entries_) out.write(reinterpret_cast<const char*>(e.data.data()), e.data.size());
    if (!out) throw std::runtime_error("write failed: " + utf8_from_wide(path.wstring()));
}

}  // namespace srup
