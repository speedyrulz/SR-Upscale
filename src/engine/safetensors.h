// Memory-mapped safetensors reader (wide-character paths) and a small writer for tensors.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace srup {

enum class DType { F32, F16, BF16, I8, U8, I32, I64, F64, BOOL, F8_E4M3, F8_E5M2, Unknown };

const char* dtype_name(DType t);
size_t dtype_size(DType t);
DType dtype_from_name(const std::string& s);

struct TensorInfo {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    uint64_t begin = 0;  // byte offset inside the data section
    uint64_t end = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    uint64_t bytes() const { return end - begin; }
    std::string shape_str() const;
};

class SafeTensors {
public:
    SafeTensors() = default;
    // (delegating, so that the destructor closes the file when open() throws)
    explicit SafeTensors(const std::filesystem::path& path) : SafeTensors() { open(path); }
    ~SafeTensors() { close(); }
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;

    void open(const std::filesystem::path& path);  // throws on error
    void close();                                  // releases the mapping and the file handle
    bool is_open() const { return base_ != nullptr; }

    const std::filesystem::path& path() const { return path_; }
    uint64_t file_size() const { return file_size_; }
    const std::map<std::string, std::string>& metadata() const { return metadata_; }
    // The mapped file: 8-byte header length, JSON header, data section from data_offset().
    const uint8_t* raw() const { return base_; }
    uint64_t data_offset() const { return data_offset_; }
    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& info(const std::string& name) const;  // throws if missing
    const void* data(const TensorInfo& t) const;
    const void* data(const std::string& name) const { return data(info(name)); }

    // Reads a tensor converted to float32 (F32, F16, BF16, I8, U8 supported).
    std::vector<float> read_f32(const std::string& name) const;
    // The same for n of its values, from `first` on. Any number of threads at once.
    void read_f32(const TensorInfo& t, size_t first, size_t n, float* out) const;
    std::vector<uint8_t> read_bytes(const std::string& name) const;

private:
    std::filesystem::path path_;
    void* file_ = nullptr;     // HANDLE
    void* mapping_ = nullptr;  // HANDLE
    const uint8_t* base_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    std::map<std::string, std::string> metadata_;
    std::map<std::string, TensorInfo> tensors_;
};

// Writes host tensors to a safetensors file (used for dumps and tests).
class SafeTensorsWriter {
public:
    void add(const std::string& name, DType dtype, std::vector<int64_t> shape, const void* data, size_t bytes);
    void add_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
        add(name, DType::F32, std::move(shape), v.data(), v.size() * sizeof(float));
    }
    void set_metadata(const std::string& key, const std::string& value) { metadata_[key] = value; }
    void write(const std::filesystem::path& path) const;

private:
    struct Entry {
        std::string name;
        DType dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> data;
    };
    std::vector<Entry> entries_;
    std::map<std::string, std::string> metadata_;
};

}  // namespace srup
