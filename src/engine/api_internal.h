// Internals of the C interface (srup.h): handle types, error mapping.
#pragma once

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common.h"
#include "srup.h"

namespace srup {

// An error the C interface returns as it is.
class ApiError : public std::runtime_error {
public:
    ApiError(srup_status s, const std::string& msg) : std::runtime_error(msg), status_(s) {}
    srup_status status() const { return status_; }

private:
    srup_status status_;
};

// Records the message for srup_last_error_message on this thread and returns s.
srup_status api_fail(srup_status s, const std::string& msg);
void api_clear_error();
// Sets the thread's last message without an error (for example why a record is damaged).
void api_set_message(const std::string& msg);
// Maps the exception in flight to a status (and records its message). Call only inside a catch block.
srup_status api_status_from_current_exception();
// True for CUDA errors after which the context is unusable.
bool is_sticky_cuda_error(cudaError_t e);
// Before the first CUDA call of an operation: throws SRUP_E_HOST_OUT_OF_MEMORY when the system's commit is nearly used up.
void require_system_commit();
// Makes `device` the current one of this thread. Throws for a context that finds no memory (of the card or of the system: api_engine.cpp),
// SRUP_E_DEVICE_LOST for a card that was lost, and SRUP_E_NO_DEVICE.
void select_device(int device);

// The C struct of an engine grid.
struct Grid;
srup_grid grid_struct(const Grid& g);
// Throws for a setting out of its range.
void validate_settings(const srup_job_settings& s);

// Runs f (returning srup_status) with every exception mapped to a status.
template <typename F>
srup_status api_guard(F&& f) noexcept {
    try {
        api_clear_error();
        return f();
    } catch (...) {
        return api_status_from_current_exception();
    }
}

// Marks an object busy for one call; SRUP_E_BUSY if it already is.
class BusyFlag {
public:
    BusyFlag(std::atomic<bool>& f, const char* what) : f_(f) {
        bool expected = false;
        if (!f.compare_exchange_strong(expected, true))
            throw ApiError(SRUP_E_BUSY, std::string(what) + " is in use by another call");
    }
    ~BusyFlag() { f_.store(false); }
    BusyFlag(const BusyFlag&) = delete;
    BusyFlag& operator=(const BusyFlag&) = delete;

private:
    std::atomic<bool>& f_;
};

class UserCount {
public:
    explicit UserCount(std::atomic<int>& n) : n_(n) { n_.fetch_add(1); }
    ~UserCount() { n_.fetch_sub(1); }
    UserCount(const UserCount&) = delete;
    UserCount& operator=(const UserCount&) = delete;

private:
    std::atomic<int>& n_;
};

template <typename T>
bool size_ok(const T* s) {
    // a struct from an older header may be shorter; the size must at least cover the size field
    return s && s->size >= sizeof(uint32_t);
}
// Copies the fields of a caller's struct that fit its size field into a full default-initialised one.
template <typename T>
T read_struct(const T* in, const T& defaults) {
    T out = defaults;
    if (!in) return out;
    const size_t n = in->size < sizeof(T) ? in->size : sizeof(T);
    std::memcpy(&out, in, n);
    out.size = sizeof(T);
    return out;
}
// Writes a full struct into the caller's, as far as its size field allows.
template <typename T>
void write_struct(T* out, const T& v) {
    const uint32_t sz = out->size;
    const size_t n = sz < sizeof(T) ? sz : sizeof(T);
    std::memcpy(out, &v, n);
    out->size = sz;
}

// SRUP_SCALE_X1, _X2 or _X4
inline uint32_t scale_bit(int scale) { return scale == 1 ? SRUP_SCALE_X1 : scale == 2 ? SRUP_SCALE_X2 : SRUP_SCALE_X4; }

// Opens an adapter file and reads its header, with the statuses of srup_adapter_identify.
class SafeTensors;
struct AdapterInfo;
AdapterInfo open_adapter(const wchar_t* path, SafeTensors& st);

// The caller's curve, checked; fn: whose argument it is.
struct RestoreCurve;
RestoreCurve read_curve(const srup_restore_curve* c, const char* fn);
srup_adapter_info painting_adapter(const srup_adapter_info* info, const char* fn);  // SRUP_E_MISMATCH: it does not paint

}  // namespace srup

struct srup_cancel {
    std::atomic<int> flag{0};
};
