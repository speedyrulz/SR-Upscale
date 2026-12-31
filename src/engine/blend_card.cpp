#include "blend_card.h"

#include <utility>

#include "common.h"
#include "device.h"
#include "with_room.h"

namespace srup {

struct JoinCard::Impl {
    static constexpr int kSlots = 2;
    DeviceBuffer all;           // planes, flags, sent, packed
    uint8_t* here = nullptr;    // pinned: kSlots times what is sent, then what comes back
    cudaEvent_t gone[kSlots] = {};
    int slot = 0;
};

namespace {
constexpr size_t kPlanes = kJoinPlanes * kJoinPixels * sizeof(float), kFlags = (2 * kJoinPixels + 255) / 256 * 256;
constexpr size_t kPacked = static_cast<size_t>(kJoinPiece) * kJoinPiece * 12, kBack = kPacked > kJoinPixels ? kPacked : kJoinPixels;
}  // namespace

JoinCard::JoinCard(int device) : device_(device), impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    try {
        // Before the kernels of an upscale that are waiting: the picture on the screen is made of this.
        int least = 0, most = 0;
        SRUP_CUDA(cudaDeviceGetStreamPriorityRange(&least, &most));
        SRUP_CUDA(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, most));
        for (cudaEvent_t& e : m.gone) SRUP_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        SRUP_CUDA(cudaMallocHost(reinterpret_cast<void**>(&m.here), Impl::kSlots * kJoinSent + kBack));
        with_room(device, stream_, [&] { m.all.alloc(kPlanes + kFlags + kJoinSent + kPacked); });
    } catch (...) {
        if (m.here) cudaFreeHost(m.here);
        for (cudaEvent_t e : m.gone)
            if (e) cudaEventDestroy(e);
        if (stream_) cudaStreamDestroy(stream_);
        throw;
    }
    add_other_bytes(device_, static_cast<long long>(m.all.bytes()));
}

JoinCard::~JoinCard() {
    Impl& m = *impl_;
    cudaStreamSynchronize(stream_);
    add_other_bytes(device_, -static_cast<long long>(m.all.bytes()));
    m.all.free();
    cudaFreeHost(m.here);
    for (cudaEvent_t e : m.gone) cudaEventDestroy(e);
    cudaStreamDestroy(stream_);
}

void JoinCard::begin() { SRUP_CUDA(cudaStreamSynchronize(stream_)); }
float* JoinCard::planes() const { return impl_->all.as<float>(); }
uint8_t* JoinCard::flags() const { return impl_->all.as<uint8_t>() + kPlanes; }
uint8_t* JoinCard::packed() const { return impl_->all.as<uint8_t>() + kPlanes + kFlags + kJoinSent; }

uint8_t* JoinCard::room(size_t bytes) {
    SRUP_REQUIRE(bytes <= kJoinSent, "blend: too much for a piece");
    impl_->slot = (impl_->slot + 1) % Impl::kSlots;
    SRUP_CUDA(cudaEventSynchronize(impl_->gone[impl_->slot]));  // (one that was never recorded is over)
    return impl_->here + impl_->slot * kJoinSent;
}

const uint8_t* JoinCard::sent(size_t bytes) {
    uint8_t* const there = impl_->all.as<uint8_t>() + kPlanes + kFlags;
    SRUP_CUDA(cudaMemcpyAsync(there, impl_->here + impl_->slot * kJoinSent, bytes, cudaMemcpyHostToDevice, stream_));
    SRUP_CUDA(cudaEventRecord(impl_->gone[impl_->slot], stream_));
    return there;
}

void JoinCard::zero(void* p, size_t bytes) { SRUP_CUDA(cudaMemsetAsync(p, 0, bytes, stream_)); }

const uint8_t* JoinCard::fetched(size_t bytes) {
    uint8_t* const back = impl_->here + Impl::kSlots * kJoinSent;
    SRUP_CUDA(cudaMemcpyAsync(back, packed(), bytes, cudaMemcpyDeviceToHost, stream_));
    SRUP_CUDA(cudaStreamSynchronize(stream_));
    return back;
}

const uint8_t* JoinCard::fetched_flags(size_t bytes) {
    uint8_t* const back = impl_->here + Impl::kSlots * kJoinSent;
    SRUP_CUDA(cudaMemcpyAsync(back, flags(), bytes, cudaMemcpyDeviceToHost, stream_));
    SRUP_CUDA(cudaStreamSynchronize(stream_));
    return back;
}

}  // namespace srup
