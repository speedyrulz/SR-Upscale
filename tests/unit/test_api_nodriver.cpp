// The engine's answers where CUDA cannot be used: on a PC without an NVIDIA driver, such as GitHub's runners. With a driver the same
// calls pass, and none of them opens a context on a card.
#include <cstring>
#include <filesystem>
#include <string>

#include "cuda_text.h"
#include "srup.h"
#include "test.h"

TEST(every_cuda_error_has_words) {
    for (const cudaError_t e : {cudaErrorInsufficientDriver, cudaErrorNoDevice, cudaErrorInvalidDevice, cudaErrorMemoryAllocation, cudaErrorUnknown,
                                static_cast<cudaError_t>(9998)})
        CHECK(!srup::cuda_error_text(e).empty());
}

TEST(device_count_without_a_driver_is_an_error_with_words) {
    int32_t count = -1;
    const srup_status st = srup_device_count(&count);
    if (st == SRUP_OK) {
        CHECK(count >= 0);
        return;
    }
    CHECK(st == SRUP_E_NO_DEVICE);
    CHECK(count == 0);
    CHECK(std::strstr(srup_last_error_message(), "no usable CUDA driver: ") != nullptr);
}

TEST(a_model_on_a_card_that_is_not_there_is_an_error_with_words) {
    // Any file: the card is asked for before it is read.
    const std::wstring file = (std::filesystem::path(SRUP_TEST_DATA).parent_path() / "test.h").wstring();
    srup_skin_model* model = nullptr;
    CHECK(srup_skin_model_load(file.c_str(), 1000, &model) == SRUP_E_NO_DEVICE);
    CHECK(model == nullptr);
    CHECK(std::strstr(srup_last_error_message(), "cannot use CUDA device 1000: ") != nullptr);
}
