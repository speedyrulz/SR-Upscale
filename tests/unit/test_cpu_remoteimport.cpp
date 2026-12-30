// Tests of putting a rented GPU's result into a job here (RemoteImport.cpp), with stand-ins for the engine's functions: no GPU,
// no model.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "RemoteImport.h"
#include "test.h"

using namespace srup_app;

namespace
{
    srup_status g_create = SRUP_OK, g_import = SRUP_OK;
    bool g_throws = false; // no memory in this process, not in the engine
    int g_created = 0, g_imported = 0, g_destroyed = 0;
    std::string g_name;
    std::vector<uint16_t> g_taken; // what the engine was given
    int32_t g_lowBits = -1;

    EngineApi StandIn()
    {
        g_create = g_import = SRUP_OK;
        g_throws = false;
        g_created = g_imported = g_destroyed = 0;
        g_name.clear();
        EngineApi api;
        api.srup_last_error_message = []() -> char const* { return "why"; };
        api.srup_job_create = [](srup_image const*, srup_job_settings const*, srup_job** out) {
            if (g_create != SRUP_OK) return g_create;
            ++g_created;
            *out = reinterpret_cast<srup_job*>(uintptr_t{1});
            return SRUP_OK;
        };
        api.srup_job_destroy = [](srup_job*) {
            ++g_destroyed;
            return SRUP_OK;
        };
        api.srup_job_get_grid = [](srup_job const*, srup_grid* g) {
            g->tile_count = 6;
            return SRUP_OK;
        };
        api.srup_job_import_layer = [](srup_job*, srup_layer_source const* source, uint16_t const* pixels, size_t stride, int32_t lowBits, srup_cancel*) {
            if (g_throws) throw std::bad_alloc();
            ++g_imported;
            g_name = source->transformer_name;
            g_taken.assign(pixels, pixels + 6);
            g_lowBits = lowBits;
            return g_import == SRUP_OK && (stride != 12 || lowBits != 8 || pixels[5] != 77) ? SRUP_E_INVALID_ARGUMENT : g_import;
        };
        return api;
    }

    EngineImage Input() { return EngineImage(reinterpret_cast<srup_image const*>(uintptr_t{3}), [](srup_image const*) {}); }

    RemoteResult Result()
    {
        RemoteResult r;
        r.width = 2, r.height = 1, r.lowBits = 8;
        r.pixels = std::make_unique<uint16_t[]>(6);
        r.pixels[5] = 77;
        r.binding.transformerName = "model.safetensors";
        return r;
    }
}

TEST(remote_import)
{
    EngineApi const api = StandIn();
    RemoteResult result = Result();
    EngineError error;
    {
        std::shared_ptr<EngineJob> const job = ImportRemote(api, Input(), {}, result, error);
        CHECK(job && error.Ok() && job->Grid().tile_count == 6 && g_created == 1 && g_imported == 1 && g_destroyed == 0);
        CHECK(g_name == "model.safetensors" && job->Image());
    }
    CHECK(g_destroyed == 1);
}

// Out of memory in the engine or here: the same status, the result as it was, and later it works.
TEST(remote_import_again_after_no_memory)
{
    EngineApi const api = StandIn();
    RemoteResult result = Result();
    EngineImage const input = Input();
    EngineError error;
    g_create = SRUP_E_HOST_OUT_OF_MEMORY;
    CHECK(!ImportRemote(api, input, {}, result, error) && error.status == SRUP_E_HOST_OUT_OF_MEMORY && g_imported == 0);
    g_create = SRUP_OK;
    g_import = SRUP_E_HOST_OUT_OF_MEMORY;
    CHECK(!ImportRemote(api, input, {}, result, error) && error.status == SRUP_E_HOST_OUT_OF_MEMORY && error.message == "why");
    g_import = SRUP_OK;
    g_throws = true;
    CHECK(!ImportRemote(api, input, {}, result, error) && error.status == SRUP_E_HOST_OUT_OF_MEMORY && error.message.empty());
    CHECK(g_created == 2 && g_destroyed == 2); // no job is left behind
    CHECK(input && input.use_count() == 1 && result.pixels && result.pixels[5] == 77);
    g_throws = false;
    CHECK(ImportRemote(api, input, {}, result, error) && error.Ok() && error.message.empty());
}

TEST(remote_import_that_cannot_work)
{
    EngineApi const api = StandIn();
    RemoteResult result = Result();
    EngineError error;
    for (srup_status s : {SRUP_E_MISMATCH, SRUP_E_UNSUPPORTED_SETTING, SRUP_E_INVALID_ARGUMENT, SRUP_E_EXISTS, SRUP_E_INTERNAL})
    {
        g_import = s;
        CHECK(!ImportRemote(api, Input(), {}, result, error) && error.status == s && error.message == "why");
    }
    g_import = SRUP_OK;
    error = {};
    CHECK(!ImportRemote(api, {}, {}, result, error) && error.status == SRUP_E_INTERNAL);
    result.pixels.reset();
    error = {};
    CHECK(!ImportRemote(api, Input(), {}, result, error) && error.status == SRUP_E_INTERNAL);
}

// A result of 8 bits is floor(v * 255): what was cut off is half a step on average. It goes in as the middle of the step, or
// everything made of it would be darker. Its 8-bit values stay.
TEST(remote_import_puts_8_bits_in_the_middle_of_their_step)
{
    EngineApi const api = StandIn();
    EngineImage const input = Input();
    RemoteResult result = Result();
    result.lowBits = 0;
    uint16_t const came[6] = {0, 1 << 8, 127 << 8, 128 << 8, 254 << 8, 255 << 8};
    std::copy(came, came + 6, result.pixels.get());
    EngineError error;
    g_import = SRUP_E_HOST_OUT_OF_MEMORY;
    for (int i = 0; i < 2; ++i) // tried again, it is the same
    {
        CHECK(!ImportRemote(api, input, {}, result, error) && error.status == SRUP_E_HOST_OUT_OF_MEMORY);
        CHECK(g_lowBits == 8 && g_taken.size() == 6);
        for (int k = 0; k < 6; ++k) CHECK(g_taken[k] == (came[k] | 0x80));
    }
}
