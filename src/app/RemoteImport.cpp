#include "RemoteImport.h"

#include <exception>
#include <new>

namespace srup_app
{
    namespace
    {
        // Without low bits a value is floor(v * 255), half a step too dark on average, and what is made of it here is cut off once
        // more. With 0x80 below, the engine takes it as the middle of the step; its 8-bit formats still give the same value.
        void ToTheMiddle(RemoteResult& result)
        {
            if (result.lowBits != 0) return;
            size_t const samples = size_t{3} * static_cast<size_t>(result.width) * static_cast<size_t>(result.height);
            for (size_t i = 0; i < samples; ++i) result.pixels[i] |= 0x80;
            result.lowBits = 8;
        }
    }

    std::shared_ptr<EngineJob> ImportRemote(EngineApi const& api, EngineImage const& input, srup_job_settings const& js, RemoteResult& result,
                                            EngineError& error) noexcept
    {
        try
        {
            error = {};
            if (input && result.pixels)
                if (std::shared_ptr<EngineJob> job = EngineJob::Create(api, input, js, error))
                {
                    srup_file_info transformer{}, vae{}; // with `source` they point to each other: all live until Import returns
                    srup_layer_source source{};
                    FillLayerSource(result.binding, transformer, vae, source);
                    ToTheMiddle(result);
                    error = job->Import(source, result.pixels.get(), result.StrideBytes(), result.lowBits);
                    if (error.Ok()) return job;
                }
            if (error.Ok()) error.status = SRUP_E_INTERNAL;
        }
        catch (std::bad_alloc const&)
        {
            error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            error.message.clear(); // the text is made where there is memory for it
        }
        catch (std::exception const& ex)
        {
            error.status = SRUP_E_INTERNAL;
            error.message.clear();
            try
            {
                error.message = ex.what();
            }
            catch (...)
            {
            }
        }
        catch (...)
        {
            error.status = SRUP_E_INTERNAL;
            error.message.clear();
        }
        return nullptr;
    }
}
