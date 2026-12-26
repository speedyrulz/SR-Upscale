#include "RemoteImport.h"

#include <exception>
#include <new>

namespace srup_app
{
    std::shared_ptr<EngineJob> ImportRemote(EngineApi const& api, EngineImage const& input, srup_job_settings const& js, RemoteResult const& result,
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
