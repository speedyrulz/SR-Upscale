// A result that has come from a rented GPU, into a job of the engine here. The step that can fail for lack of memory on this
// PC: it needs the result's six bytes a pixel once more. Plain C++ without WinUI.
#pragma once

#include <memory>

#include <srup.h>

#include "Engine.h"
#include "RemoteSession.h"

namespace srup_app
{
    // The job of `input` with every tile from `result`. Null: `error` says why, for lack of memory perhaps with the status alone.
    // `input` and `result` are left as they are, so it can be tried again.
    std::shared_ptr<EngineJob> ImportRemote(EngineApi const& api, EngineImage const& input, srup_job_settings const& js, RemoteResult const& result,
                                            EngineError& error) noexcept;
}
