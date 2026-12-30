// Gives those sources that call the engine's C functions by name (the video module's src/video/F0Processor.cpp; the soft parts)
// the engine functions of the table the application loaded (EngineApi.h). Set once, when srupengine.dll has loaded.
#pragma once

#include "EngineApi.h"

namespace srup_app
{
    void SetEngineBridge(EngineApi const& api); // `api` lives as long as the process (the AppContext's table)
    bool EngineBridgeReady();
}
