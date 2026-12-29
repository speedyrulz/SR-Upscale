// The name of a step of undo and redo as the interface shows it: "brush stroke", as in "Undo: brush stroke".
#pragma once

#include "EditSteps.h" // StepName

#include <string>

namespace srup_app
{
    std::wstring StepText(StepName name); // empty for StepName::None
}
