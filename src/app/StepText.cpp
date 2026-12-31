#include "pch.h"
#include "StepText.h"

#include "AppContext.h"

#include <iterator>

namespace srup_app
{
    std::wstring StepText(StepName name)
    {
        // In the order of StepName.
        static constexpr wchar_t const* kKeys[] = {
            nullptr, L"StepBrush", L"StepEraser", L"StepDodge", L"StepBurn", L"StepFill", L"StepRedraw", L"StepHeldColor", L"StepHeldStrength", L"StepLastArea",
            L"StepAutoLevels", L"StepBrightness", L"StepContrast", L"StepHighlights", L"StepShadows", L"StepSaturation", L"StepVibrance",
            L"StepWarmth", L"StepTint", L"StepReset", L"StepTouch",
            L"StepModel", L"StepScale", L"StepPasses", L"StepCreativity", L"StepFidelity", L"StepSharpen", L"StepSharpenMethod", L"StepColorFix", L"StepRestoreColors",
            L"StepColorModel", L"StepColors", L"StepKeepTone", L"StepAutoContrast", L"StepFilmGrain", L"StepSkinTones", L"StepSmallFaces", L"StepRedEye",
            L"StepRecoverTones",
            L"StepToneHighlights", L"StepToneShadows", L"StepResize", L"StepOutputSize", L"StepTrueSize", L"StepSeed", L"StepSettings"};
        static_assert(std::size(kKeys) == size_t(StepName::Count));
        size_t const n = size_t(name);
        return n == 0 || n >= std::size(kKeys) ? std::wstring() : std::wstring(Str(kKeys[n]));
    }
}
