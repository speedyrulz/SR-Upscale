#include "pch.h"
#include "SizeSlider.h"

#include "TouchView.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml::Automation;
using namespace Microsoft::UI::Xaml::Automation::Peers;
using namespace Microsoft::UI::Xaml::Automation::Provider;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // As a slider's own, but in sizes.
        struct SizePeer : SliderAutomationPeerT<SizePeer, IRangeValueProvider>
        {
            SizePeer(Slider const& owner) : SliderAutomationPeerT<SizePeer, IRangeValueProvider>(owner), m_slider(owner) {}

            Windows::Foundation::IInspectable GetPatternCore(PatternInterface const& pattern)
            {
                if (pattern == PatternInterface::RangeValue) return static_cast<IRangeValueProvider const&>(*this);
                return SliderAutomationPeerT<SizePeer, IRangeValueProvider>::GetPatternCore(pattern);
            }

            double Value()
            {
                auto const slider = m_slider.get();
                return slider ? SliderToSize(slider.Value()) : kLeastSize;
            }
            double Minimum() { return kLeastSize; }
            double Maximum() { return kMostSize; }
            double SmallChange() { return 1; }
            double LargeChange() { return 10; }
            bool IsReadOnly()
            {
                auto const slider = m_slider.get();
                return !slider || !slider.IsEnabled();
            }
            void SetValue(double value)
            {
                auto const slider = m_slider.get();
                if (!slider || !slider.IsEnabled()) throw hresult_error(HRESULT(0x80040200)); // UIA_E_ELEMENTNOTENABLED
                if (!(value >= kLeastSize && value <= kMostSize)) throw hresult_invalid_argument();
                slider.Value(SizeToSlider(int32_t(std::lround(value))));
            }

            weak_ref<Slider> m_slider; // the slider holds its peer
        };

        struct SizeSlider : SliderT<SizeSlider>
        {
            AutomationPeer OnCreateAutomationPeer()
            {
                if (!m_peer) m_peer = make<SizePeer>(*this);
                return m_peer;
            }
            void OnValueChanged(double before, double now)
            {
                SliderT<SizeSlider>::OnValueChanged(before, now);
                if (m_peer) m_peer.RaisePropertyChangedEvent(RangeValuePatternIdentifiers::ValueProperty(), box_value(double(SliderToSize(before))), box_value(double(SliderToSize(now))));
            }

            AutomationPeer m_peer{nullptr};
        };
    }

    Slider MakeSizeSlider()
    {
        Slider const slider = make<SizeSlider>();
        slider.Minimum(0);
        slider.Maximum(100);
        slider.StepFrequency(0.5);
        slider.SmallChange(2);
        slider.LargeChange(10);
        slider.IsThumbToolTipEnabled(false); // it would show the place
        return slider;
    }
}
