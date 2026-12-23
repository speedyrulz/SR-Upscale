#include "pch.h"
#include "Divider.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Automation;
using namespace Microsoft::UI::Xaml::Automation::Peers;
using namespace Microsoft::UI::Xaml::Automation::Provider;
using namespace Microsoft::UI::Xaml::Controls;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // Read as a slider from 0 to 100: the share of the width left of it.
        struct DividerPeer : FrameworkElementAutomationPeerT<DividerPeer, IRangeValueProvider>
        {
            DividerPeer(Control const& owner, BeforeAfterDivider* divider)
                : FrameworkElementAutomationPeerT<DividerPeer, IRangeValueProvider>(owner), m_divider(divider)
            {
            }

            IInspectable GetPatternCore(PatternInterface const& pattern)
            {
                if (pattern == PatternInterface::RangeValue) return *this;
                return FrameworkElementAutomationPeerT<DividerPeer, IRangeValueProvider>::GetPatternCore(pattern);
            }
            AutomationControlType GetAutomationControlTypeCore() { return AutomationControlType::Slider; }
            hstring GetClassNameCore() { return L"BeforeAfterDivider"; }
            Microsoft::UI::Xaml::Automation::Peers::AutomationOrientation GetOrientationCore()
            {
                return Microsoft::UI::Xaml::Automation::Peers::AutomationOrientation::Horizontal;
            }

            double Value() { return std::round(m_divider->Position() * 1000) / 10; }
            double Minimum() { return std::round(m_divider->Left() * 1000) / 10; }
            double Maximum() { return std::round(m_divider->Right() * 1000) / 10; }
            double SmallChange() { return 1; }
            double LargeChange() { return 10; }
            bool IsReadOnly() { return false; }
            void SetValue(double value) { m_divider->SetByUser(value / 100); }

            BeforeAfterDivider* m_divider;
        };
    }

    BeforeAfterDivider::BeforeAfterDivider()
    {
        IsTabStop(true);
        UseSystemFocusVisuals(false); // the system ring would surround the whole viewer; the grip shows focus instead
        ProtectedCursor(Microsoft::UI::Input::InputSystemCursor::Create(Microsoft::UI::Input::InputSystemCursorShape::SizeWestEast));
        SizeChanged([this](auto const&, auto const&) { Layout(); });
    }

    void BeforeAfterDivider::OnApplyTemplate()
    {
        m_strip = GetTemplateChild(L"Strip").try_as<FrameworkElement>();
        m_grip = GetTemplateChild(L"Grip").try_as<FrameworkElement>();
        m_focusRing = GetTemplateChild(L"FocusRing").try_as<FrameworkElement>();
        Layout();
    }

    void BeforeAfterDivider::Layout()
    {
        double const w = ActualWidth(), h = ActualHeight();
        double const x = std::round(m_position * w);
        if (m_strip)
        {
            m_strip.Height(h);
            Canvas::SetLeft(m_strip, x - m_strip.Width() / 2);
        }
        if (m_grip)
        {
            Canvas::SetLeft(m_grip, x - m_grip.Width() / 2);
            Canvas::SetTop(m_grip, std::round((h - m_grip.Height()) / 2));
        }
    }

    void BeforeAfterDivider::Position(double value)
    {
        value = std::clamp(value, m_left, m_right);
        if (value == m_position) return;
        double const old = std::round(m_position * 1000) / 10;
        m_position = value;
        Layout();
        if (m_peer)
            m_peer.RaisePropertyChangedEvent(RangeValuePatternIdentifiers::ValueProperty(), box_value(old),
                                             box_value(std::round(m_position * 1000) / 10));
    }

    void BeforeAfterDivider::Limits(double left, double right)
    {
        left = std::clamp(left, 0.0, 1.0);
        right = std::clamp(right, left, 1.0);
        if (left == m_left && right == m_right) return;
        m_left = left;
        m_right = right;
        if (m_position < left || m_position > right) SetByUser(m_position);
    }

    void BeforeAfterDivider::SetByUser(double value)
    {
        Position(value);
        if (Moved) Moved(m_position);
    }

    Peers::AutomationPeer BeforeAfterDivider::OnCreateAutomationPeer()
    {
        if (!m_peer) m_peer = make<DividerPeer>(*this, this);
        return m_peer;
    }

    void BeforeAfterDivider::OnKeyDown(Input::KeyRoutedEventArgs const& e)
    {
        using Windows::System::VirtualKey;
        bool const ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        double const step = ctrl ? 0.10 : 0.01;
        switch (e.Key())
        {
        case VirtualKey::Left: SetByUser(m_position - step); break;
        case VirtualKey::Right: SetByUser(m_position + step); break;
        case VirtualKey::PageUp: SetByUser(m_position - 0.10); break;
        case VirtualKey::PageDown: SetByUser(m_position + 0.10); break;
        case VirtualKey::Home: SetByUser(m_left); break;
        case VirtualKey::End: SetByUser(m_right); break;
        default: return;
        }
        e.Handled(true);
    }

    void BeforeAfterDivider::OnPointerPressed(Input::PointerRoutedEventArgs const& e)
    {
        auto point = e.GetCurrentPoint(*this);
        if (e.Pointer().PointerDeviceType() == Microsoft::UI::Input::PointerDeviceType::Mouse && !point.Properties().IsLeftButtonPressed()) return;
        if (CapturePointer(e.Pointer())) m_dragging = true;
        Focus(FocusState::Pointer);
        e.Handled(true);
    }

    void BeforeAfterDivider::OnPointerMoved(Input::PointerRoutedEventArgs const& e)
    {
        if (!m_dragging) return;
        double const w = ActualWidth();
        if (w > 0) SetByUser(e.GetCurrentPoint(*this).Position().X / w);
        e.Handled(true);
    }

    void BeforeAfterDivider::OnPointerReleased(Input::PointerRoutedEventArgs const& e)
    {
        if (!m_dragging) return;
        m_dragging = false;
        ReleasePointerCapture(e.Pointer());
        e.Handled(true);
    }

    void BeforeAfterDivider::OnPointerCaptureLost(Input::PointerRoutedEventArgs const&) { m_dragging = false; }

    void BeforeAfterDivider::OnGotFocus(RoutedEventArgs const&)
    {
        if (m_focusRing && FocusState() == FocusState::Keyboard) m_focusRing.Opacity(1);
    }

    void BeforeAfterDivider::OnLostFocus(RoutedEventArgs const&)
    {
        if (m_focusRing) m_focusRing.Opacity(0);
    }
}
