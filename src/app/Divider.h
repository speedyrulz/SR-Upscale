// The viewer's before | after divider (UI design 5.2 and 5.4): a line with a grip across the viewer, its own tab stop.
// Drag it, or focus it and use Left and Right (Ctrl, Page Up and Page Down for larger steps, Home and End). A screen
// reader reads it as a slider with a percentage. The control covers the viewer but only its line and grip take input.
#pragma once

#include <functional>

namespace winrt::SRUpscale::implementation
{
    struct BeforeAfterDivider : Microsoft::UI::Xaml::Controls::ControlT<BeforeAfterDivider>
    {
        BeforeAfterDivider();

        // 0 is the left edge, 1 the right edge.
        double Position() const { return m_position; }
        void Position(double value);
        // Where the divider may go, as fractions of the width (the picture's edges); the position is kept inside.
        void Limits(double left, double right);
        double Left() const { return m_left; }
        double Right() const { return m_right; }
        // Called when the user moves the divider.
        std::function<void(double)> Moved;

        void OnApplyTemplate();
        Microsoft::UI::Xaml::Automation::Peers::AutomationPeer OnCreateAutomationPeer();
        void OnKeyDown(Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const& e);
        void OnPointerPressed(Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const& e);
        void OnPointerMoved(Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const& e);
        void OnPointerReleased(Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const& e);
        void OnPointerCaptureLost(Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const& e);
        void OnGotFocus(Microsoft::UI::Xaml::RoutedEventArgs const& e);
        void OnLostFocus(Microsoft::UI::Xaml::RoutedEventArgs const& e);

        void SetByUser(double value);

    private:
        void Layout();

        double m_position = 0.5;
        double m_left = 0, m_right = 1;
        bool m_dragging = false;
        Microsoft::UI::Xaml::FrameworkElement m_strip{nullptr};
        Microsoft::UI::Xaml::FrameworkElement m_grip{nullptr};
        Microsoft::UI::Xaml::FrameworkElement m_focusRing{nullptr};
        Microsoft::UI::Xaml::Automation::Peers::AutomationPeer m_peer{nullptr};
    };
}
