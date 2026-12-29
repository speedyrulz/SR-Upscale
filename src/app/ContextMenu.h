// Right-clicks as native programs take them: they count where the button is released, wherever the mouse moved while it was down. (The system's
// right-tap gesture, and with it ContextRequested, gives up after a small movement.)
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace winrt::SRUpscale::implementation
{
    // `answer` is called when the right button is released over `part`, also when a button in it has marked the event as handled, and also when another
    // button is still down: XAML then reports it as movement.
    void OnRightRelease(Microsoft::UI::Xaml::UIElement const& part, std::function<void(Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&)> answer);

    // A menu for one or several parts of the window, with the ways of the queue's menu (MainWindow.Queue.cpp): opened by the release of the right button;
    // with the menu open, a right-click opens it again where it landed; the menu key, Shift+F10 and a long touch come through ContextRequested.
    class ContextMenu : public std::enable_shared_from_this<ContextMenu>
    {
    public:
        // `area`: with the menu open, clicks on it still reach it. `opened`: each time the menu is there, and once more after its layout.
        static std::shared_ptr<ContextMenu> Make(Microsoft::UI::Xaml::Controls::MenuFlyout const& menu, Microsoft::UI::Xaml::UIElement const& area,
                                                 std::function<void()> opened);
        // `before`: called first, for the entries to be made ready.
        void Add(Microsoft::UI::Xaml::FrameworkElement const& part, std::function<void()> before);
        // A right-click that came as a message of the window. false: it was on none of the parts.
        bool Answer(Windows::Foundation::Point window);

    private:
        struct Part
        {
            Microsoft::UI::Xaml::FrameworkElement element{nullptr};
            std::function<void()> before;
        };
        struct Request
        {
            size_t part = 0;
            std::optional<Windows::Foundation::Point> at; // in the part; none: from the keyboard
        };
        void Show(Request const& request, bool retry = false);
        void Opened();
        void Closed();

        Microsoft::UI::Xaml::Controls::MenuFlyout m_menu{nullptr};
        std::function<void()> m_opened;
        std::vector<Part> m_parts;
        Request m_request;
        bool m_reopen = false;   // a right-click landed while the menu was open
        bool m_awaiting = false; // shown, but not yet opened
        bool m_retried = false;
        uint64_t m_askedAt = 0, m_answeredAt = 0; // in GetTickCount64; answered: the last release of the right button
    };
}
