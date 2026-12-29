#include "pch.h"
#include "ContextMenu.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using Microsoft::UI::Input::PointerUpdateKind;

namespace winrt::SRUpscale::implementation
{
    void OnRightRelease(UIElement const& part, std::function<void(Input::PointerRoutedEventArgs const&)> answer)
    {
        auto const handler = box_value(Input::PointerEventHandler([answer = std::move(answer)](Windows::Foundation::IInspectable const&, Input::PointerRoutedEventArgs const& e) {
            if (e.GetCurrentPoint(nullptr).Properties().PointerUpdateKind() == PointerUpdateKind::RightButtonReleased) answer(e);
        }));
        part.AddHandler(UIElement::PointerReleasedEvent(), handler, true);
        part.AddHandler(UIElement::PointerMovedEvent(), handler, true);
    }

    std::shared_ptr<ContextMenu> ContextMenu::Make(MenuFlyout const& menu, UIElement const& area, std::function<void()> opened)
    {
        auto const self = std::make_shared<ContextMenu>();
        self->m_menu = menu;
        self->m_opened = std::move(opened);
        menu.OverlayInputPassThroughElement(area);
        menu.Opened([weak = std::weak_ptr(self)](auto const&, auto const&) {
            if (auto const s = weak.lock()) s->Opened();
        });
        menu.Closed([weak = std::weak_ptr(self)](auto const&, auto const&) {
            if (auto const s = weak.lock()) s->Closed();
        });
        return self;
    }

    void ContextMenu::Add(FrameworkElement const& part, std::function<void()> before)
    {
        size_t const index = m_parts.size();
        m_parts.push_back({part, std::move(before)});
        OnRightRelease(part, [weak = weak_from_this(), index](Input::PointerRoutedEventArgs const& e) {
            auto const self = weak.lock();
            if (!self) return;
            e.Handled(true);
            self->m_answeredAt = GetTickCount64();
            self->Show({index, e.GetCurrentPoint(self->m_parts[index].element).Position()});
        });
        part.AddHandler(UIElement::ContextRequestedEvent(),
                        box_value(Windows::Foundation::TypedEventHandler<UIElement, Input::ContextRequestedEventArgs>(
                            [weak = weak_from_this(), index](UIElement const&, Input::ContextRequestedEventArgs const& e) {
                                auto const self = weak.lock();
                                if (!self) return;
                                e.Handled(true);
                                if (GetTickCount64() - self->m_answeredAt < 500) return; // the same right-click, already answered on release
                                Request request{index, {}};
                                if (Windows::Foundation::Point at{}; e.TryGetPosition(self->m_parts[index].element, at)) request.at = at;
                                self->Show(request);
                            })),
                        true);
    }

    bool ContextMenu::Answer(Windows::Foundation::Point window)
    {
        for (size_t i = 0; i < m_parts.size(); ++i)
        {
            FrameworkElement const& part = m_parts[i].element;
            auto const hit = Media::VisualTreeHelper::FindElementsInHostCoordinates(window, part); // none for a part that is not shown
            if (hit.begin() == hit.end()) continue;
            if (GetTickCount64() - m_answeredAt < 500) return true; // the input system has already told it
            m_answeredAt = GetTickCount64();
            Show({i, part.TransformToVisual(nullptr).Inverse().TransformPoint(window)});
            return true;
        }
        return false;
    }

    void ContextMenu::Show(Request const& request, bool retry)
    {
        m_request = request;
        if (m_menu.IsOpen())
        {
            // The open menu first; it opens again at the new place once it has closed (Closed).
            m_reopen = true;
            m_menu.Hide();
            return;
        }
        if (m_awaiting && GetTickCount64() - m_askedAt > 1000) m_menu.Hide(); // an earlier request never opened and never closed: start over
        m_awaiting = true;
        m_askedAt = GetTickCount64();
        if (!retry) m_retried = false;
        Part const& part = m_parts[request.part];
        if (part.before) part.before();
        if (request.at)
        {
            Primitives::FlyoutShowOptions options;
            options.Position(*request.at);
            m_menu.ShowAt(part.element, options);
        }
        else m_menu.ShowAt(part.element);
    }

    void ContextMenu::Opened()
    {
        m_awaiting = false;
        if (!m_opened) return;
        m_opened();
        m_menu.DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = weak_from_this()] {
            if (auto const self = weak.lock()) self->m_opened();
        });
    }

    // Opens the menu again after it closed: at a new place when a right-click landed while it was open, or once more at the same place when it closed
    // before it ever opened.
    void ContextMenu::Closed()
    {
        bool const reopen = std::exchange(m_reopen, false);
        bool const retry = !reopen && m_awaiting && !m_retried;
        m_awaiting = false;
        if (!reopen && !retry) return;
        if (retry) m_retried = true;
        // From the dispatcher: the closing menu has to finish first.
        m_menu.DispatcherQueue().TryEnqueue([weak = weak_from_this(), request = m_request, retry] {
            if (auto const self = weak.lock()) self->Show(request, retry);
        });
    }
}
