// A short text for screen readers, for what changes away from the focus: the end of a run, a price, the answer to a test.
// The text goes with the event, because the line it stands in may say something else by the time it is read.
#pragma once

namespace srup_app
{
    inline void Announce(winrt::Microsoft::UI::Xaml::UIElement const& element, winrt::hstring const& text)
    {
        using namespace winrt::Microsoft::UI::Xaml::Automation::Peers;
        if (text.empty()) return;
        try
        {
            if (auto const peer = FrameworkElementAutomationPeer::CreatePeerForElement(element))
                peer.RaiseNotificationEvent(AutomationNotificationKind::ActionCompleted, AutomationNotificationProcessing::MostRecent, text, L"SRUpscaleStatus");
        }
        catch (winrt::hresult_error const&) // nothing depends on it
        {
        }
    }
}
