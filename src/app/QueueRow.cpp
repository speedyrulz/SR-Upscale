#include "pch.h"
#include "QueueRow.h"
#include "AppContext.h"
#if __has_include("QueueRow.g.cpp")
#include "QueueRow.g.cpp"
#endif

namespace winrt::SRUpscale::implementation
{
    void QueueRow::StateText(hstring const& value)
    {
        if (value == m_state) return;
        m_state = value;
        m_changed(*this, Microsoft::UI::Xaml::Data::PropertyChangedEventArgs(L"StateText"));
    }

    void QueueRow::Resumable(bool value)
    {
        if (value == m_resumable) return;
        m_resumable = value;
        m_changed(*this, Microsoft::UI::Xaml::Data::PropertyChangedEventArgs(L"Resumable"));
    }

    hstring QueueRow::ContinueName() const { return srup_app::StrF(L"RowContinueName", {m_name}); }
    hstring QueueRow::DiscardName() const { return srup_app::StrF(L"RowDiscardName", {m_name}); }

    hstring QueueRow::ToString() const
    {
        std::wstring s(m_name);
        if (!m_folder.empty()) s += L", " + std::wstring(m_folder);
        if (!m_state.empty()) s += L", " + std::wstring(m_state);
        return hstring(s);
    }
}
