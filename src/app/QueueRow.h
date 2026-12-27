#pragma once
#include "QueueRow.g.h"

namespace winrt::SRUpscale::implementation
{
    struct QueueRow : QueueRowT<QueueRow>
    {
        QueueRow(uint64_t id, hstring const& name, hstring const& folder) : m_id(id), m_name(name), m_folder(folder) {}

        uint64_t Id() const { return m_id; }
        hstring Name() const { return m_name; }
        hstring Folder() const { return m_folder; }
        hstring StateText() const { return m_state; }
        void StateText(hstring const& value);
        hstring ContinueName() const;
        hstring DiscardName() const;
        bool Resumable() const { return m_resumable; }
        void Resumable(bool value);

        // What a screen reader says for the row: name, folder and state.
        hstring ToString() const;

        event_token PropertyChanged(Microsoft::UI::Xaml::Data::PropertyChangedEventHandler const& handler) { return m_changed.add(handler); }
        void PropertyChanged(event_token const& token) noexcept { m_changed.remove(token); }

    private:
        uint64_t m_id;
        hstring m_name;
        hstring m_folder;
        hstring m_state;
        bool m_resumable = false;
        event<Microsoft::UI::Xaml::Data::PropertyChangedEventHandler> m_changed;
    };
}

namespace winrt::SRUpscale::factory_implementation
{
    struct QueueRow : QueueRowT<QueueRow, implementation::QueueRow>
    {
    };
}
