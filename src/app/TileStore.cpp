#include "TileStore.h"

#include <algorithm>

namespace srup_app
{
    TileStore::Taken TileStore::Fill(EngineJob& job, EngineJob const* before, std::wstring const& settings) const
    {
        std::deque<Kept> kept;
        {
            std::lock_guard<std::mutex> guard(m_lock);
            kept = m_kept;
        }
        Taken taken;
        for (int32_t i = 0; i < job.Grid().tile_count; ++i)
        {
            if (job.TileDone(i)) continue;
            if (Tile const tile = before && i < before->Grid().tile_count ? before->ShareTile(i) : nullptr; tile && job.TakeTile(i, *tile))
            {
                taken.before.push_back(i);
                continue;
            }
            auto const found = std::find_if(kept.rbegin(), kept.rend(), [&](Kept const& k) { return k.index == i && k.settings == settings && job.TakeTile(i, *k.tile); });
            if (found != kept.rend())
            {
                taken.kept.push_back(found->tile);
                continue;
            }
            // The photo without what is painted on it: this one's, to keep outside of that, or, when that was just taken back, the one's before it.
            for (EngineJob const* const of : {job.Before().get(), before ? before->Before().get() : nullptr})
                if (Tile tile = of && i < of->Grid().tile_count ? of->ShareTile(i) : nullptr; tile && job.TakeTile(i, *tile))
                {
                    taken.kept.push_back(std::move(tile));
                    break;
                }
        }
        return taken;
    }

    void TileStore::Replace(EngineJob const& before, Taken const& taken, std::wstring const& settings)
    {
        std::deque<Kept> more;
        for (int32_t i = 0; i < before.Grid().tile_count; ++i)
            if (std::find(taken.before.begin(), taken.before.end(), i) == taken.before.end())
                if (Tile tile = before.ShareTile(i)) more.push_back({i, settings, std::move(tile), before.TileBytes(i)});
        {
            std::lock_guard<std::mutex> guard(m_lock);
            std::erase_if(m_kept, [&](Kept const& k) { return std::find(taken.kept.begin(), taken.kept.end(), k.tile) != taken.kept.end(); });
            for (Kept& k : more) m_kept.push_back(std::move(k));
        }
        Trim(m_most);
    }

    void TileStore::Trim(uint64_t most)
    {
        std::deque<Kept> gone; // given back after the lock
        std::lock_guard<std::mutex> guard(m_lock);
        uint64_t bytes = 0;
        for (Kept const& k : m_kept) bytes += k.bytes;
        while (!m_kept.empty() && bytes > most)
        {
            bytes -= m_kept.front().bytes;
            gone.push_back(std::move(m_kept.front()));
            m_kept.pop_front();
        }
    }

    uint64_t TileStore::Bytes() const
    {
        std::lock_guard<std::mutex> guard(m_lock);
        uint64_t bytes = 0;
        for (Kept const& k : m_kept) bytes += k.bytes;
        return bytes;
    }
}
