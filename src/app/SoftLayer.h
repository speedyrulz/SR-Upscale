// The soft parts of one 4x result, ready to be laid on (SoftParts.h): the finished 2x tiles as a job, and the map of where they go, with their grain and
// tones. It never changes, any thread may use it, and any part of the picture gives the pixels of the whole. The preview, the file, the clipboard, the first
// pass of 16x and the command line all go through it. No WinRT, and the engine by its plain names (SoftSteps.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "SoftCard.h"
#include "SoftParts.h"
#include "SoftSteps.h"

namespace srup_app
{
    class SoftLayer
    {
    public:
        struct Sheet // SoftSheet, ready
        {
            SoftJob laid;                   // the 2x job that has its tiles and no others
            std::vector<int32_t> tiles;     // which these are, ...
            std::vector<PixelRect> tilesAt; // ... and where, in pixels of the photo
            SoftMap map;                    // not empty
        };
        struct Of
        {
            uint64_t job = 0;              // the number of the 4x result, ...
            PixelSize input;               // ... and the photo's size
            std::vector<Sheet> sheets;     // one or two, laid on one after the other
            std::vector<SoftHead> flagged; // for the record
            std::vector<uint64_t> strokes; // the hashes of those that are in it
        };
        explicit SoftLayer(Of of);

        // The same on another 4x result of this size, until that one has its own, but for what lies on `without`: nothing is worked out for it.
        SoftLayer(SoftLayer const& of, uint64_t job, std::vector<srup_rect> const& without);

        uint64_t JobId() const { return m_job; }
        PixelSize Size() const { return {m_in->of.input.w * 4, m_in->of.input.h * 4}; } // of the 4x result
        SoftMap const& Map() const { return m_in->both.cells.w ? m_in->both : m_in->of.sheets.front().map; } // for LeaveCovered (SmallFaces.h): its weights
        std::vector<SoftHead> const& Flagged() const { return m_in->of.flagged; }
        std::vector<uint64_t> const& Strokes() const { return m_in->of.strokes; }
        std::vector<Sheet> const& Sheets() const { return m_in->of.sheets; }
        uint64_t MapBytes() const; // without the jobs

        // The pixels of the 4x result that it changes, in rectangles of at most 512 a side.
        std::vector<srup_rect> Changes(srup_rect const& region) const;
        // Where a picture with `before` has to be composed again to be as with `now`; nullptr: none. With layers of two jobs that is all of both.
        static std::vector<srup_rect> Differ(SoftLayer const* before, SoftLayer const* now);
        // Lays it onto `rgb`, that part of the 4x result, 0..1, whose rows are `stride` floats apart. Of another job (the second pass of 16x): nothing. After an error
        // some of it may be there, and the pixels are of no use.
        EngineError Apply(SoftCard& card, uint64_t job, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel = nullptr) const;

    private:
        struct Part
        {
            int64_t place = 0; // in the grid of all of them, row by row
            srup_rect at{};
            uint64_t hash = 0; // of all that its pixels are made of but the 4x result
        };
        struct In // what is shared by the layers of several results
        {
            Of of;
            SoftMap both;                 // the larger weight of two sheets, and nothing else; w = 0: there is one alone
        };
        static std::vector<Part> PartsOf(Sheet const& sheet, PixelSize input);
        EngineError LayOn(SoftCard& card, Sheet const& sheet, std::vector<Part> const& parts, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel) const;
        std::shared_ptr<In const> m_in;
        std::vector<std::vector<Part>> m_parts; // of each sheet, by their place
        std::vector<Part> m_all;                // of all sheets together
        uint64_t m_job = 0;
        bool m_borrowed = false; // it was worked out for another result
    };

    // What has come of a request for soft parts (SoftRun.h). It never changes.
    struct SoftOutcome
    {
        uint64_t number = 0; // of its own, and never 0: two that may differ have two
        uint64_t job = 0;    // the number of the 4x result
        std::wstring wish;   // SoftWishText: what was asked for, and of it ...
        std::vector<uint64_t> strokes; // ... the hashes of the strokes
        bool settled = false; // it is the end; else more 4x tiles can change it
        bool failed = false;  // there are none, and strokes with Soft are as if they were not there (the design's rule 6)
        std::shared_ptr<SoftLayer const> layer; // nullptr: nothing is soft
    };

    // The last step, once NextSoftTurn has nothing more to run: nullptr when nothing is soft. `before`: an earlier layer of the same 4x result, whose job is used again
    // when the same tiles are laid.
    EngineError MakeSoftLayer(SoftOf const& of, SoftTurn const& turn, SoftTiles const& tiles, SoftLayer const* before, srup_cancel* cancel,
                              std::shared_ptr<SoftLayer const>& out);
}
