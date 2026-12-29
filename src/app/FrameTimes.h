// How evenly the viewer draws, in numbers: every few seconds of drawing one line of times. Only where a file frame-times.txt lies beside the
// program (SRUpscale.exe), to which the lines are added; without it nothing is measured. Times only: no names, no paths, no pictures.
// The word "normal" as the file's first line: the thread that draws stays at normal priority, for a comparison.
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace srup_app
{
    class FrameTimes // of the thread that draws
    {
    public:
        enum class Kind
        {
            Wait, // from the request of a frame to its start: also what else kept the thread
            Draw, // the frame itself
            Lay,  // a finished part taken into the picture, between the frames
            State // until a picture that was to change as one was there, as after a step back
        };
        void Open(std::wstring const& file); // stays off when the file is not there
        ~FrameTimes() { Write(); }
        bool On() const { return !m_file.empty(); }
        bool Compares() const { return m_compares; } // the word is there
        void Took(Kind kind, double ms);
        // How often, and what for: at rest nothing of it.
        enum class What
        {
            Asked,       // a frame by anything but the next three
            More,        // the next frame, since one had not time for all
            Arrived,     // a frame, by a thread that has painted
            Soon,        // a frame after a while
            Laid,        // a part of the upscale by its thread
            PixelsHere,  // painted by the thread that draws, or waited for, while no slider moves
            PixelsBeside // by the threads beside it
        };
        void Counts(What what, uint64_t by = 1)
        {
            if (On()) m_counts[size_t(what)] += by;
        }
        // Where a frame of so many ms spent them, of which each line has the slowest.
        void Slow(double ms, std::string (*was)(void const*), void const* of)
        {
            if (On() && ms > m_slowest) m_slowest = ms, m_slowestWas = was(of);
        }
        static std::string Counted(uint64_t const (&counts)[7], std::vector<double> const& states);
        void Write(); // what there is so far
        // The line for so many seconds, "" without anything.
        static std::string Line(double seconds, bool normal, std::vector<double> const& wait, std::vector<double> const& draw, std::vector<double> const& lay);

        // The time of its block, unless it is off.
        class Scope
        {
        public:
            Scope(FrameTimes& times, Kind kind) : m_times(times), m_kind(kind) {}
            ~Scope()
            {
                if (m_times.On()) m_times.Took(m_kind, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_from).count());
            }
            Scope(Scope const&) = delete;
            Scope& operator=(Scope const&) = delete;

        private:
            FrameTimes& m_times;
            Kind const m_kind;
            std::chrono::steady_clock::time_point const m_from = std::chrono::steady_clock::now();
        };

    private:
        std::wstring m_file;
        bool m_compares = false;
        std::chrono::steady_clock::time_point m_from;
        std::vector<double> m_times[4];
        double m_slowest = 0;
        std::string m_slowestWas;
        uint64_t m_counts[7]{};
    };

    FrameTimes& Frames(); // the one of the application
}
