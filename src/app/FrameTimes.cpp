#include "FrameTimes.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

namespace srup_app
{
    namespace
    {
        constexpr double kEvery = 5; // seconds

        std::string Of(std::vector<double> v)
        {
            if (v.empty()) return "none";
            std::sort(v.begin(), v.end());
            auto const at = [&](double part) { return v[std::min(v.size() - 1, size_t(part * double(v.size())))]; };
            auto const over = [&](double ms) { return int(v.end() - std::upper_bound(v.begin(), v.end(), ms)); };
            char text[160];
            std::snprintf(text, sizeof text, "%d: %.1f / %.1f / %.1f, over 6.9: %d, over 16.7: %d", int(v.size()), at(0.5), at(0.99), v.back(), over(6.9), over(16.7));
            return text;
        }
    }

    std::string FrameTimes::Line(double seconds, bool normal, std::vector<double> const& wait, std::vector<double> const& draw, std::vector<double> const& lay)
    {
        if (wait.empty() && draw.empty() && lay.empty()) return {};
        char head[96];
        std::snprintf(head, sizeof head, "%.0f s, %s priority, ms median / 99 %% / longest | wait ", seconds, normal ? "normal" : "raised");
        return head + Of(wait) + " | draw " + Of(draw) + " | parts " + Of(lay);
    }

    std::string FrameTimes::Counted(uint64_t const (&n)[7], std::vector<double> const& states)
    {
        char text[200];
        std::snprintf(text, sizeof text, " | asked: %llu, again %llu, arrived %llu, later %llu | parts back %llu | painted at rest: here %lluk, beside %lluk", n[0], n[1], n[2], n[3], n[4],
                      n[5] / 1000, n[6] / 1000);
        return text + (states.empty() ? std::string() : " | states " + Of(states));
    }

    void FrameTimes::Open(std::wstring const& file)
    {
        std::ifstream in(file.c_str());
        if (!in) return;
        std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        in.close();
        std::string first = text.substr(0, text.find_first_of("\r\n"));
        while (!first.empty() && first.back() == ' ') first.pop_back();
        m_compares = first == "normal"; // (not a line of its own times)
        m_file = file;
        if (!text.empty() && text.back() != '\n') std::ofstream(m_file.c_str(), std::ios::app) << "\n";
    }

    void FrameTimes::Took(Kind kind, double ms)
    {
        if (!On()) return;
        auto const now = std::chrono::steady_clock::now();
        if (m_times[0].empty() && m_times[1].empty() && m_times[2].empty()) m_from = now;
        m_times[size_t(kind)].push_back(ms);
        if (now - m_from > std::chrono::duration<double>(kEvery)) Write();
    }

    void FrameTimes::Write()
    {
        if (!On()) return;
        double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_from).count();
        std::string const line = Line(seconds, m_compares, m_times[0], m_times[1], m_times[2]);
        std::string const counts = Counted(m_counts, m_times[3]);
        for (auto& t : m_times) t.clear();
        for (uint64_t& n : m_counts) n = 0;
        if (line.empty()) return;
        SYSTEMTIME t{};
        GetLocalTime(&t);
        char when[40];
        std::snprintf(when, sizeof when, "%04d-%02d-%02d %02d:%02d:%02d  ", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
        std::ofstream(m_file.c_str(), std::ios::app) << when << line << counts << m_slowestWas << "\n";
        m_slowest = 0, m_slowestWas.clear();
    }

    FrameTimes& Frames()
    {
        static FrameTimes frames;
        return frames;
    }
}
