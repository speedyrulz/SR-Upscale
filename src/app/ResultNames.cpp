#ifdef _WIN32
#include <windows.h>
#else
#include <locale.h>
#include <wctype.h>
#endif

#include "ResultNames.h"

#include <cwchar>
#include <cwctype>

namespace srup_app
{
    namespace
    {
        std::wstring_view FileNameOf(std::wstring_view path)
        {
#ifdef _WIN32
            size_t p = path.find_last_of(L"\\/");
#else
            size_t p = path.find_last_of(L'/');
#endif
            return p == std::wstring_view::npos ? path : path.substr(p + 1);
        }

        std::wstring_view StemOf(std::wstring_view fileName)
        {
            size_t dot = fileName.find_last_of(L'.');
            return (dot == std::wstring_view::npos || dot == 0) ? fileName : fileName.substr(0, dot);
        }

        bool EndsWith(std::wstring const& s, std::wstring const& tail)
        {
            return s.size() > tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
        }
    }

    std::wstring LowerInvariant(std::wstring_view s)
    {
        if (s.empty()) return {};
        std::wstring out(s);
#ifdef _WIN32
        int n = LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, s.data(), static_cast<int>(s.size()), out.data(),
                              static_cast<int>(out.size()), nullptr, nullptr, 0);
        if (n <= 0) return std::wstring(s);
        out.resize(static_cast<size_t>(n));
#else
        static locale_t const invariant = newlocale(LC_CTYPE_MASK, "C.UTF-8", nullptr); // whatever the program's own is; null: the letters a to z only
        for (wchar_t& c : out) c = static_cast<wchar_t>(invariant ? towlower_l(static_cast<wint_t>(c), invariant) : std::towlower(static_cast<wint_t>(c)));
#endif
        return out;
    }

    std::wstring CleanSuffix(std::wstring_view suffix)
    {
        std::wstring clean;
        for (wchar_t c : suffix)
            if (c >= 32 && std::wcschr(L"\\/:*?\"<>|", c) == nullptr) clean.push_back(c);
        while (!clean.empty() && (clean.front() == L'_' || clean.front() == L' ')) clean.erase(clean.begin());
        while (!clean.empty() && (clean.back() == L' ' || clean.back() == L'.')) clean.pop_back();
        return clean.empty() ? std::wstring(L"upscaled") : clean;
    }

    // How much of an earlier result's stem its number and kUltraName take; npos: it is none.
    static size_t AfterSuffix(std::wstring_view fileName, std::wstring_view suffix)
    {
        if (suffix.empty()) return std::wstring::npos;
        std::wstring stem = LowerInvariant(StemOf(FileNameOf(fileName)));
        size_t const whole = stem.size();
        std::wstring const tail = L"_" + LowerInvariant(suffix), ultra = kUltraName;
        auto const ends = [&] {
            if (EndsWith(stem, tail)) return true;
            if (!EndsWith(stem, ultra) || !EndsWith(stem.substr(0, stem.size() - ultra.size()), tail)) return false;
            stem.resize(stem.size() - ultra.size());
            return true;
        };
        if (ends()) return whole - stem.size();
        // Numbered form: "_<suffix>_<digits>".
        size_t const us = stem.find_last_of(L'_');
        if (us == std::wstring::npos || us + 1 >= stem.size()) return std::wstring::npos;
        for (size_t i = us + 1; i < stem.size(); ++i)
            if (!std::iswdigit(stem[i])) return std::wstring::npos;
        stem.resize(us);
        return ends() ? whole - stem.size() : std::wstring::npos;
    }

    bool IsEarlierResultName(std::wstring_view fileName, std::wstring_view suffix) { return AfterSuffix(fileName, suffix) != std::wstring::npos; }

    bool IsTreeCopyBeside(std::wstring_view name, std::vector<std::wstring> const& names, std::wstring_view suffix)
    {
        if (suffix.empty()) return false;
        std::wstring const lower = LowerInvariant(name), tail = L"_" + LowerInvariant(suffix);
        if (!EndsWith(lower, tail)) return false;
        std::wstring const source = lower.substr(0, lower.size() - tail.size());
        for (auto const& other : names)
            if (LowerInvariant(other) == source) return true;
        return false;
    }

    std::wstring ResultStem(std::wstring_view path, std::wstring_view suffix)
    {
        std::wstring_view const name = FileNameOf(path);
        std::wstring const stem(StemOf(name));
        size_t const after = AfterSuffix(name, suffix);
        return after == std::wstring::npos ? stem + L"_" + std::wstring(suffix) : stem.substr(0, stem.size() - after);
    }

    std::wstring NumberedResultName(std::wstring_view stem, int n, std::wstring_view extension)
    {
        std::wstring name(stem);
        if (n > 1) name += L"_" + std::to_wstring(n);
        name += extension;
        return name;
    }
}
