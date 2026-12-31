#include <windows.h>

#include "TreeCopy.h"

#include <algorithm>
#include <set>

namespace srup_app
{
    namespace
    {
        std::wstring Lower(std::wstring_view s)
        {
            if (s.empty()) return {};
            std::wstring out(s);
            int n = LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, s.data(), static_cast<int>(s.size()), out.data(),
                                  static_cast<int>(out.size()), nullptr, nullptr, 0);
            if (n <= 0) return std::wstring(s);
            out.resize(static_cast<size_t>(n));
            return out;
        }

        bool IsSep(wchar_t c) { return c == L'\\' || c == L'/'; }

        std::wstring_view FileNameOf(std::wstring_view path)
        {
            size_t p = path.find_last_of(L"\\/");
            return p == std::wstring_view::npos ? path : path.substr(p + 1);
        }

        std::wstring_view ParentOf(std::wstring_view path)
        {
            size_t p = path.find_last_of(L"\\/");
            if (p == std::wstring_view::npos) return {};
            // "D:\x" -> "D:\" (a parent that is a drive root keeps its separator)
            if (p == 2 && path.size() > 1 && path[1] == L':') return path.substr(0, 3);
            return path.substr(0, p);
        }

        // As Queue.cpp: the name before the last dot; a name that starts with its only dot is all stem.
        std::wstring_view StemOf(std::wstring_view fileName)
        {
            size_t dot = fileName.find_last_of(L'.');
            return (dot == std::wstring_view::npos || dot == 0) ? fileName : fileName.substr(0, dot);
        }

        std::wstring_view ExtensionOf(std::wstring_view fileName)
        {
            size_t dot = fileName.find_last_of(L'.');
            return (dot == std::wstring_view::npos || dot == 0) ? std::wstring_view{} : fileName.substr(dot);
        }

        std::wstring Join(std::wstring_view a, std::wstring_view b)
        {
            if (a.empty()) return std::wstring(b);
            if (b.empty()) return std::wstring(a);
            std::wstring r(a);
            if (!IsSep(r.back())) r.push_back(L'\\');
            r.append(b);
            return r;
        }

        std::wstring StripTrailingSeparators(std::wstring p)
        {
            // keep the separator of a drive root ("D:\") and of a bare "\"
            while (p.size() > 1 && IsSep(p.back()) && !(p.size() == 3 && p[1] == L':')) p.pop_back();
            return p;
        }

        // Absolute, with / as \ and no trailing separator (GetFullPathNameW also resolves "." and "..").
        std::wstring Absolute(std::wstring const& path)
        {
            if (path.empty()) return {};
            DWORD n = GetFullPathNameW(path.c_str(), 0, nullptr, nullptr);
            std::wstring full;
            if (n > 0)
            {
                full.resize(n);
                DWORD m = GetFullPathNameW(path.c_str(), n, full.data(), nullptr);
                full.resize(m > 0 && m < n ? m : 0);
            }
            if (full.empty()) full = path;
            std::replace(full.begin(), full.end(), L'/', L'\\');
            return StripTrailingSeparators(full);
        }

        bool EqualNoCase(std::wstring_view a, std::wstring_view b)
        {
            return a.size() == b.size() &&
                   CompareStringOrdinal(a.data(), static_cast<int>(a.size()), b.data(), static_cast<int>(b.size()), TRUE) == CSTR_EQUAL;
        }

        // child lies strictly inside parent (both absolute, as Absolute gives them)
        bool IsInside(std::wstring const& child, std::wstring const& parent)
        {
            if (child.size() <= parent.size()) return false;
            if (!EqualNoCase(std::wstring_view(child).substr(0, parent.size()), parent)) return false;
            return IsSep(parent.back()) || IsSep(child[parent.size()]);
        }
    }

    // ---- paths -----------------------------------------------------------------------------------------------

    std::wstring SourceRootOf(QueueItem const& item)
    {
        if (!item.root.empty()) return StripTrailingSeparators(item.root);
        return std::wstring(ParentOf(item.path));
    }

    std::wstring TreeCopyRootFor(std::wstring const& sourceRoot, Settings const& settings)
    {
        std::wstring const root = StripTrailingSeparators(sourceRoot);
        std::wstring_view const name = FileNameOf(root);
        if (name.empty() || (name.size() == 2 && name[1] == L':')) return {}; // "D:\" or "D:"
        std::wstring const where = settings.treeCopyFolder.empty() ? std::wstring(ParentOf(root)) : settings.treeCopyFolder;
        if (where.empty()) return {};
        // Beside a share's root, "\\nas\photos", there are only other shares.
        if (settings.treeCopyFolder.empty() && root.size() > 2 && IsSep(root[0]) && IsSep(root[1]) && where.find_first_of(L"\\/", 2) == std::wstring::npos)
            return {};
        return Join(where, std::wstring(name) + L"_" + settings.suffix);
    }

    std::wstring TreeCopyTarget(QueueItem const& item, Settings const& settings)
    {
        std::wstring const copyRoot = TreeCopyRootFor(SourceRootOf(item), settings);
        if (copyRoot.empty()) return {};
        std::wstring const rel = item.root.empty() ? std::wstring() : item.relativeDir;
        return Join(Join(copyRoot, rel), std::wstring(StemOf(FileNameOf(item.path))) + OutputExtension(settings.outputFormat));
    }

    bool StemInFolderOf(std::wstring const& source, std::wstring const& result)
    {
        std::wstring const stem = Lower(StemOf(FileNameOf(result)));
        WIN32_FIND_DATAW found{};
        HANDLE const files = FindFirstFileExW(Join(ParentOf(source), stem + L".*").c_str(), FindExInfoBasic, &found, FindExSearchNameMatch, nullptr, 0);
        if (files == INVALID_HANDLE_VALUE) return false;
        bool taken = false;
        do taken = !(found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && Lower(StemOf(found.cFileName)) == stem; // (not one with that short name)
        while (!taken && FindNextFileW(files, &found));
        FindClose(files);
        return taken;
    }

    TreeCopyProblem RelationOf(std::wstring const& copyRoot, std::wstring const& sourceRoot)
    {
        std::wstring const c = Absolute(copyRoot), s = Absolute(sourceRoot);
        if (EqualNoCase(c, s)) return TreeCopyProblem::Same;
        if (IsInside(c, s)) return TreeCopyProblem::Inside;
        if (IsInside(s, c)) return TreeCopyProblem::Contains;
        return TreeCopyProblem::None;
    }

    TreeCopyRefusal CheckTreeCopy(std::vector<std::wstring> const& sourceRoots, Settings const& settings)
    {
        for (auto const& root : sourceRoots)
        {
            std::wstring const copy = TreeCopyRootFor(root, settings);
            if (copy.empty()) return {TreeCopyProblem::NoFolderName, root, {}, root};
            for (auto const& other : sourceRoots)
                if (TreeCopyProblem p = RelationOf(copy, other); p != TreeCopyProblem::None) return {p, root, copy, other};
        }
        return {};
    }

    // ---- folders and sidecars ------------------------------------------------------------------------------------

    bool IsTrainerCache(std::wstring_view fileName)
    {
        std::wstring const ext = Lower(ExtensionOf(fileName));
        return ext == L".npz" || ext == L".safetensors";
    }

    std::vector<std::wstring> SidecarNames(std::wstring_view imageName, std::vector<std::wstring> const& names,
                                           ExtensionSet const& extensions)
    {
        std::wstring const stem = Lower(StemOf(FileNameOf(imageName)));
        std::vector<std::wstring> out;
        for (auto const& name : names)
        {
            if (Lower(StemOf(name)) != stem) continue;
            if (extensions.count(Lower(ExtensionOf(name)))) continue; // an image (the picture itself among them)
            if (IsTrainerCache(name)) continue;
            out.push_back(name);
        }
        return out;
    }

    std::vector<std::wstring> ListFileNames(std::wstring const& dir)
    {
        std::vector<std::wstring> names;
        WIN32_FIND_DATAW fd{};
        HANDLE h = FindFirstFileExW(Join(dir, L"*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (h == INVALID_HANDLE_VALUE) return names;
        do
        {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) names.emplace_back(fd.cFileName);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        return names;
    }

    FolderFiles::FolderFiles(ExtensionSet extensions, Lister lister)
        : m_extensions(std::move(extensions)), m_lister(lister ? std::move(lister) : Lister(ListFileNames))
    {
    }

    FolderFiles::Folder& FolderFiles::Get(std::wstring const& dir)
    {
        std::wstring key = Lower(StripTrailingSeparators(dir));
        auto it = m_folders.find(key);
        if (it != m_folders.end()) return it->second;
        Folder f;
        std::vector<std::wstring> names = m_lister(dir);
        std::sort(names.begin(), names.end());
        f.lower.reserve(names.size());
        for (auto const& name : names)
        {
            f.lower.insert(Lower(name));
            if (m_extensions.count(Lower(ExtensionOf(name))) || IsTrainerCache(name)) continue;
            f.sidecars[Lower(StemOf(name))].push_back(name);
        }
        ++m_reads;
        return m_folders.emplace(std::move(key), std::move(f)).first->second;
    }

    bool FolderFiles::Contains(std::wstring const& dir, std::wstring_view name)
    {
        return Get(dir).lower.count(Lower(name)) != 0;
    }

    std::vector<std::wstring> FolderFiles::SidecarsOf(std::wstring const& imagePath)
    {
        std::wstring const dir(ParentOf(imagePath));
        Folder& f = Get(dir);
        std::vector<std::wstring> out;
        auto it = f.sidecars.find(Lower(StemOf(FileNameOf(imagePath))));
        if (it == f.sidecars.end()) return out;
        for (auto const& name : it->second) out.push_back(Join(dir, name));
        return out;
    }

    void FolderFiles::Add(std::wstring const& dir, std::wstring const& name)
    {
        Get(dir).lower.insert(Lower(name));
    }

    // ---- a run ---------------------------------------------------------------------------------------------------

    std::vector<TreeCopyStep> PlanTreeCopy(std::vector<QueueItem> const& queue, std::vector<uint64_t> const& run,
                                           Settings const& settings, FolderFiles& sources, FolderFiles& targets,
                                           std::set<uint64_t> const& again)
    {
        std::set<uint64_t> const inRun(run.begin(), run.end());
        std::unordered_map<std::wstring, std::wstring> claimed; // lower-case target -> the source that has it
        std::vector<TreeCopyStep> steps;
        steps.reserve(run.size());
        for (auto const& item : queue)
        {
            if (item.viewOnly || item.pasted || item.kind != ItemKind::Picture) continue;
            std::wstring const target = TreeCopyTarget(item, settings);
            if (target.empty()) continue; // refused before the run (no folder name)
            std::wstring key = Lower(target);
            auto const first = claimed.find(key);
            bool const mine = inRun.count(item.id) != 0;
            if (first != claimed.end())
            {
                if (mine) steps.push_back({item.id, TreeCopyAction::Collision, target, first->second, {}});
                continue;
            }
            claimed.emplace(std::move(key), item.path);
            if (!mine) continue;
            TreeCopyStep step{item.id, TreeCopyAction::Run, target, {}, {}};
            std::wstring const dir(ParentOf(target));
            if (!again.count(item.id) && targets.Contains(dir, FileNameOf(target)))
            {
                step.action = TreeCopyAction::Done;
                for (auto const& side : sources.SidecarsOf(item.path))
                    if (!targets.Contains(dir, FileNameOf(side))) step.missingSidecars.push_back(side);
            }
            steps.push_back(std::move(step));
        }
        return steps;
    }

    SidecarCopy CopySidecars(std::vector<std::wstring> const& sources, std::wstring const& targetDir)
    {
        SidecarCopy r;
        for (auto const& src : sources)
        {
            std::wstring const name(FileNameOf(src));
            if (CopyFileW(src.c_str(), Join(targetDir, name).c_str(), TRUE))
            {
                ++r.copied;
                continue;
            }
            DWORD const e = GetLastError();
            if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) ++r.existed;
            else if (GetFileAttributesW(src.c_str()) == INVALID_FILE_ATTRIBUTES &&
                     (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND))
                r.vanished.push_back(name);
            else r.failed.emplace_back(name, static_cast<uint32_t>(e));
        }
        return r;
    }
}
