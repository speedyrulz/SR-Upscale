// Windows: see Files.h.
#include "Files.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cwctype>

#include "Internal.h"

namespace srup_video::detail
{
    namespace
    {
        HANDLE AsHandle(intptr_t h) { return reinterpret_cast<HANDLE>(h); }

        // Where a read or a write starts.
        OVERLAPPED At(uint64_t pos)
        {
            OVERLAPPED at{};
            at.Offset = DWORD(pos & 0xFFFFFFFFu);
            at.OffsetHigh = DWORD(pos >> 32);
            return at;
        }

        FileError Result(BOOL ok) { return {ok ? 0 : GetLastError()}; }

        std::wstring Lower(std::wstring s)
        {
            for (auto& c : s) c = wchar_t(towlower(c));
            return s;
        }
    }

    std::string Utf8(std::wstring const& s)
    {
        if (s.empty()) return {};
        int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0, nullptr, nullptr);
        std::string r(size_t(n), '\0');
        WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), r.data(), n, nullptr, nullptr);
        return r;
    }

    std::wstring Wide(std::string const& s)
    {
        if (s.empty()) return {};
        int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
        std::wstring r(size_t(n), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), r.data(), n);
        return r;
    }

    bool FileError::NotFound() const { return code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND; }
    bool FileError::DiskFull() const { return code == ERROR_DISK_FULL || code == ERROR_HANDLE_DISK_FULL; }
    std::string FileError::Text() const { return "Windows error " + std::to_string(code); }

    FileError File::Open(std::wstring const& path, FileAccess access)
    {
        Close();
        DWORD const wanted = access == FileAccess::Read ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE;
        DWORD const shared = access == FileAccess::Read    ? FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
                             : access == FileAccess::Alone ? 0
                                                           : FILE_SHARE_READ | FILE_SHARE_DELETE;
        DWORD const how = access == FileAccess::Create ? CREATE_ALWAYS : access == FileAccess::Alone ? OPEN_ALWAYS : OPEN_EXISTING;
        HANDLE h = CreateFileW(path.c_str(), wanted, shared, nullptr, how, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return Result(FALSE);
        handle_ = reinterpret_cast<intptr_t>(h);
        return {};
    }

    void File::Close()
    {
        if (IsOpen()) CloseHandle(AsHandle(handle_));
        handle_ = -1;
    }

    uint64_t File::Size() const
    {
        LARGE_INTEGER size{};
        GetFileSizeEx(AsHandle(handle_), &size);
        return uint64_t(size.QuadPart);
    }

    FileError File::ReadAt(uint64_t pos, void* buf, uint32_t n, uint32_t& got) const
    {
        OVERLAPPED at = At(pos);
        DWORD read = 0;
        FileError const e = Result(ReadFile(AsHandle(handle_), buf, n, &read, &at));
        got = read;
        return e.code == ERROR_HANDLE_EOF ? FileError{} : e;
    }

    FileError File::WriteAt(uint64_t pos, void const* buf, uint32_t n) const
    {
        if (n == 0) return {};
        OVERLAPPED at = At(pos);
        DWORD done = 0;
        if (!WriteFile(AsHandle(handle_), buf, n, &done, &at)) return Result(FALSE);
        return {done == n ? 0ul : ERROR_DISK_FULL};
    }

    FileError File::Cut(uint64_t size) const
    {
        LARGE_INTEGER end;
        end.QuadPart = LONGLONG(size);
        return Result(SetFilePointerEx(AsHandle(handle_), end, nullptr, FILE_BEGIN) && SetEndOfFile(AsHandle(handle_)));
    }

    FileError File::Flush() const { return Result(FlushFileBuffers(AsHandle(handle_))); }

    bool Exists(std::wstring const& path) { return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES; }
    bool Remove(std::wstring const& path) { return DeleteFileW(path.c_str()) != FALSE; }
    void MakeFolder(std::wstring const& path) { CreateDirectoryW(path.c_str(), nullptr); }

    FileError Rename(std::wstring const& from, std::wstring const& to, bool replace)
    {
        return Result(MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH | (replace ? MOVEFILE_REPLACE_EXISTING : 0)));
    }

    bool SamePath(std::wstring const& a, std::wstring const& b) { return Lower(a) == Lower(b); }

    std::string MissingDriverLibrary() { return {}; }
}
