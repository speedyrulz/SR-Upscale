// Linux: see Files.h.
#include "Files.h"

#include <cerrno>
#include <system_error>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "Internal.h"

namespace srup_video::detail
{
    namespace
    {
        FileError Failed() { return {static_cast<unsigned long>(errno)}; }

        // Files that are no files on a disk (a pipe, a device, a folder) have no size and cannot be read twice or replaced.
        FileError OnlyFiles(struct stat const& st)
        {
            if (S_ISREG(st.st_mode)) return {};
            return {static_cast<unsigned long>(S_ISDIR(st.st_mode) ? EISDIR : ESPIPE)};
        }

        FileError Synced(int fd)
        {
            int r;
            do r = ::fsync(fd);
            while (r != 0 && errno == EINTR);
            return r == 0 || errno == EINVAL || errno == ENOTSUP ? FileError{} : Failed(); // (a file system without it)
        }
    }

    std::string Utf8(std::wstring const& s)
    {
        std::string r;
        for (wchar_t const w : s)
        {
            auto c = static_cast<uint32_t>(w);
            if (c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) c = 0xFFFD;
            if (c < 0x80)
                r += static_cast<char>(c);
            else
            {
                int const more = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
                r += static_cast<char>((0xFF00u >> (more + 1)) | (c >> (6 * more)));
                for (int i = more - 1; i >= 0; --i) r += static_cast<char>(0x80 | ((c >> (6 * i)) & 0x3F));
            }
        }
        return r;
    }

    std::wstring Wide(std::string const& s)
    {
        std::wstring r;
        for (size_t i = 0; i < s.size();)
        {
            auto const b = static_cast<unsigned char>(s[i++]);
            int const more = b < 0x80 ? 0 : b >= 0xC2 && b <= 0xDF ? 1 : b >= 0xE0 && b <= 0xEF ? 2 : b >= 0xF0 && b <= 0xF4 ? 3 : -1;
            uint32_t c = more < 0 ? 0xFFFD : more == 0 ? b : b & (0x3Fu >> more);
            int left = more;
            for (; left > 0 && i < s.size() && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80; --left)
                c = (c << 6) | (static_cast<unsigned char>(s[i++]) & 0x3F);
            if (left > 0 || (more == 2 && c < 0x800) || (more == 3 && c < 0x10000) || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) c = 0xFFFD;
            r += static_cast<wchar_t>(c);
        }
        return r;
    }

    bool FileError::NotFound() const { return code == ENOENT || code == ENOTDIR; }
    bool FileError::DiskFull() const { return code == ENOSPC || code == EDQUOT; }
    std::string FileError::Text() const
    {
        if (code == EWOULDBLOCK) return "another program is writing it"; // the lock in Open
        return std::system_category().message(static_cast<int>(code));
    }

    FileError File::Open(std::wstring const& path, FileAccess access)
    {
        Close();
        std::string const name = Utf8(path);
        int const flags = access == FileAccess::Read     ? O_RDONLY | O_NONBLOCK // a pipe that nobody writes would hold the program
                          : access == FileAccess::Modify ? O_RDWR | O_NONBLOCK
                                                         : O_RDWR | O_NONBLOCK | O_CREAT;
        int const fd = ::open(name.c_str(), flags | O_CLOEXEC, 0666);
        if (fd < 0) return Failed();
        struct stat st{};
        FileError e = ::fstat(fd, &st) != 0 ? Failed() : OnlyFiles(st);
        // A second program on the same file finds the lock. Some network drives have none: then nobody is refused.
        if (e.Ok() && access != FileAccess::Read && ::flock(fd, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK) e = Failed();
        if (e.Ok() && access == FileAccess::Create && ::ftruncate(fd, 0) != 0) e = Failed(); // only now: it may have been another's
        if (!e.Ok())
        {
            ::close(fd);
            return e;
        }
        handle_ = fd;
        return {};
    }

    void File::Close()
    {
        if (IsOpen()) ::close(static_cast<int>(handle_));
        handle_ = -1;
    }

    uint64_t File::Size() const
    {
        struct stat st{};
        return ::fstat(static_cast<int>(handle_), &st) == 0 ? static_cast<uint64_t>(st.st_size) : 0;
    }

    FileError File::ReadAt(uint64_t pos, void* buf, uint32_t n, uint32_t& got) const
    {
        got = 0;
        ssize_t r;
        do r = ::pread(static_cast<int>(handle_), buf, n, static_cast<off_t>(pos));
        while (r < 0 && errno == EINTR);
        if (r < 0) return Failed();
        got = static_cast<uint32_t>(r);
        return {};
    }

    FileError File::WriteAt(uint64_t pos, void const* buf, uint32_t n) const
    {
        auto const* p = static_cast<uint8_t const*>(buf);
        while (n > 0)
        {
            ssize_t const w = ::pwrite(static_cast<int>(handle_), p, n, static_cast<off_t>(pos));
            if (w < 0 && errno == EINTR) continue;
            if (w < 0) return Failed();
            if (w == 0) return {ENOSPC};
            p += w, pos += static_cast<uint64_t>(w), n -= static_cast<uint32_t>(w);
        }
        return {};
    }

    FileError File::Cut(uint64_t size) const
    {
        return ::ftruncate(static_cast<int>(handle_), static_cast<off_t>(size)) == 0 ? FileError{} : Failed();
    }

    FileError File::Flush() const { return Synced(static_cast<int>(handle_)); }

    bool Exists(std::wstring const& path)
    {
        struct stat st{};
        return ::stat(Utf8(path).c_str(), &st) == 0;
    }

    bool Remove(std::wstring const& path) { return ::unlink(Utf8(path).c_str()) == 0; }
    void MakeFolder(std::wstring const& path) { ::mkdir(Utf8(path).c_str(), 0777); }

    FileError Rename(std::wstring const& from, std::wstring const& to, bool replace)
    {
        std::string const a = Utf8(from), b = Utf8(to);
        struct stat st{};
        if (replace)
        {
            // rename() would put the file in the place of a device or a pipe too
            if (::stat(b.c_str(), &st) == 0)
                if (FileError const e = OnlyFiles(st); !e.Ok()) return e;
            if (::rename(a.c_str(), b.c_str()) != 0) return Failed();
        }
        else if (::link(a.c_str(), b.c_str()) == 0) // unlike rename(), it never replaces a file
        {
            if (::unlink(a.c_str()) != 0) return Failed();
        }
        else
        {
            if (errno == EEXIST) return Failed();
            // no links there (FAT, some network drives)
            if (::lstat(b.c_str(), &st) == 0) return {EEXIST};
            if (::rename(a.c_str(), b.c_str()) != 0) return Failed();
        }
        // the name itself: that is in the folder
        size_t const cut = b.find_last_of('/');
        int const fd = ::open(cut == std::string::npos ? "." : b.substr(0, cut + 1).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd >= 0)
        {
            Synced(fd);
            ::close(fd);
        }
        return {};
    }

    bool SamePath(std::wstring const& a, std::wstring const& b) { return a == b; }

    std::string MissingDriverLibrary()
    {
        for (char const* name : {"libcuda.so.1", "libnvidia-encode.so.1"}) // the names FFmpeg opens
        {
            void* const library = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!library) return name;
            ::dlclose(library);
        }
        return {};
    }
}
