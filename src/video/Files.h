// The file calls of the video module: Files_win.cpp and Files_linux.cpp. Not part of its interface; the command-line program asks Exists.
#pragma once

#include <cstdint>
#include <string>

namespace srup_video::detail
{
    // What separates the parts of a path, and what may (on Windows both strokes).
#ifdef _WIN32
    constexpr wchar_t kSeparator = L'\\';
    constexpr wchar_t const* kSeparators = L"\\/";
#else
    constexpr wchar_t kSeparator = L'/';
    constexpr wchar_t const* kSeparators = L"/";
#endif

    // Why a call failed, as the system numbers it; 0 when it did not.
    struct FileError
    {
        unsigned long code = 0;

        bool Ok() const { return code == 0; }
        bool NotFound() const; // the file or its folder does not exist
        bool DiskFull() const;
        std::string Text() const; // "Windows error 5", "Permission denied"
    };

    enum class FileAccess
    {
        Read,   // an existing file; others may write, rename and delete it meanwhile
        Modify, // an existing file, for reading and writing; others may only read, rename and delete it
        Create, // the same, made new or emptied
        Alone,  // for reading and writing, made if missing, left as it is; closed to everybody else
    };
    // On Linux "others" are the programs that ask: this module's. There Read is not refused by Alone.

    class File
    {
    public:
        File() = default;
        ~File() { Close(); }
        File(File const&) = delete;
        File& operator=(File const&) = delete;

        FileError Open(std::wstring const& path, FileAccess access);
        void Close();
        bool IsOpen() const { return handle_ != -1; }

        uint64_t Size() const;
        // One read: up to n bytes from pos, 0 of them at the end of the file.
        FileError ReadAt(uint64_t pos, void* buf, uint32_t n, uint32_t& got) const;
        // All n bytes at pos, or an error.
        FileError WriteAt(uint64_t pos, void const* buf, uint32_t n) const;
        FileError Cut(uint64_t size) const; // the file ends there
        FileError Flush() const;            // to the device

    private:
        intptr_t handle_ = -1; // INVALID_HANDLE_VALUE, or no descriptor
    };

    bool Exists(std::wstring const& path); // a file or a folder
    bool Remove(std::wstring const& path); // a file
    void MakeFolder(std::wstring const& path); // its parent must exist; nothing happens when it is there already
    // Gives a file another name in the same folder, on the device when it returns. Without `replace` a file that has the name stays.
    FileError Rename(std::wstring const& from, std::wstring const& to, bool replace);
    // Whether two spellings of a path are the same name: on Windows without regard to case.
    bool SamePath(std::wstring const& a, std::wstring const& b);

    // The library of the NVIDIA driver that its video encoder needs and that is not here; empty when they all are. Always empty on Windows, where they
    // come with every driver. On Linux they are packages of their own, and a container gets only those its settings name.
    std::string MissingDriverLibrary();
}
