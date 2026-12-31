// Helpers shared by the module's sources (not part of its interface): text conversion, FFmpeg error text, and reading
// a file through FFmpeg's custom I/O (Unicode paths, shared with a writer, an optional readable limit).
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "Files.h"
#include "VideoTypes.h"

struct AVIOContext;
struct AVFormatContext;

namespace srup_video::detail
{
    std::string Utf8(std::wstring const& s); // this and the next: Files_win.cpp, Files_linux.cpp
    std::wstring Wide(std::string const& s); // what is no UTF-8 becomes U+FFFD
    std::string FileNameUtf8(std::wstring const& path); // the last part of a path, for messages
    std::string AvErrorText(int err);                   // FFmpeg's text for an AVERROR code

    // A file opened for reading through an AVIOContext. The file is shared for reading, writing and deletion, so a
    // writer can keep appending to it (and rename it) while it is read. Reads never go past Limit(): the readable
    // length given at Open (or the size at Open when there is none); past it the reads end as at the end of a file.
    class InputFile
    {
    public:
        InputFile() = default;
        ~InputFile();
        InputFile(InputFile const&) = delete;
        InputFile& operator=(InputFile const&) = delete;

        // readableLength: null, or how many bytes from the start may be read now (see ReaderOptions).
        Status Open(std::wstring const& path, std::function<uint64_t()> const& readableLength);
        void Close();

        AVIOContext* Avio() const { return avio_; }
        uint64_t Size() const { return size_; }   // the file's size at Open
        uint64_t Limit() const { return limit_; } // bytes that may be read
        bool Failed() const { return failed_; }   // a read failed (as opposed to reaching the limit)

    private:
        static int ReadPacket(void* opaque, uint8_t* buf, int size);
        static int64_t SeekPacket(void* opaque, int64_t offset, int whence);

        File file_;
        uint64_t size_ = 0;
        uint64_t limit_ = 0;
        uint64_t pos_ = 0;
        bool failed_ = false;
        AVIOContext* avio_ = nullptr;
    };

    // A demuxer over an InputFile: opened, stream facts read (avformat_find_stream_info).
    struct Demuxer
    {
        InputFile file;
        AVFormatContext* fmt = nullptr;

        Demuxer() = default;
        ~Demuxer() { Close(); }
        Demuxer(Demuxer const&) = delete;
        Demuxer& operator=(Demuxer const&) = delete;
        void Close();
        Status Open(std::wstring const& path, std::function<uint64_t()> const& readableLength);
    };
}
