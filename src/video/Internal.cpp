#include "Internal.h"

#include <algorithm>
#include <cstdio>

extern "C"
{
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/error.h>
#include <libavutil/mem.h>
}

namespace srup_video::detail
{
    std::string FileNameUtf8(std::wstring const& path)
    {
        size_t cut = path.find_last_of(kSeparators);
        return Utf8(cut == std::wstring::npos ? path : path.substr(cut + 1));
    }

    std::string AvErrorText(int err)
    {
        char buf[AV_ERROR_MAX_STRING_SIZE]{};
        if (av_strerror(err, buf, sizeof buf) < 0) std::snprintf(buf, sizeof buf, "error %d", err);
        return buf;
    }

    namespace
    {
        constexpr int kBufferSize = 64 * 1024; // read again after each jump: opening a fragmented MP4 jumps once per fragment
    }

    InputFile::~InputFile() { Close(); }

    void InputFile::Close()
    {
        if (avio_)
        {
            av_freep(&avio_->buffer);
            avio_context_free(&avio_);
        }
        file_.Close();
        size_ = limit_ = pos_ = 0;
        failed_ = false;
    }

    Status InputFile::Open(std::wstring const& path, std::function<uint64_t()> const& readableLength)
    {
        Close();
        if (FileError const e = file_.Open(path, FileAccess::Read); !e.Ok())
        {
            if (e.NotFound()) return Status::Error(Code::NotFound, "The file " + FileNameUtf8(path) + " does not exist.");
            return Status::Error(Code::Io, "The file " + FileNameUtf8(path) + " cannot be opened (" + e.Text() + ").");
        }
        size_ = file_.Size();
        limit_ = readableLength ? std::min(size_, readableLength()) : size_;

        auto* buffer = static_cast<uint8_t*>(av_malloc(kBufferSize));
        if (buffer) avio_ = avio_alloc_context(buffer, kBufferSize, 0, this, &InputFile::ReadPacket, nullptr, &InputFile::SeekPacket);
        if (!avio_)
        {
            av_free(buffer);
            Close();
            return Status::Error(Code::Internal, "Out of memory.");
        }
        return Status::Success();
    }

    int InputFile::ReadPacket(void* opaque, uint8_t* buf, int size)
    {
        auto* self = static_cast<InputFile*>(opaque);
        if (self->pos_ >= self->limit_) return AVERROR_EOF;
        uint32_t const want = uint32_t(std::min<uint64_t>(uint64_t(size), self->limit_ - self->pos_));
        uint32_t got = 0;
        if (!self->file_.ReadAt(self->pos_, buf, want, got).Ok())
        {
            self->failed_ = true;
            return AVERROR(EIO);
        }
        if (got == 0) return AVERROR_EOF;
        self->pos_ += got;
        return int(got);
    }

    int64_t InputFile::SeekPacket(void* opaque, int64_t offset, int whence)
    {
        auto* self = static_cast<InputFile*>(opaque);
        if (whence & AVSEEK_SIZE) return int64_t(self->limit_);
        whence &= ~AVSEEK_FORCE;
        int64_t base = 0;
        switch (whence)
        {
        case SEEK_SET: base = 0; break;
        case SEEK_CUR: base = int64_t(self->pos_); break;
        case SEEK_END: base = int64_t(self->limit_); break;
        default: return AVERROR(EINVAL);
        }
        int64_t to = base + offset;
        if (to < 0) return AVERROR(EINVAL);
        self->pos_ = uint64_t(to);
        return to;
    }

    void Demuxer::Close()
    {
        if (fmt) avformat_close_input(&fmt);
        file.Close();
    }

    Status Demuxer::Open(std::wstring const& path, std::function<uint64_t()> const& readableLength)
    {
        Close();
        Status s = file.Open(path, readableLength);
        if (!s) return s;
        fmt = avformat_alloc_context();
        if (!fmt) return Status::Error(Code::Internal, "Out of memory.");
        fmt->pb = file.Avio();
        fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
        int r = avformat_open_input(&fmt, Utf8(path).c_str(), nullptr, nullptr); // frees fmt on failure
        if (r < 0)
        {
            file.Close();
            if (readableLength) return Status::Error(Code::NotYet, "Not enough of the file is written yet.");
            return Status::Error(Code::Unsupported, FileNameUtf8(path) + " is not a file FFmpeg can read (" + AvErrorText(r) + ").");
        }
        r = avformat_find_stream_info(fmt, nullptr);
        if (r < 0)
        {
            Close();
            return Status::Error(Code::Unsupported, "The streams of " + FileNameUtf8(path) + " cannot be read (" + AvErrorText(r) + ").");
        }
        return Status::Success();
    }
}
