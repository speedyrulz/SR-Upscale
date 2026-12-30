#include "VideoOptions.h"

#include <cstdlib>
#include <string>

namespace srup_app
{
    EncoderSupport ParseEncoderList(std::string_view list)
    {
        EncoderSupport e;
        while (!list.empty())
        {
            size_t c = list.find(',');
            std::string_view item = list.substr(0, c);
            list = c == std::string_view::npos ? std::string_view{} : list.substr(c + 1);
            while (!item.empty() && item.front() == ' ') item.remove_prefix(1);
            while (!item.empty() && item.back() == ' ') item.remove_suffix(1);
            if (item == "nvidia") e.nvidiaH264 = true;
            else if (item == "nvidia_h265") e.nvidiaH264 = e.nvidiaH265 = true;
            else if (item == "nvidia_10bit") e.nvidiaH264 = e.nvidiaH265 = e.nvidiaH265TenBit = true;
            else if (item == "windows") e.windowsH264 = true;
        }
        return e;
    }

    EncoderSupport ProbeVideoEncoders()
    {
        char* value = nullptr;
        size_t size = 0;
        if (_dupenv_s(&value, &size, "SRUP_FAKE_ENCODERS") == 0 && value)
        {
            EncoderSupport e = ParseEncoderList(value);
            std::free(value);
            return e;
        }
        return {true, true, true, true};
    }

    std::vector<VideoEncoder> ListedEncoders(EncoderSupport const& e)
    {
        std::vector<VideoEncoder> out;
        if (e.nvidiaH264 || e.nvidiaH265) out.push_back(VideoEncoder::Nvidia);
        if (e.windowsH264) out.push_back(VideoEncoder::Windows);
        return out;
    }

    bool EncoderCan(EncoderSupport const& e, VideoEncoder enc, VideoCodec codec, int32_t bitDepth)
    {
        bool const nvidia = codec == VideoCodec::H264 ? e.nvidiaH264 && bitDepth == 8
                                                       : e.nvidiaH265 && (bitDepth == 8 || e.nvidiaH265TenBit);
        bool const windows = codec == VideoCodec::H264 && bitDepth == 8 && e.windowsH264;
        switch (enc)
        {
        case VideoEncoder::Nvidia: return nvidia;
        case VideoEncoder::Windows: return windows;
        default: return nvidia || windows;
        }
    }

    bool CanOfferH265(EncoderSupport const& e) { return e.nvidiaH265; }
    bool CanOfferTenBit(EncoderSupport const& e) { return e.nvidiaH265 && e.nvidiaH265TenBit; }

    int32_t EffectiveBitDepth(VideoSettings const& v)
    {
        return v.codec == VideoCodec::H265 && v.h265BitDepth == 10 ? 10 : 8;
    }

    ResolvedVideo ResolveVideo(VideoSettings const& v, EncoderSupport const& e, SourceStreams const& src)
    {
        ResolvedVideo r;
        r.quality = v.quality;
        r.codec = v.codec;
        r.bitDepth = EffectiveBitDepth(v);
        // Codec and bit depth first: they are what the user sees in the file; the encoder follows them.
        if (r.codec == VideoCodec::H265 && !CanOfferH265(e))
        {
            r.codec = VideoCodec::H264;
            r.bitDepth = 8;
            r.codecFellBack = true;
        }
        else if (r.codec == VideoCodec::H265 && r.bitDepth == 10 && !CanOfferTenBit(e))
        {
            r.bitDepth = 8;
            r.bitDepthFellBack = true;
        }
        VideoEncoder const wanted = v.encoder;
        if (wanted != VideoEncoder::Automatic && EncoderCan(e, wanted, r.codec, r.bitDepth)) r.encoder = wanted;
        else if (EncoderCan(e, VideoEncoder::Nvidia, r.codec, r.bitDepth)) r.encoder = VideoEncoder::Nvidia;
        else if (EncoderCan(e, VideoEncoder::Windows, r.codec, r.bitDepth)) r.encoder = VideoEncoder::Windows;
        else return r; // nothing can encode: ok stays false
        r.encoderFellBack = wanted != VideoEncoder::Automatic && r.encoder != wanted;
        r.container = v.container != VideoContainer::Automatic ? v.container
                      : src.mp4CannotHoldAudio || src.mp4CannotHoldSubtitles ? VideoContainer::Mkv
                                                                             : VideoContainer::Mp4;
        r.ok = true;
        return r;
    }

    UpscaleOptions VideoFrameOptions(UpscaleOptions o)
    {
        o.fidelity = 0;
        o.sharpen = 0;
        o.colorFix = ColorFix::None;
        o.colorRestore = ColorRestoreMode::Never;
        o.keepTint = 0;
        o.skinTones = SkinTones::Off;
        o.smallFaces = false;
        o.redEye = false;
        o.tone = false;
        o.twice = false;
        o.passes = 1;
        o.resize.mode = ResizeMode::None;
        return o;
    }
}
