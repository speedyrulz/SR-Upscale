// Loading of the FFmpeg DLLs. The program links them delay-loaded, so a run that opens no video never loads them; the
// module's entry points (Reader::Open, Probe, Writer::Open, ProbeEncoders, Job) call LoadFFmpeg first and return
// Code::FfmpegMissing with a readable message when the DLLs are not there, instead of the delay-load exception.
// On Linux the program is linked with the shared libraries in its lib folder and does not start without them; LoadFFmpeg
// checks their version and their licence there, as on Windows.
#pragma once

#include <string>

#include "VideoTypes.h"

namespace srup_video
{
    // Loads avutil, swresample, swscale, avcodec, avformat and avfilter, in that order, from `folder`; with an empty
    // folder from the program's own folder, then its res\ subfolder. Safe to call often and from several threads; the
    // first success is kept for the life of the process. On Linux `folder` is not used.
    Status LoadFFmpeg(std::wstring const& folder = {});
    bool FFmpegLoaded();

    // After a successful load: "FFmpeg 8.1 (avcodec 62.28.104, avformat ..., avutil ...), LGPL version 3 or later"
    // from the libraries themselves, for the About page and the log.
    std::string FFmpegDescription();
    // The libraries' licence as avcodec_license() reports it ("LGPL version 3 or later"). Empty before a load.
    // LoadFFmpeg refuses libraries that report a GPL or nonfree licence.
    std::string FFmpegLicense();

    // FFmpeg's own messages go to stderr from this level up (FFmpeg's AV_LOG_* values: 8 fatal, 16 error, 24 warning,
    // 32 info). The default is 8: decoding right after a seek into an open GOP reports the missing reference pictures
    // as errors, which is expected there; failures reach the caller as a Status anyway. Takes effect at once, or at
    // the load when called before it.
    void SetFFmpegLogLevel(int level);
}
