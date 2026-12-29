#include "SkinTones.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "Engine.h"
#include "Grey.h"
#include "TouchUp.h"

namespace srup_app
{
    namespace
    {
        constexpr int32_t kCopySide = 1024; // the engine looks at no more
        static_assert(int(SkinTones::Off) == SRUP_SKIN_OFF && int(SkinTones::Auto) == SRUP_SKIN_AUTO && int(SkinTones::Low) == SRUP_SKIN_LOW &&
                      int(SkinTones::Medium) == SRUP_SKIN_MEDIUM && int(SkinTones::High) == SRUP_SKIN_HIGH);

        // The pixels with color laid on by hand, 1 for each of them: they say nothing about the photo's own colors. Empty: there are none.
        std::vector<uint8_t> Hinted(ColorStep const& color, FloatImage const& image)
        {
            std::vector<float> weight(color.hints ? size_t(image.w) * image.h : 0);
            if (weight.empty() || !color.hints->Weights({0, 0, image.w, image.h}, image.w, image.h, weight.data())) return {};
            std::vector<uint8_t> hinted(weight.size());
            for (size_t i = 0; i < weight.size(); ++i) hinted[i] = weight[i] > 0;
            return hinted;
        }
    }

    std::string WithSkinRecord(std::string const& options, SkinTones level, SkinStep const& step)
    {
        size_t const end = options.rfind('}');
        if (level == SkinTones::Off || end == std::string::npos) return options;
        srup_skin_correction const& c = step.correction;
        auto rounded = [](double v) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.3f", v);
            return std::string(text);
        };
        std::string j = std::string(", \"skin_tones\": {\"mode\": \"") + SkinTonesKey(level) + "\", \"state\": \"" +
                        (c.state == SRUP_SKIN_CORRECTED    ? "corrected"
                         : c.state == SRUP_SKIN_NOT_NEEDED ? "not_needed"
                         : c.state == SRUP_SKIN_NO_FACE    ? "no_clear_face"
                                                           : "no_skin") +
                        "\"";
        if (step.Active()) j += ", \"chroma\": " + rounded(c.chroma) + (level == SkinTones::Auto ? ", \"factor\": " + rounded(c.factor) : std::string());
        return options.substr(0, end) + j + "}" + options.substr(end);
    }

    // ---- the network -------------------------------------------------------------------------------------------

    std::shared_ptr<srup_skin_map const> SkinFinder::Find(int32_t device, FloatImage const& picture, EngineError& error)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (device < 0)
        {
            error.status = SRUP_E_NO_DEVICE;
            return nullptr;
        }
        if (m_model && m_device != device)
        {
            m_api.srup_skin_model_destroy(m_model);
            m_model = nullptr;
        }
        if (!m_model)
        {
            error = CaptureError(m_api, m_api.srup_skin_model_load(m_path.c_str(), device, &m_model));
            if (!error.Ok())
            {
                m_model = nullptr;
                return nullptr;
            }
            m_device = device;
        }
        srup_skin_map* map = nullptr;
        error = CaptureError(m_api, m_api.srup_skin_find(m_model, picture.px.data(), picture.w, picture.h, &map));
        if (!error.Ok()) return nullptr;
        return {map, [destroy = m_api.srup_skin_map_destroy](srup_skin_map const* m) { destroy(const_cast<srup_skin_map*>(m)); }};
    }

    void SkinFinder::Release() { ReleaseAround(nullptr); }

    void SkinFinder::ReleaseAround(std::function<void()> const& fn)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (m_model) m_api.srup_skin_model_destroy(m_model);
        m_model = nullptr;
        if (fn) fn();
    }

    // ---- one picture --------------------------------------------------------------------------------------------

    SkinOfPicture::Asked SkinOfPicture::AskedOf(PostOptions const& post, SkinTones level, bool whole)
    {
        Asked a;
        a.whole = whole;
        if (whole) a.fidelity = post.fidelity, a.colorFix = post.colorFix; // else it is the picture that is upscaled
        a.color = post.color;
        a.color.skin = {};
        a.level = level;
        return a;
    }

    bool SkinOfPicture::SamePicture(Asked const& a, Asked const& b)
    {
        return a.whole == b.whole && a.fidelity == b.fidelity && a.colorFix == b.colorFix;
    }

    bool SkinOfPicture::SameColors(Asked const& a, Asked const& b)
    {
        ColorStep const &p = a.color, &q = b.color;
        return p.tone.apply == q.tone.apply && p.tone.fields == q.tone.fields && p.tone.highlights == q.tone.highlights && p.tone.shadows == q.tone.shadows &&
               p.apply == q.apply && std::memcmp(&p.transform, &q.transform, sizeof(p.transform)) == 0 && p.colorize == q.colorize && p.chroma == q.chroma &&
               !p.guard == !q.guard && p.grey == q.grey && p.restore == q.restore && p.restored == q.restored && p.weight == q.weight &&
               p.hints == q.hints;
    }

    bool SkinOfPicture::Same(Asked const& a, Asked const& b)
    {
        return a.level == b.level && SamePicture(a, b) && SameColors(a, b) && a.color.keepTint == b.color.keepTint && a.color.contrast == b.color.contrast &&
               a.color.curve == b.color.curve && a.color.tones == b.color.tones && a.color.drawn == b.color.drawn && a.color.contrasted == b.color.contrasted && a.color.strength == b.color.strength;
    }

    bool SkinOfPicture::Ready(PostOptions const& post, SkinTones level, bool whole, SkinStep& out)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (!m_known || !Same(m_asked, AskedOf(post, level, whole))) return false;
        out = m_step;
        return true;
    }

    // The copy, as bytes: what a picture saved and read again would give.
    EngineError SkinOfPicture::Copy(EngineJob const& job, PostOptions const& given, bool whole)
    {
        FloatImage small;
        EngineError e;
        if (whole)
        {
            PostOptions post = given;
            post.color = {};
            post.sharpen = 0;
            post.redrawn = nullptr; // a stroke on one face must not change the others
            if (post.colorFix == ColorFix::AdaIN && !post.stats.valid) post.stats = MeasureColorStats(job);
            e = ComposeReduced(job, post, kCopySide, small);
        }
        else
        {
            EngineApi const& api = job.Api();
            srup_image const* const image = job.Image().get();
            if (!image)
            {
                e.status = SRUP_E_INVALID_ARGUMENT;
                return e;
            }
            small = ReducedCopy(api.srup_image_rgb8(image), api.srup_image_width(image), api.srup_image_height(image), kCopySide);
        }
        if (!e.Ok()) return e;
        m_width = small.w;
        m_height = small.h;
        m_plain.resize(small.px.size());
        for (size_t i = 0; i < small.px.size(); ++i) m_plain[i] = uint8_t(std::lround(std::clamp(small.px[i], 0.0f, 1.0f) * 255.0f));
        return e;
    }

    FloatImage SkinOfPicture::Colored(ColorStep const& color) const
    {
        FloatImage image;
        image.w = m_width;
        image.h = m_height;
        image.px.resize(m_plain.size());
        for (size_t i = 0; i < m_plain.size(); ++i) image.px[i] = m_plain[i] / 255.0f;
        ApplyColorStep(color, image.px.data(), image.w, image.h, {0, 0, image.w, image.h});
        return image;
    }

    EngineError SkinOfPicture::Make(PostOptions const& post, SkinTones level, bool whole, SkinFinder& finder, int32_t device, SkinStep& out)
    {
        std::lock_guard<std::mutex> making(m_making);
        if (Ready(post, level, whole, out) && !out.failed) return {};
        Asked const asked = AskedOf(post, level, whole);
        SkinStep step;
        EngineError e;
        try
        {
            e = Fill(asked, post, finder, device, step);
        }
        catch (std::bad_alloc const&)
        {
            e.status = SRUP_E_HOST_OUT_OF_MEMORY;
        }
        step.correction.size = sizeof(step.correction);
        step.correction.level = int32_t(level);
        step.mapId = m_mapId;
        step.failed = !e.Ok();
        if (step.failed)
        {
            step.correction.state = SRUP_SKIN_NONE;
            m_plain.clear(); // from the beginning the next time
        }
        out = step;
        std::lock_guard<std::mutex> guard(m_lock);
        m_known = true;
        m_asked = asked;
        m_step = step;
        return e;
    }

    EngineError SkinOfPicture::Fill(Asked const& asked, PostOptions const& post, SkinFinder& finder, int32_t device, SkinStep& step)
    {
        EngineError e;
        std::shared_ptr<EngineJob const> const job = m_job.lock();
        if (!job)
        {
            e.status = SRUP_CANCELLED;
            return e;
        }
        EngineApi const& api = job->Api();
        if (m_plain.empty() || !SamePicture(m_seen, asked))
        {
            m_plain.clear();
            m_map = nullptr;
            m_colorless = false;
            if (e = Copy(*job, post, asked.whole); !e.Ok()) return e;
        }
        if (((!m_map && !m_colorless) || !SameColors(m_seen, asked)))
        {
            ColorStep color = asked.color; // the colours in full, whatever their strength, and their contrast left out
            color.keepTint = 0;
            color.contrast = 0;
            color.curve = nullptr;
            color.toned = nullptr;
            color.contrasted = nullptr;
            color.strength = 1;
            FloatImage const image = Colored(color);
            std::vector<uint8_t> const hinted = Hinted(color, image);
            std::vector<uint8_t> bytes(image.px.size());
            for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(std::lround(std::clamp(image.px[i], 0.0f, 1.0f) * 255.0f));
            m_colorless = MeasureBlackAndWhite(bytes.data(), image.w, image.h, size_t(image.w) * 3, hinted.empty() ? nullptr : hinted.data()).blackAndWhite;
            m_map = m_colorless ? nullptr : finder.Find(device, image, e);
            static std::atomic<uint64_t> last{0};
            m_mapId = ++last;
            if (!e.Ok()) return e;
        }
        m_seen = asked;
        step.correction.size = sizeof(step.correction);
        if (m_colorless || asked.color.strength <= 0) // black-and-white or toned, or made so: there is no colour of skin to correct
        {
            step.correction.state = SRUP_SKIN_NOT_NEEDED;
            return e;
        }
        FloatImage image = Colored(asked.color);
        std::vector<uint8_t> const hinted = Hinted(asked.color, image);
        for (size_t i = 0; i < hinted.size(); ++i) // srup_skin_measure passes over what is gray
            if (float* const p = &image.px[3 * i]; hinted[i]) p[0] = p[1] = p[2] = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
        e = CaptureError(api, api.srup_skin_measure(m_map.get(), image.px.data(), image.w, image.h, int32_t(asked.level), &step.correction));
        step.apply = api.srup_skin_apply;
        step.map = m_map;
        return e;
    }

    EngineError SkinWork::Make(PostOptions& post) const
    {
        post.color.skin = {};
        if (!Wanted()) return {};
        return picture->Make(post, level, true, *finder, device, post.color.skin);
    }
}
