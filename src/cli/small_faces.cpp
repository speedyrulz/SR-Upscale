#include "small_faces.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "common.h"

#include "../app/FaceFinder.h"
#include "../app/SmallFaces.h"
#include "../app/SoftLayer.h"
#include "../app/SoftSteps.h"

namespace {

std::shared_ptr<const srup_app::FaceNet> g_net;  // for all pictures of a batch

std::filesystem::path beside_the_program(const wchar_t* name) {
    std::wstring exe(32768, L'\0');
    exe.resize(GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size())));
    return std::filesystem::path(exe).parent_path() / name;
}

// One window drawn again, enlarged first, at the size of the result, as Redrawer (RedrawRun.h) does it. `settings`: those of the upscale, for tiles of a cut-out.
srup_status draw_window(const SmallFacesJob& in, const srup_job_settings& settings, srup_app::PixelSize size, const srup_app::PixelRect& cut, int32_t scale,
                        srup_app::RedrawnCut& out) {
    const srup_app::RedrawSteps steps = srup_app::StepsOf(srup_app::RedrawMethod::Faithful);
    const std::vector<uint8_t> px = srup_app::CutOut(srup_image_rgb8(in.input), size, cut, steps.enlarge);
    const int32_t w = cut.w * steps.enlarge, h = cut.h * steps.enlarge;
    srup_image* img = nullptr;
    if (const srup_status s = srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(w) * 3, &img); s != SRUP_OK) return s;
    const std::unique_ptr<srup_image, void (*)(srup_image*)> img_owner(img, srup_image_destroy);
    srup_job* job = nullptr;
    if (const srup_status s = srup_job_create(img, &settings, &job); s != SRUP_OK) return s;
    const std::unique_ptr<srup_job, srup_status (*)(srup_job*)> job_owner(job, srup_job_destroy);
    srup_run_options ro;
    srup_run_options_init(&ro);
    ro.tile_pipeline = in.tile_pipeline;
    if (const srup_status s = srup_engine_run(in.engine, job, &ro, in.cancel); s != SRUP_OK) return s;
    srup_grid g{};
    g.size = sizeof g;
    if (const srup_status s = srup_job_get_grid(job, &g); s != SRUP_OK) return s;
    srup_app::FloatImage large;
    large.w = g.output_width, large.h = g.output_height;
    large.px.resize(static_cast<size_t>(large.w) * large.h * 3);
    srup_blend_options bo;
    srup_blend_options_init(&bo);
    bo.mode = SRUP_BLEND_FINAL;
    bo.format = SRUP_FORMAT_RGB_F32;
    bo.pixels = large.px.data();
    bo.stride = static_cast<size_t>(large.w) * 12;
    if (const srup_status s = srup_job_blend(job, &bo, in.cancel); s != SRUP_OK) return s;
    out.picture = srup_app::Reduced(large, steps.canvas() / scale);
    out.haze = srup_app::FineShare(scale == 2 ? out.picture : srup_app::Reduced(large, steps.canvas() / 2)) < srup_app::kHazeShare;
    return SRUP_OK;
}

// What blurs a photo around its faces and stays so (SoftParts.h).
struct Soft {
    srup_app::SoftCard card;
    std::shared_ptr<const srup_app::SoftLayer> layer;  // nullptr: nothing is soft
    size_t heads = 0, flagged = 0, made = 0, laid = 0;  // faces, and 2x tiles
    double t_look = 0, t_tiles = 0, t_rest = 0;
    bool asked = false, failed = false;
};

// Whether nothing can be done after it at all: then it is not a matter of the soft parts alone.
bool ends_all(const srup_app::EngineError& e) { return e.status == SRUP_CANCELLED || e.status == SRUP_E_DEVICE_LOST; }

void no_soft_parts(Soft& soft, const srup_app::EngineError& e) {
    soft.layer = nullptr, soft.failed = true;
    std::fprintf(stderr, "note: Blurred faces could not be kept soft. (%s: %s)\n", srup_status_name(e.status), e.message.c_str());
}

srup_app::EngineError forced() {
    srup_app::EngineError e;
    e.status = SRUP_E_DEVICE_OUT_OF_MEMORY, e.message = "--small-faces-test asked for this";
    return e;
}

// Which tiles are made at 2x, what is measured and what comes of it, as the application's SoftRun does it. Nothing is laid on yet.
srup_app::EngineError work_out_soft(const SmallFacesJob& in, const srup_app::SmallFaces& faces, Soft& soft) {
    srup_app::SoftOf of;
    of.large = {in.job, [](const srup_job*) {}};
    of.id = 1;
    of.picture = {in.input, [](const srup_image*) {}};
    if (const auto e = srup_app::SoftGroundOf(*in.job, in.adapter_scales, 0, of.ground); !e.Ok()) return e;
    of.wish.input = faces.input, of.wish.heads = faces.soft.heads, of.wish.judged = faces.soft.judged;
    if (const auto e = soft.card.Open(in.device, soft.card.Releases()); !e.Ok()) return e;
    std::shared_ptr<srup_job> job;  // the 2x upscale, of which only some tiles are made
    srup_app::SoftTurn turn;
    for (;;) {
        if (const auto e = srup_app::NextSoftTurn(soft.card, of, std::move(turn.known), job.get(), in.cancel, turn); !e.Ok()) return e;
        if (turn.run.empty()) break;
        if (!job)
            if (const auto e = srup_app::NewSoftJob(of, job); !e.Ok()) return e;
        if (in.soft_fails == SmallFacesJob::Fails::Tiles) return forced();
        srup::Stopwatch sw;
        srup_run_options ro;
        srup_run_options_init(&ro);
        ro.tiles = turn.run.data(), ro.tile_count = static_cast<int32_t>(turn.run.size());
        ro.tile_pipeline = in.tile_pipeline;
        if (const srup_status s = srup_engine_run(in.engine, job.get(), &ro, in.cancel); s != SRUP_OK) return srup_app::SoftError(s);
        soft.made += turn.run.size(), soft.t_tiles += sw.seconds();
    }
    soft.flagged = turn.state.flagged.size(), soft.laid = turn.state.laid.size();
    if (!job) return {};
    srup_app::SoftTiles tiles;
    if (const auto e = srup_app::ShareSoftTiles(*job, tiles); !e.Ok()) return e;
    job.reset();
    return srup_app::MakeSoftLayer(of, turn, tiles, nullptr, in.cancel, soft.layer);
}

// `rgb`, the whole 4x result, with the soft parts. When that fails it is the plain upscale again.
srup_app::EngineError lay_soft(const SmallFacesJob& in, Soft& soft, std::vector<float>& rgb, int W, int H) {
    if (!soft.layer) return {};
    srup::Stopwatch sw;
    auto e = soft.layer->Apply(soft.card, soft.layer->JobId(), {0, 0, W, H}, rgb.data(), static_cast<size_t>(W) * 3, in.cancel);
    if (e.Ok() && in.soft_fails == SmallFacesJob::Fails::Lay) e = forced();
    soft.t_rest += sw.seconds();
    if (e.Ok() || ends_all(e)) return e;
    no_soft_parts(soft, e);
    srup_blend_options bo;
    srup_blend_options_init(&bo);
    bo.mode = SRUP_BLEND_FINAL, bo.format = SRUP_FORMAT_RGB_F32;
    bo.pixels = rgb.data(), bo.stride = static_cast<size_t>(W) * 12;
    return srup_app::SoftError(srup_job_blend(in.job, &bo, in.cancel));
}

// The end of the line about the faces.
std::string soft_text(const Soft& soft) {
    if (!soft.asked) return {};
    char buf[320];
    std::snprintf(buf, sizeof buf, "; soft parts: %s%zu of %zu faces, looked for once more in %.2f s, %zu tiles made at 2x in %.2f s, %zu of them laid on, the rest %.2f s",
                  soft.failed ? "failed, " : "", soft.failed ? 0 : soft.flagged, soft.heads, soft.t_look, soft.made, soft.t_tiles, soft.layer ? soft.laid : 0, soft.t_rest);
    return buf;
}

// The windows drawn, and all laid on `rgb`: the soft parts first, then the heads that do not lie in them. `again`: laying the soft parts on has failed, and
// `rgb` is as it was; without them other heads are rebuilt.
srup_status draw_faces(const SmallFacesJob& in, const srup_job_settings& settings, srup_app::PixelSize size, int32_t scale, srup_app::SmallFaces faces, double t_search,
                       Soft& soft, std::vector<float>& rgb, int W, int H, std::string& json, size_t& rebuilt, bool& again);

}  // namespace

void load_face_finder() {
    if (g_net) return;
    const std::filesystem::path file = beside_the_program(L"res\\faces\\faces-1.safetensors");
    std::string error;
    g_net = srup_app::FaceNet::Load(file.wstring(), error);
    if (!g_net) throw std::runtime_error("the network that finds faces: " + error + " (res\\faces\\faces-1.safetensors beside the program)");
}

std::vector<srup_app::RedEye> find_red_eyes(const srup_image* photo) {
    load_face_finder();
    std::vector<srup_app::RedEye> eyes;
    if (!srup_app::FindRedEyes(*g_net, srup_image_rgb8(photo), srup_image_width(photo), srup_image_height(photo), eyes))
        throw std::runtime_error("--red-eye: the photo could not be looked through");
    return eyes;
}

srup_status rebuild_small_faces(const SmallFacesJob& in, std::vector<float>& rgb, int W, int H, std::string& json, size_t& rebuilt) {
    rebuilt = 0;
    load_face_finder();
    srup_job_settings settings{};
    settings.size = sizeof settings;
    if (const srup_status s = srup_job_get_settings(in.job, &settings); s != SRUP_OK) return s;
    srup_grid grid{};
    grid.size = sizeof grid;
    if (const srup_status s = srup_job_get_grid(in.job, &grid); s != SRUP_OK) return s;
    const int32_t scale = grid.scale;
    const srup_app::PixelSize size{static_cast<uint32_t>(grid.width), static_cast<uint32_t>(grid.height)};
    // As the upscale, but at 4x, in tiles, and without the signal that keeps painted colors: the heads are laid back with the broad tones.
    settings.scale = 4;
    settings.timestep = 0;
    settings.tiling = SRUP_TILING_AREA;
    settings.gentle = 0;
    std::fill(std::begin(settings.upscale_adapter), std::end(settings.upscale_adapter), '\0');

    srup::Stopwatch sw;
    srup_app::FaceSearch how;
    how.stop = [&] { return srup_cancel_requested(in.cancel) != 0; };
    std::vector<srup_app::FaceBox> first, blurred;
    const srup_app::FacePhoto photo = srup_app::PhotoOf(srup_image_rgb8(in.photo), grid.width, grid.height, static_cast<size_t>(grid.width) * 3, 3, false);
    how.sure = srup_app::kWeakFace;  // for the crowds
    if (!g_net->Find(photo, how, first)) return SRUP_CANCELLED;
    const double t_search = sw.seconds();
    Soft soft;
    if (in.soft && scale == 4) {
        sw = srup::Stopwatch();
        if (!srup_app::FindBlurred(*g_net, photo, how, blurred)) return SRUP_CANCELLED;
        soft.t_look = sw.seconds();
    }
    const srup_app::SmallFaces faces = srup_app::FacesOf(std::move(first), size, scale, std::move(blurred));

    soft.asked = in.soft && scale == 4 && !faces.soft.heads.empty();
    if (soft.asked) {
        sw = srup::Stopwatch();
        soft.heads = faces.soft.heads.size();
        const srup_app::EngineError e = srup_app::SoftGuarded([&] { return work_out_soft(in, faces, soft); });
        if (ends_all(e)) return e.status;
        if (!e.Ok()) no_soft_parts(soft, e);
        soft.t_rest = sw.seconds() - soft.t_tiles;
    }
    for (bool again = true; again;)
        if (const srup_status s = draw_faces(in, settings, size, scale, faces, t_search, soft, rgb, W, H, json, rebuilt, again); s != SRUP_OK) return s;
    return SRUP_OK;
}

namespace {

srup_status draw_faces(const SmallFacesJob& in, const srup_job_settings& settings, srup_app::PixelSize size, int32_t scale, srup_app::SmallFaces faces, double t_search,
                       Soft& soft, std::vector<float>& rgb, int W, int H, std::string& json, size_t& rebuilt, bool& again) {
    again = false, rebuilt = 0;
    const auto record = [&] { return srup_app::SmallFacesJson(faces, rebuilt, soft.layer ? &soft.layer->Flagged() : nullptr); };
    if (faces.windows.empty()) {
        if (const auto e = lay_soft(in, soft, rgb, W, H); !e.Ok()) return e.status;
        json = record();
        std::printf("small faces: none (%zu found, none of them small); search %.2f s%s\n", faces.known.size(), t_search, soft_text(soft).c_str());
        std::fflush(stdout);
        return SRUP_OK;
    }

    // Heads in soft parts are not rebuilt: a sharp face in a soft picture would show. A window without any other is not drawn.
    const auto places_now = [&](size_t* covered) {
        std::vector<srup_app::RedrawPlace> places = srup_app::PlacesOf(faces, {});  // one for each window, in their order
        const size_t gone = soft.layer ? srup_app::LeaveCovered(places, faces, soft.layer->Map(), scale) : 0;
        if (covered) *covered = gone;
        return places;
    };
    std::vector<srup_app::RedrawPlace> places = places_now(nullptr);
    srup::Stopwatch sw;
    std::vector<std::shared_ptr<srup_app::RedrawnCut const>> drawn;  // nullptr: not drawn, for it is covered
    for (size_t i = 0; i < faces.windows.size(); ++i) {
        const srup_app::FaceWindow& w = faces.windows[i];
        if (places.at(i).covered) {
            drawn.push_back(nullptr);
            continue;
        }
        auto cut = std::make_shared<srup_app::RedrawnCut>();
        srup_app::FloatImage normal;
        normal.w = w.at.w * scale, normal.h = w.at.h * scale;
        for (int32_t y = 0; y < normal.h; ++y) {
            const float* row = rgb.data() + (static_cast<size_t>(w.at.y * scale + y) * W + w.at.x * scale) * 3;
            normal.px.insert(normal.px.end(), row, row + static_cast<size_t>(normal.w) * 3);
        }
        cut->haze = cut->upscaleSoft = srup_app::OutOfFocus(normal, scale);
        if (!cut->haze)
            if (const srup_status s = draw_window(in, settings, size, w.at, scale, *cut); s != SRUP_OK) return s;
        drawn.push_back(std::move(cut));
    }
    const double t_tiles = sw.seconds();

    // The faces beside those, which show only now that they are drawn; on 3x of the photo again, as in the first search
    sw = srup::Stopwatch();
    std::vector<srup_app::FacePhoto> photos;
    srup_app::FaceSearch how;
    how.stop = [&] { return srup_cancel_requested(in.cancel) != 0; };
    for (const auto& cut : drawn)
        if (cut && !cut->haze) photos.push_back(srup_app::PhotoOf(cut->picture));  // (where the upscale stays, nothing is looked for)
    how.enlarged = 3.0 / scale;
    std::vector<std::vector<srup_app::FaceBox>> found, of(drawn.size());
    if (!photos.empty() && !g_net->FindAll(photos, how, found)) return SRUP_CANCELLED;
    for (auto& boxes : found)
        for (srup_app::FaceBox& b : boxes)
            b.x0 /= scale, b.y0 /= scale, b.x1 /= scale, b.y1 /= scale;
    for (size_t i = 0, n = 0; i < drawn.size(); ++i)
        if (drawn[i] && !drawn[i]->haze && n < found.size()) of[i] = std::move(found[n++]);
    faces = srup_app::WithMore(std::move(faces), of, scale);
    const std::vector<bool> laid = srup_app::LaidOf(faces, drawn);
    if (auto settled = srup_app::Settled(faces, laid)) faces = std::move(*settled);
    const double t_second = sw.seconds();

    sw = srup::Stopwatch();
    size_t covered = 0;
    places = places_now(&covered);
    std::vector<srup_app::LayWindow> windows;
    for (size_t i = 0; i < places.size(); ++i)
        if (auto w = srup_app::FaceWindowOf(places[i], drawn.at(i), scale)) {
            rebuilt += places[i].heads.size();
            w->whole = in.whole;
            windows.push_back(std::move(*w));
        }
    srup_app::FloatImage result;
    result.w = W, result.h = H, result.px = std::move(rgb);
    const std::vector<srup_app::LayFit> fits = srup_app::FitAll(result, windows);  // by the plain upscale, as in the application, ...
    rgb = std::move(result.px);
    double t_soft = soft.t_rest;
    if (const auto e = lay_soft(in, soft, rgb, W, H); !e.Ok()) return e.status;
    if (covered && !soft.layer) {
        again = true;
        return SRUP_OK;
    }
    t_soft = soft.t_rest - t_soft;
    if (!fits.empty())  // ... and on top of the soft parts
        srup_app::LayOn(rgb.data(), static_cast<size_t>(W) * 3, {0, 0, W, H}, {static_cast<uint32_t>(W), static_cast<uint32_t>(H)}, fits);
    json = record();
    const std::string beside = covered ? ", " + std::to_string(covered) + " in soft parts" : "";
    std::printf("small faces: %zu rebuilt in %zu windows, %zu left as they are, out of focus%s (%zu faces found, %zu people in crowds, %zu of the small ones in the second search); "
                "search %.2f s, tiles %.2f s, second search %.2f s, laying back %.2f s%s%s\n",
                rebuilt, windows.size(), faces.heads.size() - rebuilt - covered, beside.c_str(), faces.known.size(), faces.crowd, faces.heads.size() - faces.first, t_search, t_tiles, t_second,
                sw.seconds() - t_soft, in.whole ? "; whole windows" : "", soft_text(soft).c_str());
    std::fflush(stdout);
    return SRUP_OK;
}

}  // namespace
