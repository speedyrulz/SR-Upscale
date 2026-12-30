#include "small_faces.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <utility>

#include "common.h"

#include "../app/FaceFinder.h"
#include "../app/SmallFaces.h"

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
    std::vector<srup_app::FaceBox> first;
    if (!g_net->Find(srup_app::PhotoOf(srup_image_rgb8(in.photo), grid.width, grid.height, static_cast<size_t>(grid.width) * 3, 3, false), how, first))
        return SRUP_CANCELLED;
    srup_app::SmallFaces faces = srup_app::FacesOf(std::move(first), size, scale);
    const double t_search = sw.seconds();
    if (faces.windows.empty()) {
        json = srup_app::SmallFacesJson(faces, 0);
        std::printf("small faces: none (%zu found, none of them small); search %.2f s\n", faces.known.size(), t_search);
        std::fflush(stdout);
        return SRUP_OK;
    }

    sw = srup::Stopwatch();
    std::vector<std::shared_ptr<srup_app::RedrawnCut const>> drawn;
    for (const srup_app::FaceWindow& w : faces.windows) {
        auto cut = std::make_shared<srup_app::RedrawnCut>();
        srup_app::FloatImage normal;
        normal.w = w.at.w * scale, normal.h = w.at.h * scale;
        for (int32_t y = 0; y < normal.h; ++y) {
            const float* row = rgb.data() + (static_cast<size_t>(w.at.y * scale + y) * W + w.at.x * scale) * 3;
            normal.px.insert(normal.px.end(), row, row + static_cast<size_t>(normal.w) * 3);
        }
        cut->haze = srup_app::OutOfFocus(normal, scale);
        if (!cut->haze)
            if (const srup_status s = draw_window(in, settings, size, w.at, scale, *cut); s != SRUP_OK) return s;
        drawn.push_back(std::move(cut));
    }
    const double t_tiles = sw.seconds();

    // The faces beside those, which show only now that they are drawn; on 3x of the photo again, as in the first search
    sw = srup::Stopwatch();
    std::vector<srup_app::FacePhoto> photos;
    for (const auto& cut : drawn)
        if (!cut->haze) photos.push_back(srup_app::PhotoOf(cut->picture));  // (where the upscale stays, nothing is looked for)
    how.enlarged = 3.0 / scale;
    std::vector<std::vector<srup_app::FaceBox>> found, of(drawn.size());
    if (!photos.empty() && !g_net->FindAll(photos, how, found)) return SRUP_CANCELLED;
    for (auto& boxes : found)
        for (srup_app::FaceBox& b : boxes)
            b.x0 /= scale, b.y0 /= scale, b.x1 /= scale, b.y1 /= scale;
    for (size_t i = 0, n = 0; i < drawn.size(); ++i)
        if (!drawn[i]->haze && n < found.size()) of[i] = std::move(found[n++]);
    faces = srup_app::WithMore(std::move(faces), of, scale);
    std::vector<bool> laid;
    for (const auto& cut : drawn) laid.push_back(!cut->haze);
    if (auto settled = srup_app::Settled(faces, laid)) faces = std::move(*settled);
    const double t_second = sw.seconds();

    sw = srup::Stopwatch();
    const std::vector<srup_app::RedrawPlace> places = srup_app::PlacesOf(faces, {});  // one for each window, in their order
    std::vector<srup_app::LayWindow> windows;
    for (size_t i = 0; i < places.size(); ++i)
        if (auto w = srup_app::FaceWindowOf(places[i], drawn.at(i), scale)) {
            rebuilt += places[i].heads.size();
            w->whole = in.whole;
            windows.push_back(std::move(*w));
        }
    srup_app::FloatImage result;
    result.w = W, result.h = H, result.px = std::move(rgb);
    srup_app::LayBack(result, windows, {});
    rgb = std::move(result.px);
    json = srup_app::SmallFacesJson(faces, rebuilt);
    std::printf("small faces: %zu rebuilt in %zu windows, %zu left as they are, out of focus (%zu faces found, %zu of the small ones in the second search); "
                "search %.2f s, tiles %.2f s, second search %.2f s, laying back %.2f s%s\n",
                rebuilt, windows.size(), faces.heads.size() - rebuilt, faces.known.size(), faces.heads.size() - faces.first, t_search, t_tiles, t_second, sw.seconds(),
                in.whole ? "; whole windows" : "");
    std::fflush(stdout);
    return SRUP_OK;
}
