#include "adapter.h"

#include <cmath>
#include <set>
#include <stdexcept>

#include "json.h"
#include "old_color.h"
#include "tiling.h"

namespace srup {

namespace {

constexpr int kFormat = 1;
constexpr const char *kArch = "kandinsky-imagesr-2.0-4b", *kArchFlash = "kandinsky-imagesr-2.0-flash";

struct KnownRecipe {
    const char* name;
    AdapterKind kind;
    int version;  // the newest this program runs
};
constexpr KnownRecipe kRecipes[] = {
    {"colorize-two-pass", AdapterKind::Colorize, 1},
    {"tone-fields", AdapterKind::Tone, 1},
    {"restore-guided", AdapterKind::Restore, 1},
    {"colorize-guided", AdapterKind::Guided, 1},
    {"paint-photo", AdapterKind::Paint, 2},
    {"upscale-painted", AdapterKind::Upscale, 1},
    {"paint-strokes", AdapterKind::Strokes, 1},
};

std::string meta(const SafeTensors& st, const std::string& key) {
    const auto it = st.metadata().find(key);
    return it == st.metadata().end() ? std::string() : it->second;
}

[[noreturn]] void bad(const std::string& what) { throw std::runtime_error("adapter: " + what); }
[[noreturn]] void unknown(const std::string& what) { throw AdapterUnsupported("adapter: " + what); }

// A JSON object read key by key: a key nobody asked for is an error, so nothing the file says is ignored.
class Fields {
public:
    Fields(const Json& j, std::string where) : j_(j), where_(std::move(where)) {
        if (!j.is_object()) bad(where_ + " is not a JSON object");
    }
    double number(const std::string& key, double lo, double hi) {
        const Json& v = get(key);
        if (!v.is_number() || !(v.number() >= lo && v.number() <= hi))
            unknown(where_ + "." + key + " is outside what this version can run");
        return v.number();
    }
    int whole(const std::string& key, int lo, int hi) {
        const double v = number(key, lo, hi);
        if (v != std::floor(v)) unknown(where_ + "." + key + " must be a whole number");
        return static_cast<int>(v);
    }
    std::string text(const std::string& key) {
        const Json& v = get(key);
        if (!v.is_string()) bad(where_ + "." + key + " is not a text");
        return v.str();
    }
    const Json& get(const std::string& key) {
        seen_.insert(key);
        const Json* v = j_.find(key);
        if (!v) bad(where_ + " has no \"" + key + "\"");
        return *v;
    }
    bool has(const std::string& key) const { return j_.find(key) != nullptr; }
    void done() const {
        for (const auto& [k, v] : j_.object())
            if (!seen_.count(k)) unknown(where_ + " has the entry \"" + k + "\", which this version does not know");
    }

private:
    const Json& j_;
    std::string where_;
    std::set<std::string> seen_;
};

Json parse(const std::string& text, const char* what) {
    try {
        return Json::parse(text);
    } catch (const std::exception& e) {
        bad(std::string("the metadata \"") + what + "\" cannot be read: " + e.what());
    }
}

void read_keep_broad(Fields& f, AdapterRecipe& r) {
    Fields keep(f.get("keep_broad"), "recipe.keep_broad");
    r.keep_sigma = keep.number("sigma", 8.0, 1024.0);
    r.keep_gain = keep.number("gain", 0.1, 10.0);
    keep.done();
}

void read_curve(Fields& f, AdapterRecipe& r) {
    Fields curve(f.get("curve"), "recipe.curve");
    r.curve_steps = curve.whole("steps", 9, 129);
    curve.done();
}

AdapterRecipe read_recipe(const std::string& text) {
    if (text.empty()) bad("the file has no recipe");
    const Json j = parse(text, "recipe");
    AdapterRecipe r;
    Fields f(j, "recipe");
    r.name = f.text("name");
    const KnownRecipe* known = nullptr;
    for (const KnownRecipe& k : kRecipes)
        if (r.name == k.name) known = &k;
    if (!known) unknown("the recipe \"" + r.name + "\" needs another version of the program");
    r.kind = known->kind;
    r.version = f.whole("version", 1, 1 << 20);
    if (r.version > known->version)
        unknown("version " + std::to_string(r.version) + " of the recipe \"" + r.name + "\" needs a newer version of the program");
    r.strength = static_cast<float>(f.number("strength", 0.0, 4.0));
    if (r.kind == AdapterKind::Upscale) {
        const Json& scales = f.get("scales");
        if (!scales.is_array() || scales.array().empty()) bad("recipe.scales is not a list of scales");
        for (const Json& s : scales.array()) {
            const double v = s.is_number() ? s.number() : 0.0;
            if (v != 1.0 && v != 2.0 && v != 4.0) unknown("recipe.scales has a scale this version cannot run");
            r.scales.push_back(static_cast<int>(v));
        }
        read_keep_broad(f, r);
        f.done();
        return r;
    }
    if (!r.two_passes()) {
        Fields pass(f.get("pass"), "recipe.pass");
        r.first_t = static_cast<float>(pass.number("t", 1e-6, 1.0));
        r.first_long_side = pass.whole("long_side", 256, kFitCeiling);
        if (r.kind == AdapterKind::Paint && pass.has("input")) {  // left out: it learnt photos in colour too
            const std::string input = pass.text("input");
            r.grey_only = input == "grey", r.sees_own = input == "photo" && r.version >= 2;
            if (!r.grey_only && !r.sees_own) unknown("recipe.pass.input is outside what this version can run");
        }
        pass.done();
    }
    if (r.kind == AdapterKind::Strokes) {
        Fields shown(f.get("strokes"), "recipe.strokes");
        r.strokes.shown = shown.number("shown", 0.05, 1.0);
        Fields mark(shown.get("mark"), "recipe.strokes.mark");
        r.strokes.mark_a = mark.number("a", -60.0, 60.0), r.strokes.mark_b = mark.number("b", -60.0, 60.0);
        r.strokes.cell = mark.whole("cell", 1, 64);
        r.strokes.mark_below = mark.number("below", 0.0, 60.0), r.strokes.mark_none = mark.number("none", 0.0, 60.0);
        if (!(r.strokes.mark_none > r.strokes.mark_below)) unknown("recipe.strokes.mark.none must be above mark.below");
        mark.done();
        shown.done();
        f.done();
        return r;
    }
    if (r.kind == AdapterKind::Tone) {
        // two numbers between which something fades in
        auto between = [](const char* key, Fields& g, double& from, double& to) {
            from = g.number("from", 0.0, 50.0), to = g.number("to", 0.0, 50.0);
            if (!(to > from)) unknown(std::string("recipe.") + key + ".to must be above " + key + ".from");
        };
        Fields changes(f.get("changes"), "recipe.changes");
        between("changes", changes, r.tone.from, r.tone.to);
        r.tone.radius = changes.whole("radius", 1, 64);
        changes.done();
        Fields lay(f.get("lay"), "recipe.lay");
        r.tone.lay_radius = lay.whole("radius", 1, 16);
        lay.done();
        Fields color(f.get("color"), "recipe.color");
        between("color", color, r.tone.color_from, r.tone.color_to);
        color.done();
        f.done();
        return r;
    }
    if (r.kind == AdapterKind::Paint) {
        read_curve(f, r);
        if (r.version >= 2) {
            r.draws = true;
            Fields tones(f.get("tones"), "recipe.tones");
            r.tone_share = tones.number("share", 0.0, 0.95);
            r.tone_sigma = tones.number("sigma", 2.0, 256.0);
            tones.done();
            Fields draw(f.get("draw"), "recipe.draw");
            r.draw_scale = draw.whole("scale", 1, 4);
            r.draw_least = draw.whole("least", 256, 1 << 13);
            r.draw_most = draw.whole("most", r.draw_least, 1 << 13);
            draw.done();
            r.neutral = f.whole("neutral", 0, 1) != 0;
        }
        if (!r.neutral && f.has("strokes")) {
            Fields shown(f.get("strokes"), "recipe.strokes");
            r.strokes_shown = shown.number("shown", 0.05, 1.0);
            shown.done();
        }
        f.done();
        return r;
    }
    if (r.kind == AdapterKind::Restore) {
        Fields curve(f.get("curve"), "recipe.curve");
        r.restore.steps = curve.whole("steps", 9, 129);
        curve.done();
        Fields guide(f.get("guide"), "recipe.guide");
        r.restore.radius = guide.whole("radius", 4, 256);
        r.restore.eps = guide.number("eps", 0.5, 50.0);
        r.restore.remainder = guide.whole("remainder", 0, 64);
        guide.done();
        r.restore.saturation = f.number("saturation", 0.5, 2.0);
        f.done();
        return r;
    }
    Fields first(f.get("first"), "recipe.first");
    r.first_t = static_cast<float>(first.number("t", 1e-6, 1.0));
    r.first_long_side = first.whole("long_side", 256, kFitCeiling);
    if (r.kind == AdapterKind::Guided && first.text("input") != "color")
        unknown("recipe.first.input is outside what this version can run");
    first.done();
    Fields tiles(f.get("tiles"), "recipe.tiles");
    r.tile_t = static_cast<float>(tiles.number("t", 1e-6, 1.0));
    r.tile_side = tiles.whole("side", kFitFloor, kFitCeiling);
    r.tile_overlap = tiles.whole("overlap", 16, r.tile_side / 2);
    r.min_long_side = tiles.whole("min_long_side", 0, 1 << 16);
    tiles.done();
    read_keep_broad(f, r);
    if (r.kind == AdapterKind::Guided) read_curve(f, r);
    f.done();
    return r;
}

}  // namespace

AdapterInfo read_adapter_info(const SafeTensors& st) {
    const std::string kind = meta(st, "srup.kind");
    if (kind != "adapter" && kind != "signal")
        bad("not an adapter file (its metadata srup.kind is not \"adapter\" or \"signal\")");
    const std::string format = meta(st, "srup.format");
    if (format != std::to_string(kFormat)) unknown("format \"" + format + "\" needs a newer version of the program");
    const std::string arch = meta(st, "srup.arch");
    if (arch != kArch && arch != kArchFlash) unknown("made for the model \"" + arch + "\", not for " + kArch + " or " + kArchFlash);

    AdapterInfo a;
    a.flash = arch == kArchFlash;
    a.id = meta(st, "id");
    if (a.id.empty() || a.id.size() > 63 ||
        a.id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") != std::string::npos)
        bad("the id must be 1 to 63 of the characters A-Z a-z 0-9 . _ -");
    a.name = meta(st, "name");
    if (a.name.empty()) a.name = a.id;
    a.description = meta(st, "description");
    a.base_model = meta(st, "base_model");
    a.license = meta(st, "license");
    a.recipe = read_recipe(meta(st, "recipe"));

    if (kind == "signal") {
        a.form = AdapterForm::Signal;
        if (a.recipe.two_passes() || a.recipe.kind == AdapterKind::Restore)
            unknown("the recipe \"" + a.recipe.name + "\" is not run with a signal");
        for (const char* t : {kSignalModulation, kSignalBias})
            if (!st.has(t)) bad(std::string("the tensor ") + t + " is missing");
        a.light = st.has(kSignalLightModulation) && st.has(kSignalLightBias);
        if (a.light && !(a.recipe.draws && !a.recipe.neutral))
            unknown("the recipe \"" + a.recipe.name + "\" does not draw the lightness apart");
        if (st.tensors().size() != (a.light ? 4u : 2u))
            bad("a signal has two tensors, or four with those for the lightness, not " + std::to_string(st.tensors().size()));
        return a;
    }

    if (a.flash) unknown("only signals are run with the 2B model");
    if (!kOldColor && a.recipe.kind != AdapterKind::Paint)
        unknown("\"" + a.id + "\" is for one of the earlier color methods (\"" + a.recipe.name + "\"), which this version does not have");

    const std::string alphas = meta(st, "alphas");
    if (alphas.empty()) bad("the file has no alphas");
    const Json j = parse(alphas, "alphas");
    if (!j.is_object() || j.object().empty()) bad("the metadata \"alphas\" is not a list of layers");
    for (const auto& [layer, v] : j.object()) {
        if (!v.is_number() || !(v.number() > 0.0 && v.number() <= 65536.0)) bad("the alpha of " + layer + " is not a positive number");
        for (const char* half : {".lora_A.weight", ".lora_B.weight"})
            if (!st.has(layer + half)) bad("the tensor " + layer + half + " is missing");
        a.alphas[layer] = v.number();
    }
    for (const auto& [name, t] : st.tensors()) {
        const size_t p = name.rfind(".lora_");
        if (p == std::string::npos || (name.compare(p, std::string::npos, ".lora_A.weight") != 0 &&
                                       name.compare(p, std::string::npos, ".lora_B.weight") != 0))
            bad("the tensor " + name + " is not part of an adapter this version knows");
        if (!a.alphas.count(name.substr(0, p))) bad("the layer " + name.substr(0, p) + " has no alpha");
    }
    return a;
}

}  // namespace srup
