#include "worker.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <new>
#include <random>
#include <string_view>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "srup.h"

namespace srup {

using wire::Fields;
using wire::Json;
using Clock = std::chrono::steady_clock;

namespace {

Json message(const char* type) {
    Json j = Json::object();
    j.set("type", type);
    return j;
}

Json error_json(const std::string& code, const std::string& text, const std::string& id = {}) {
    Json j = message("error");
    j.set("code", code), j.set("message", text);
    if (!id.empty()) j.set("id", id);
    return j;
}

bool protocol_error(Connection& c, const std::string& why) {
    c.send(error_json("protocol", why));
    return false;
}
bool bad_field(Connection& c, const Fields& f) {
    return protocol_error(c, "'" + f.bad() + "' is missing or of the wrong type");
}

bool valid_id(const std::string& s) {
    return !s.empty() && s.size() <= 64 &&
           s.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == std::string::npos;
}

bool one_of(const std::string& s, std::initializer_list<const char*> names) {
    return std::any_of(names.begin(), names.end(), [&](const char* n) { return s == n; });
}

// The bytes of a picture's result, without compression.
uint64_t raw_result_bytes(const PictureSettings& s) {
    const size_t samples = static_cast<size_t>(s.width) * static_cast<size_t>(s.height) *
                           static_cast<size_t>(s.scale * s.scale) * 3;
    return samples + wire::low_bytes(samples, s.low_bits);
}

std::string random_text() {
    std::random_device random;
    std::string s;
    for (int i = 0; i < 4; ++i) {
        char hex[9];
        std::snprintf(hex, sizeof hex, "%08x", static_cast<unsigned>(random()));
        s += hex;
    }
    return s;
}

// The watchdog's word for its state; null when the file is not there, not fresh or says anything else.
Json watchdog_state(const std::string& path) {
    const int fd = path.empty() ? -1 : ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return {};
    struct stat st {};
    char buf[16];
    const ssize_t n = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) ? ::read(fd, buf, sizeof buf) : -1;
    ::close(fd);
    if (n <= 0 || std::abs(std::time(nullptr) - st.st_mtime) > 60) return {};
    std::string_view word(buf, static_cast<size_t>(n));
    if (word.ends_with('\n')) word.remove_suffix(1);
    for (const char* known : {"ok", "no_key", "failing"})
        if (word == known) return known;
    return {};
}

// What fn returns, or its exception as a status.
template <typename F>
Status guarded(F&& fn) {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return {"out_of_memory", "out of host memory"};
    } catch (const std::exception& e) {
        return {"engine", e.what()};
    }
}

}  // namespace

Worker::Worker(Backend& backend, const WorkerLimits& limits, std::string watchdog_file)
    : backend_(backend),
      limits_(limits),
      watchdog_file_(std::move(watchdog_file)),
      boot_(random_text()),
      gpu_(backend.gpu()) {
    gpu_thread_ = std::thread([this] { gpu_loop(); });
    finish_thread_ = std::thread([this] { finish_loop(); });
}

Worker::~Worker() {
    {
        std::lock_guard lk(m_);
        stop_ = true;
        client_ = attached_ = nullptr;
        if (load_cancel_) load_cancel_->request();
        for (const auto& [id, p] : pictures_) p->cancel.request();
    }
    cv_.notify_all();
    gpu_thread_.join();
    finish_thread_.join();
    backend_.unload(false);
}

void Worker::attach(const std::shared_ptr<Connection>& c) {
    std::lock_guard lk(m_);
    attached_ = c;
    client_ = nullptr;
}

void Worker::detach(const Connection& c) {
    std::lock_guard lk(m_);
    if (attached_.get() == &c) client_ = attached_ = nullptr;
}

/* ---- what the client sends ---- */

bool Worker::handle(Connection& c, wire::Frame& f) {
    if (f.type == "hello") return on_hello(c, f.header);
    {
        std::lock_guard lk(m_);
        if (attached_.get() != &c) return false;  // replaced meanwhile
        if (client_.get() != &c) return protocol_error(c, "the first frame must be 'hello'");
    }
    if (f.type == "load") return on_load(c, f.header);
    if (f.type == "picture") return on_picture(c, f.header);
    if (f.type == "picture_part") return on_part(c, f);
    if (f.type == "get") return on_get(c, f.header);
    if (f.type == "ack") return on_forget(c, f.header, false);
    if (f.type == "cancel") return on_forget(c, f.header, true);
    if (f.type == "ping") {
        Fields in(f.header);
        const int64_t n = in.integer("n");
        if (!in.ok()) return bad_field(c, in);
        Json j = message("pong");
        j.set("n", n);
        c.send(j);
        return true;
    }
    c.send(error_json("unknown_type", "unknown frame type"));
    return true;
}

bool Worker::on_hello(Connection& c, const Json& h) {
    Fields in(h);
    const int64_t protocol = in.integer("protocol");
    if (!in.ok()) return bad_field(c, in);
    if (protocol != wire::kProtocol) {
        c.send(error_json("version", "this worker speaks protocol " + std::to_string(wire::kProtocol)));
        return false;
    }
    in.str("app");
    if (!in.ok()) return bad_field(c, in);
    Json watchdog = watchdog_state(watchdog_file_);

    std::lock_guard lk(m_);
    if (attached_.get() != &c) return false;
    if (client_) return protocol_error(c, "a second 'hello'");
    client_ = attached_;
    Json limits = Json::object(), pictures = Json::array();
    limits.set("pictures", limits_.pictures);
    limits.set("pixels_in", limits_.pixels_in), limits.set("pixels_out", limits_.pixels_out);
    limits.set("result_bytes", limits_.result_bytes);
    for (const auto& [id, p] : pictures_) pictures.add(state_json(*p));
    Json j = message("welcome");
    j.set("protocol", wire::kProtocol), j.set("worker", SRUP_WORKER_VERSION), j.set("api", SRUP_API_VERSION);
    j.set("boot", boot_), j.set("watchdog", std::move(watchdog));
    j.set("gpu", gpu_), j.set("limits", std::move(limits));
    Json codecs = Json::array();
    for (wire::Codec one : {wire::Codec::Raw, wire::Codec::Webp, wire::Codec::Jpeg}) codecs.add(wire::codec_name(one));
    j.set("codecs", std::move(codecs));
    j.set("loaded", loaded_ ? loaded_json() : Json()), j.set("pictures", std::move(pictures));
    c.send(j);
    return true;
}

bool Worker::on_load(Connection& c, const Json& h) {
    Fields in(h);
    const LoadSettings s{in.str("model"), in.str("vae"), in.str("vae_precision"), in.str("int8_path")};
    if (!in.ok()) return bad_field(c, in);
    if (!one_of(s.model, {"int8", "flash-int8", "bf16"}) || !one_of(s.vae, {"vae", "taef1"}) ||
        !one_of(s.vae_precision, {"fp16", "bf16"}) || !one_of(s.int8_path, {"auto", "fused", "dequant"})) {
        c.send(error_json("invalid", "unknown model or model setting"));
        return true;
    }
    std::lock_guard lk(m_);
    if (loaded_ == s) {
        c.send(loaded_json());
        return true;
    }
    if (wanted_ ? wanted_ == s : loading_ == s) return true;  // `loaded` follows when it is ready
    for (const auto& [id, p] : pictures_)
        if (p->state == State::Queued || p->state == State::Running) {
            c.send(error_json("busy", "pictures are queued or running with other settings"));
            return true;
        }
    wanted_ = s;
    loaded_.reset();
    if (load_cancel_) load_cancel_->request();
    cv_.notify_all();
    return true;
}

bool Worker::on_picture(Connection& c, const Json& h) {
    Fields in(h);
    const std::string id = in.str("id");
    const int64_t width = in.integer("width"), height = in.integer("height"), scale = in.integer("scale");
    const int64_t creativity = in.integer("creativity"), low_bits = in.integer("low_bits");
    const std::string codec = in.str("codec");
    PictureSettings s;
    s.sha256 = in.str("sha256");
    s.timestep = in.number("timestep"), s.overlap = in.number("overlap");
    s.attention = in.str("attention"), s.tiling = in.str("tiling");
    s.exact_input = in.boolean("exact_input"), s.tile_pipeline = in.boolean("tile_pipeline");
    s.seed = in.integer("seed");
    const std::optional<wire::Codec> known = wire::codec_from_name(codec);
    const bool jpeg = known == wire::Codec::Jpeg;
    const int64_t quality = jpeg ? in.integer("quality") : 0;
    if (!in.ok()) return bad_field(c, in);
    if (!valid_id(id)) {
        c.send(error_json("invalid", "bad id"));
        return true;
    }
    const auto refuse = [&](const char* code, const std::string& why) {
        c.send(error_json(code, why, id));
        return true;
    };
    const bool in_range = width >= 1 && height >= 1 && (scale == 1 || scale == 2 || scale == 4) && creativity >= 0 &&
                          creativity <= 8 && s.timestep >= 0 && s.timestep <= 1e6 && s.overlap > 0 && s.overlap < 1 &&
                          one_of(s.attention, {"default", "flash2", "mea", "int8"}) &&
                          one_of(s.tiling, {"fitted", "area", "grid1024", "whole"}) && wire::valid_low_bits(low_bits) &&
                          known && (!jpeg || (low_bits == 0 && wire::valid_quality(quality))) &&
                          wire::is_sha256_hex(s.sha256);
    if (!in_range) return refuse("invalid", "a setting is out of range");
    // the sides first: their products then fit
    if (width > limits_.side || height > limits_.side || width * height > limits_.pixels_in ||
        width * height * scale * scale > limits_.pixels_out)
        return refuse("too_large", "the picture or its result is too large");
    s.width = static_cast<int>(width), s.height = static_cast<int>(height), s.scale = static_cast<int>(scale);
    s.creativity = static_cast<int>(creativity), s.low_bits = static_cast<int>(low_bits), s.codec = *known;
    s.quality = static_cast<int>(quality);

    std::lock_guard lk(m_);
    if (const auto it = pictures_.find(id); it != pictures_.end()) {
        if (!(it->second->set == s)) return refuse("id_in_use", "another picture has this id");
        c.send(state_json(*it->second));
        return true;
    }
    if (!loaded_ && !loading_ && !wanted_) return refuse("not_loaded", "no model is loaded");
    int tiles = 0;
    if (const Status st = backend_.check(s, &tiles); !st.ok()) return refuse(st.code.c_str(), st.message);
    if (static_cast<int64_t>(pictures_.size()) >= limits_.pictures) return refuse("limit", "too many pictures");
    auto p = std::make_shared<Picture>();
    p->id = id, p->set = s, p->tiles = tiles;
    p->grid = {s.width, s.height};
    p->missing = p->grid.count();
    p->have.assign(static_cast<size_t>(p->missing), false);
    if (input_held_ + p->input_bytes() > limits_.input_bytes) return refuse("limit", "too many pixels waiting");
    try {
        p->rgb = std::make_shared_for_overwrite<uint8_t[]>(p->input_bytes());
    } catch (const std::bad_alloc&) {
        return refuse("limit", "out of host memory");
    }
    input_held_ += p->input_bytes();
    pictures_[id] = p;
    c.send(state_json(*p));
    return true;
}

bool Worker::on_part(Connection& c, wire::Frame& f) {
    Fields in(f.header);
    const std::string id = in.str("id"), codec = in.str("codec"), sha = in.str("sha256");
    const int64_t index = in.integer("index");
    if (!in.ok()) return bad_field(c, in);
    PicturePtr p;
    std::shared_ptr<uint8_t[]> rgb;
    {
        std::lock_guard lk(m_);
        const auto it = pictures_.find(id);
        if (it == pictures_.end()) {
            c.send(error_json("unknown_id", "no such picture", valid_id(id) ? id : ""));
            return true;
        }
        p = it->second;
        if (index < 0 || index >= p->grid.count()) {
            c.send(error_json("invalid", "no such part", id));
            return true;
        }
        if (p->state != State::Receiving || p->have[static_cast<size_t>(index)]) return true;  // sent twice
        rgb = p->rgb;
    }
    // Only this thread writes to rgb, and nothing reads it before `have` is complete, so the lock is not needed here.
    const wire::PartRect r = p->grid.rect(static_cast<int>(index));
    const size_t stride = static_cast<size_t>(3) * static_cast<size_t>(p->set.width);
    const std::optional<wire::Codec> known = wire::codec_from_name(codec);
    const bool good =
        known && *known != wire::Codec::Jpeg && wire::sha256_hex(f.data.data(), f.data.size()) == sha &&
        wire::decode_part(
            *known, f.data.data(), f.data.size(), r.w, r.h,
            rgb.get() + static_cast<size_t>(r.y) * stride + static_cast<size_t>(3) * static_cast<size_t>(r.x), stride);
    f.data = {};
    std::unique_lock lk(m_);
    if (p->forgotten || p->state != State::Receiving) return true;
    if (!good) {
        Json j = error_json("bad_part", "the part's hash, size or codec is wrong", id);
        j.set("index", index);
        c.send(j);
        return true;
    }
    p->have[static_cast<size_t>(index)] = true;
    --p->missing;
    // The hash of the whole goes on with each row of parts, not all at the end: a `ping` waits while it runs.
    if (!p->hash) p->hash.emplace(), p->hashed_rows = 0;
    const auto columns = static_cast<ptrdiff_t>(p->grid.columns());
    const auto row_there = [&](ptrdiff_t row) {
        const auto first = p->have.begin() + row * columns;
        return row < p->grid.rows() && std::find(first, first + columns, false) == first + columns;
    };
    while (row_there(p->hashed_rows)) {
        const wire::PartRect row = p->grid.rect(p->hashed_rows++ * p->grid.columns());
        lk.unlock();
        p->hash->update(rgb.get() + static_cast<size_t>(row.y) * stride, static_cast<size_t>(row.h) * stride);
        lk.lock();
        if (p->forgotten || p->state != State::Receiving) return true;
    }
    if (p->missing > 0) return true;
    const bool whole = p->hash->hex() == p->set.sha256;
    p->hash.reset();
    if (whole) {
        complete(p);
        return true;
    }
    p->missing = p->grid.count();
    p->have.assign(p->have.size(), false);
    c.send(error_json("bad_picture", "the picture's hash is wrong; send every part again", id));
    c.send(state_json(*p));
    return true;
}

bool Worker::on_get(Connection& c, const Json& h) {
    Fields in(h);
    const std::string id = in.str("id");
    const std::vector<int64_t> parts = in.integers("parts");
    if (!in.ok()) return bad_field(c, in);
    std::lock_guard lk(m_);
    const auto it = pictures_.find(id);
    if (it == pictures_.end()) {
        c.send(error_json("unknown_id", "no such picture", valid_id(id) ? id : ""));
        return true;
    }
    const std::shared_ptr<const Result>& r = it->second->result;
    if (!r || std::any_of(parts.begin(), parts.end(),
                          [&](int64_t i) { return i < 0 || i >= static_cast<int64_t>(r->parts.size()); })) {
        c.send(error_json("invalid", r ? "no such part" : "the picture has no result yet", id));
        return true;
    }
    for (const int64_t i : parts) c.send_part(id, static_cast<int>(i), r);
    return true;
}

// `ack` and `cancel`: an id that is not known is fine.
bool Worker::on_forget(Connection& c, const Json& h, bool may_be_all) {
    if (may_be_all && !h.find("id")) {
        std::lock_guard lk(m_);
        while (!pictures_.empty()) forget(pictures_.begin()->second);
        return true;
    }
    Fields in(h);
    const std::string id = in.str("id");
    if (!in.ok()) return bad_field(c, in);
    std::lock_guard lk(m_);
    if (const auto it = pictures_.find(id); it != pictures_.end()) forget(it->second);
    return true;
}

/* ---- the pictures ---- */

Json Worker::result_json(const Picture& p, const char* type) const {
    Json j = message(type);
    j.set("id", p.id);
    if (const Result* r = p.result.get()) {
        j.set("width", r->width), j.set("height", r->height);
        j.set("parts", static_cast<int64_t>(r->parts.size())), j.set("low_bits", r->low_bits);
        j.set("seconds", r->seconds), j.set("binding", r->binding);
    }
    return j;
}

Json Worker::state_json(const Picture& p) const {
    static constexpr const char* kNames[] = {"receiving", "queued", "running", "done", "failed"};
    Json j = result_json(p, "state");
    j.set("state", kNames[static_cast<int>(p.state)]);
    j.set("tiles_done", p.tiles_done), j.set("tiles", p.tiles);
    if (p.state == State::Receiving) {
        Json missing = Json::array();
        for (size_t i = 0; i < p.have.size(); ++i)
            if (!p.have[i]) missing.add(static_cast<int64_t>(i));
        j.set("missing", std::move(missing));
    }
    if (p.state == State::Failed) j.set("code", p.code), j.set("message", p.message);
    return j;
}

Json Worker::loaded_json() const {
    Json j = message("loaded");
    j.set("model", loaded_->model), j.set("vae", loaded_->vae);
    j.set("vae_precision", loaded_->vae_precision), j.set("int8_path", loaded_->int8_path);
    j.set("binding", binding_);
    return j;
}

void Worker::tell(const Json& frame) {
    if (client_) client_->send(frame);
}

void Worker::complete(const PicturePtr& p) {
    if (!loaded_ && !loading_ && !wanted_) {
        fail(p, {"not_loaded", "no model is loaded"});
        return;
    }
    p->state = State::Queued;
    queue_.push_back(p);
    tell(state_json(*p));
    cv_.notify_all();
}

void Worker::fail(const PicturePtr& p, const Status& why) {
    p->state = State::Failed;
    p->code = why.code, p->message = why.message;
    p->cancel.request();
    std::erase(queue_, p);
    drop_input(*p);
    tell(state_json(*p));
}

void Worker::forget(PicturePtr p) {
    p->forgotten = true;
    p->cancel.request();
    std::erase(queue_, p);
    drop_input(*p);
    if (p->result) result_held_ -= p->result->bytes;
    p->result.reset();
    if (client_) client_->drop_parts(p->id);
    pictures_.erase(p->id);
    cv_.notify_all();
}

void Worker::drop_input(Picture& p) {
    if (!p.rgb) return;
    p.rgb.reset();
    input_held_ -= p.input_bytes();
}

void Worker::lose_device(std::unique_lock<std::mutex>& lk, const std::string& text) {
    std::fprintf(stderr, "srup-worker: the GPU was lost: %s\n", text.c_str());
    loaded_.reset();
    for (const auto& [id, p] : pictures_)
        if (p->state != State::Done && p->state != State::Failed) fail(p, {"device_lost", text});
    tell(error_json("device_lost", text));
    lk.unlock();
    backend_.unload(true);
    lk.lock();
}

/* ---- the threads that compute ---- */

// The results held may pass the limit by the pictures in progress only.
bool Worker::may_run() const {
    const uint64_t coming = finishing_ ? raw_result_bytes(finishing_->set) : 0;
    return loaded_ && !queue_.empty() && result_held_ + coming < limits_.result_bytes;
}

void Worker::gpu_loop() {
    std::unique_lock lk(m_);
    for (;;) {
        cv_.wait(lk, [&] { return stop_ || wanted_ || may_run(); });
        if (stop_) return;
        gpu_work_.step();
        if (wanted_) load_model(lk);
        else run_picture(lk);
        gpu_work_.rest();
    }
}

void Worker::load_model(std::unique_lock<std::mutex>& lk) {
    const LoadSettings s = *wanted_;
    wanted_.reset();
    loading_ = s;
    const auto cancel = load_cancel_ = std::make_shared<Cancel>();
    lk.unlock();
    std::optional<Clock::time_point> told;
    std::string at;
    const LoadProgress progress = [&](const char* stage, const std::string& file, uint64_t done, uint64_t total) {
        std::string next = stage + (' ' + file) + ' ' + std::to_string(done);
        if (next != at) gpu_work_.step();  // it is also called while nothing arrives
        at = std::move(next);
        const Clock::time_point now = Clock::now();
        if (told && now - *told < std::chrono::milliseconds(250)) return;
        told = now;
        Json j = message("loading");
        j.set("stage", stage), j.set("file", file), j.set("done", done), j.set("total", total);
        std::lock_guard g(m_);
        if (client_) client_->send_progress(j);
    };
    Json binding;
    const Status st = guarded([&] { return backend_.load(s, *cancel, progress, &binding); });
    lk.lock();
    loading_.reset();
    load_cancel_.reset();
    if (stop_) return;
    if (wanted_) {  // another load took its place, and needs a device that works
        if (st.code != "device_lost") return;
        std::fprintf(stderr, "srup-worker: the GPU was lost in a load no longer wanted: %s\n", st.message.c_str());
        lk.unlock();
        backend_.unload(true);
        lk.lock();
        return;
    }
    if (st.ok()) {
        std::fprintf(stderr, "srup-worker: loaded %s with %s\n", s.model.c_str(), s.vae.c_str());
        loaded_ = s;
        binding_ = std::move(binding);
        tell(loaded_json());
    } else if (st.code == "device_lost") {
        lose_device(lk, st.message);
    } else {
        std::fprintf(stderr, "srup-worker: load failed: %s: %s\n", st.code.c_str(), st.message.c_str());
        tell(error_json(st.code, st.message));
        while (!queue_.empty()) fail(PicturePtr(queue_.front()), {"not_loaded", "the model could not be loaded"});
    }
}

void Worker::run_picture(std::unique_lock<std::mutex>& lk) {
    const PicturePtr p = queue_.front();
    queue_.pop_front();
    p->state = State::Running;
    p->started = Clock::now();
    tell(state_json(*p));
    std::shared_ptr<const uint8_t[]> rgb = std::move(p->rgb);
    lk.unlock();
    std::unique_ptr<Rendered> out;
    const auto on_tile = [&](int done) {
        gpu_work_.step();
        std::lock_guard g(m_);
        if (p->forgotten || p->state != State::Running) return;
        p->tiles_done = done;
        if (client_) client_->send_progress(state_json(*p));
    };
    const Status st = guarded([&] { return backend_.run(p->set, std::move(rgb), p->cancel, on_tile, &out); });
    rgb.reset();
    lk.lock();
    input_held_ -= p->input_bytes();
    const auto wanted = [&] { return !stop_ && !p->forgotten && p->state == State::Running; };
    if (st.code == "device_lost") {
        lose_device(lk, st.message);
    } else if (!st.ok()) {
        if (wanted()) {
            std::fprintf(stderr, "srup-worker: a picture failed: %s: %s\n", st.code.c_str(), st.message.c_str());
            fail(p, st);
        }
    } else {
        gpu_work_.rest();  // the other thread's work now
        cv_.wait(lk, [&] { return !wanted() || !finishing_; });
        gpu_work_.step();
        if (wanted()) {
            finishing_ = p;
            rendered_ = std::move(out);
            cv_.notify_all();
        }
    }
    if (out) {  // cancelled: freeing the tiles takes a while
        lk.unlock();
        out.reset();
        lk.lock();
    }
}

void Worker::finish_loop() {
    std::unique_lock lk(m_);
    for (;;) {
        cv_.wait(lk, [&] { return stop_ || rendered_; });
        if (stop_) return;
        const PicturePtr p = finishing_;
        std::unique_ptr<Rendered> r = std::move(rendered_);
        lk.unlock();
        finish_work_.step();
        auto result = std::make_shared<Result>();
        const auto on_part = [&] { finish_work_.step(); };
        const Status st = guarded([&] { return encode_result(*r, p->set, p->cancel, on_part, result.get()); });
        r.reset();
        finish_work_.rest();
        lk.lock();
        finishing_.reset();
        cv_.notify_all();
        if (stop_) return;
        if (p->forgotten || p->state != State::Running) continue;
        if (!st.ok()) {
            fail(p, st);
            continue;
        }
        result->seconds = std::chrono::duration<double>(Clock::now() - p->started).count();
        std::fprintf(stderr, "srup-worker: %d x %d done: %d tiles, %.1f s, %.1f MB\n", result->width, result->height,
                     p->tiles, result->seconds, static_cast<double>(result->bytes) / 1e6);
        p->result = result;
        p->state = State::Done;
        result_held_ += result->bytes;
        tell(state_json(*p));
        tell(result_json(*p, "result"));
        if (client_)
            for (size_t i = 0; i < result->parts.size(); ++i) client_->send_part(p->id, static_cast<int>(i), result);
    }
}

}  // namespace srup
