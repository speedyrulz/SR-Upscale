#include "Vast.h"

#include <cstdio>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <random>
#include <thread>

#include "../engine/json.h"

namespace fs = std::filesystem;
using srup::Json;

namespace srup_app
{
    namespace
    {
        using Kind = VastError::Kind;

        constexpr size_t kIgnoredFileLimit = 4u << 20;
        constexpr int kSearchLimit = 400;       // offers asked for
        constexpr size_t kIgnoredSent = 1000;   // IDs the server is asked to leave out; all are checked here
        constexpr int kPageSize = 25;           // the instance list's largest page
        constexpr int kPagesMost = 200;
        constexpr int64_t kPollMs = 5000;       // vast.ai refuses calls less than about 4.5 s apart
        constexpr int64_t kStartMs = 10 * 60000;
        constexpr int64_t kCleanUpMs = 5 * 60000;
        constexpr int64_t kSettleS = 60;        // a new machine may not show up at once: "gone" does not count before
        constexpr int64_t kPossibleS = 3600;    // of complete lists without its label, and a possible machine never was
        constexpr int kRentTries = 3;
        constexpr int kInARow = 3;              // bad readings that count
        constexpr char kProduct[] = "srup-";    // every machine of the application

        std::atomic<bool> const kNever{false};

        VastError Failed(Kind kind, std::string text = {}, int status = 0) { return {kind, status, std::move(text)}; }

        // ---- text and JSON

        // The server's words for a detail line: no control characters, at most 300 bytes, cut between characters.
        std::string CleanText(std::string_view text)
        {
            std::string out;
            for (char c : text)
            {
                auto const u = static_cast<unsigned char>(c);
                if (out.size() >= 300 && (u & 0xC0) != 0x80) break;
                if (u < 0x20 || u == 0x7F) c = ' ';
                if (c != ' ' || (!out.empty() && out.back() != ' ')) out += c;
            }
            while (!out.empty() && out.back() == ' ') out.pop_back();
            return out;
        }

        std::string Quoted(std::string_view text)
        {
            static char const hex[] = "0123456789abcdef";
            std::string out = "\"";
            for (char c : text)
            {
                auto const u = static_cast<unsigned char>(c);
                if (c == '"' || c == '\\') (out += '\\') += c;
                else if (u < 0x20) ((out += "\\u00") += hex[u >> 4]) += hex[u & 15];
                else out += c;
            }
            return out += '"';
        }

        std::string Number(double v)
        {
            char buffer[64];
            auto const end = std::to_chars(buffer, buffer + sizeof(buffer), v);
            return std::string(buffer, end.ptr);
        }

        std::optional<Json> Parse(std::string_view text)
        {
            try
            {
                return Json::parse(text);
            }
            catch (std::exception const&)
            {
                return std::nullopt;
            }
        }

        bool Get(Json const& j, char const* key, double& out)
        {
            Json const* v = j.find(key);
            if (!v || !v->is_number() || !std::isfinite(v->number())) return false;
            out = v->number();
            return true;
        }

        bool Get(Json const& j, char const* key, std::string& out)
        {
            Json const* v = j.find(key);
            if (!v || !v->is_string()) return false;
            out = v->str();
            return true;
        }

        // A whole number from 0 that a double holds exactly.
        bool Get(Json const& j, char const* key, int64_t& out)
        {
            double v = 0;
            if (!Get(j, key, v) || v < 0 || v > 9007199254740991.0 || v != std::floor(v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }

        bool Is(Json const& j, char const* key, bool value)
        {
            Json const* v = j.find(key);
            return v && v->is_bool() && v->boolean() == value;
        }

        std::string ServerText(Json const& j)
        {
            std::string text;
            for (char const* key : {"msg", "error", "detail"})
                if (Get(j, key, text) && !text.empty()) return CleanText(text);
            return {};
        }

        // What an answer or its absence means, except for a success, whose body is the caller's to judge.
        VastError ErrorOf(VastReply const& r, Json const* json)
        {
            if (r.state != VastReply::State::Answered) return Failed(Kind::Network, CleanText(r.error));
            std::string const text = json ? ServerText(*json) : std::string();
            int const s = r.status;
            if (s >= 200 && s < 300) return json ? VastError{} : Failed(Kind::BadReply, {}, s);
            if (s == 429) return Failed(Kind::Busy, text, s);
            if (s == 401) return Failed(Kind::KeyRejected, text, s);
            if (s == 404 || s == 410) return Failed(Kind::NotFound, text, s);
            if (s >= 400 && s < 500)
            {
                std::string lower = text;
                for (char& c : lower) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
                if (s == 402 || lower.find("credit") != std::string::npos || lower.find("balance") != std::string::npos)
                    return Failed(Kind::NoCredit, text, s);
                return Failed(s == 403 ? Kind::KeyRejected : Kind::Rejected, text, s);
            }
            return Failed(s >= 500 ? Kind::Server : Kind::BadReply, text, s);
        }

        std::string InstancePath(int64_t id) { return "/api/v0/instances/" + std::to_string(id) + "/"; }

        std::string UrlEncoded(std::string_view text)
        {
            static char const hex[] = "0123456789ABCDEF";
            std::string out;
            for (char c : text)
            {
                auto const u = static_cast<unsigned char>(c);
                if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '_' || c == '.' || c == '~') out += c;
                else ((out += '%') += hex[u >> 4]) += hex[u & 15];
            }
            return out;
        }

        // ---- files

        std::FILE* OpenFile(fs::path const& path, bool create)
        {
#ifdef _WIN32
            std::FILE* f = nullptr;
            return _wfopen_s(&f, path.c_str(), create ? L"wb" : L"r+b") == 0 ? f : nullptr;
#else
            return std::fopen(path.c_str(), create ? "wb" : "r+b");
#endif
        }

        bool ToDisk(std::FILE* f)
        {
#ifdef _WIN32
            return std::fflush(f) == 0 && _commit(_fileno(f)) == 0;
#else
            return std::fflush(f) == 0 && fsync(fileno(f)) == 0;
#endif
        }

        // Replaces the file as a whole; on the disk when it returns true.
        bool WriteDurably(fs::path const& path, std::string const& text)
        {
            fs::path temp = path;
            temp += ".tmp";
            std::error_code ec;
            std::FILE* f = OpenFile(temp, true);
            if (!f) return false;
            bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size() && ToDisk(f);
            ok = std::fclose(f) == 0 && ok;
            if (ok)
            {
                fs::rename(temp, path, ec);
                ok = !ec;
            }
            if (!ok)
            {
                fs::remove(temp, ec);
                return false;
            }
            // The renaming too: flushing the file under its new name writes what the file system has noted about it.
            f = OpenFile(path, false);
            if (!f) return false;
            ok = ToDisk(f);
            return std::fclose(f) == 0 && ok;
        }

        // A plain file of at most `limit` bytes.
        bool ReadAll(fs::path const& path, size_t limit, std::string& out, char const*& why)
        {
            std::error_code ec;
            out.clear();
            why = "it cannot be read";
            if (!fs::is_regular_file(path, ec) || ec)
            {
                why = "there is no such file";
                return false;
            }
            std::ifstream in(path, std::ios::binary);
            if (!in) return false;
            char buffer[65536];
            while (in.read(buffer, sizeof(buffer)) || in.gcount() > 0)
            {
                out.append(buffer, static_cast<size_t>(in.gcount()));
                if (out.size() > limit)
                {
                    why = "it is too large";
                    return false;
                }
            }
            if (!in.eof() || in.bad()) return false;
            auto const size = fs::file_size(path, ec);
            return !ec && size == out.size();
        }

        bool IsHex(std::string_view text)
        {
            return std::all_of(text.begin(), text.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
        }

        std::string RandomHex16()
        {
            static char const hex[] = "0123456789abcdef";
            std::random_device random;
            std::string out;
            for (int i = 0; i < 4; ++i)
            {
                unsigned const r = random();
                for (int shift = 0; shift < 16; shift += 4) out += hex[(r >> shift) & 15];
            }
            return out;
        }

        // "srup-<16 hex digits>-<16 hex digits>"
        bool IsLabel(std::string_view s)
        {
            return s.size() == 38 && s.starts_with(kProduct) && IsHex(s.substr(5, 16)) && s[21] == '-' && IsHex(s.substr(22));
        }

        // An address that goes to a command line later.
        bool UsableHost(std::string_view host)
        {
            return !host.empty() && host.size() <= 253 && host.front() != '-' && std::all_of(host.begin(), host.end(), [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '.' || c == '-' || c == ':';
            });
        }

        std::string_view Trimmed(std::string_view s)
        {
            size_t const first = s.find_first_not_of(" \t\r\n");
            return first == std::string_view::npos ? std::string_view() : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
        }
    }

    int64_t VastSystemClock::NowMs()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    int64_t VastSystemClock::UnixSeconds()
    {
        return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    }
    void VastSystemClock::Sleep(int64_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

    bool CleanVastKey(std::string& key)
    {
        key = std::string(Trimmed(key));
        return !key.empty() && key.size() <= 512 && std::all_of(key.begin(), key.end(), [](char c) { return c > 0x20 && c < 0x7F; });
    }

    // ---- ignored machines ----------------------------------------------------------------------------------------

    bool ReadVastIgnored(std::string_view bytes, std::vector<uint64_t>& ids)
    {
        ids.clear();
        // The text with only what matters left: digits, ' ' for what may separate thousands, 'x' for the rest.
        std::string text;
        auto const isDigit = [](unsigned c) { return c >= '0' && c <= '9'; };
        auto const separates = [](unsigned c) {
            return c == ',' || c == '.' || c == ' ' || c == '\'' || c == 0xA0 || c == 0x2009 || c == 0x2019 || c == 0x202F;
        };
        auto const add = [&](unsigned c) { text += isDigit(c) ? static_cast<char>(c) : separates(c) ? ' ' : 'x'; };
        auto const at = [&](size_t i) { return i < bytes.size() ? static_cast<unsigned>(static_cast<unsigned char>(bytes[i])) : 0u; };
        bool const little = at(0) == 0xFF && at(1) == 0xFE, big = at(0) == 0xFE && at(1) == 0xFF;
        if (little || big)
        {
            if (bytes.size() % 2 != 0) return false;
            for (size_t i = 2; i < bytes.size(); i += 2)
            {
                unsigned const c = little ? at(i) | at(i + 1) << 8 : at(i) << 8 | at(i + 1);
                if (c == 0) return false; // UTF-32, or not text
                add(c);
            }
        }
        else
        {
            for (size_t i = 0; i < bytes.size(); ++i)
            {
                unsigned const c = at(i);
                if (c == 0) return false; // UTF-16 without its mark, or not text
                if (c == 0xC2 && at(i + 1) == 0xA0) continue; // the next byte is the separator
                if (c == 0xE2 && at(i + 1) == 0x80 && (at(i + 2) == 0x89 || at(i + 2) == 0x99 || at(i + 2) == 0xAF))
                {
                    text += ' ';
                    i += 2;
                    continue;
                }
                add(c);
            }
        }

        auto const keep = [&](std::string_view digits) {
            uint64_t v = 0;
            auto const r = std::from_chars(digits.data(), digits.data() + digits.size(), v);
            if (r.ec == std::errc() && v != 0) ids.push_back(v); // a number that does not fit is no machine
        };
        struct Run
        {
            size_t begin, size;
        };
        std::vector<Run> chain; // runs of digits, each one separator from the next
        for (size_t i = 0; i < text.size();)
        {
            if (!isDigit(static_cast<unsigned char>(text[i])))
            {
                ++i;
                continue;
            }
            size_t end = i;
            while (end < text.size() && isDigit(static_cast<unsigned char>(text[end]))) ++end;
            keep(std::string_view(text).substr(i, end - i));
            if (!chain.empty() && !(chain.back().begin + chain.back().size + 1 == i && text[i - 1] == ' ')) chain.clear();
            chain.push_back({i, end - i});
            if (end - i == 3)
            {
                std::string joined = text.substr(i, 3);
                for (size_t k = chain.size() - 1; k-- > 0 && chain[k].size <= 3 && joined.size() < 18;)
                {
                    joined.insert(0, text, chain[k].begin, chain[k].size);
                    keep(joined);
                    if (chain[k].size != 3) break;
                }
            }
            i = end;
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        return true;
    }

    VastError LoadVastIgnored(VastLimits const& limits, std::vector<uint64_t>& ids)
    {
        ids.clear();
        if (!limits.ignoredFile.empty())
        {
            std::string text;
            char const* why = nullptr;
            if (!ReadAll(limits.ignoredFile, kIgnoredFileLimit, text, why)) return Failed(Kind::IgnoredList, why);
            if (!ReadVastIgnored(text, ids))
            {
                ids.clear();
                return Failed(Kind::IgnoredList, "it is not a text file");
            }
        }
        ids.insert(ids.end(), limits.ignoredByHand.begin(), limits.ignoredByHand.end());
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        return {};
    }

    static bool IsIgnored(std::vector<uint64_t> const& ids, int64_t machine)
    {
        return std::binary_search(ids.begin(), ids.end(), static_cast<uint64_t>(machine));
    }

    // ---- the estimate --------------------------------------------------------------------------------------------

    // Seconds per tile. 0.78 s was measured on a rented RTX 5060 Ti with the INT8 4B model. The README's times (0.20 s on an
    // RTX 5090 and 0.80 s on a 4060 Ti where the 5060 Ti took 0.69 s) show that vast.ai's score overstates the
    // differences, so these three have their own time, and others are scaled from the 5060 Ti: slower ones by the whole
    // score, faster ones by a part of it. A card that scores below its kind is slower by as much.
    static double TileSeconds(VastOffer const& offer)
    {
        struct Card
        {
            char const* name;
            double seconds, score; // the usual dlperf of a search on 2026-12-24
        };
        static constexpr Card cards[] = {{"RTX 5060 Ti", 0.78, 38.4}, {"RTX 5090", 0.23, 198.8}, {"RTX 4060 Ti", 0.91, 22.5}};
        double seconds = 0;
        double const score = std::max(offer.dlperf, 0.1);
        for (Card const& c : cards)
            if (offer.gpuName == c.name) seconds = c.seconds * std::max(1.0, c.score / score);
        if (seconds == 0)
        {
            double const slower = cards[0].score / score;
            seconds = cards[0].seconds * (slower > 1 ? slower : std::pow(slower, 0.75));
        }
        return std::clamp(seconds, 0.1, 20.0);
    }

    VastEstimate EstimateVast(VastJob const& job, VastOffer const& offer)
    {
        constexpr double kStart = 120;         // 40 to 80 s until it runs, then connecting and loading the model
        constexpr double kEnd = 30;
        constexpr double kImageBytes = 0.22e9; // the worker's container image
        constexpr double kLineShare = 0.7;     // of a measured line speed that a transfer gets
        constexpr double kModelMbit = 500;     // the most expected from the model's server
        constexpr double kUserUp = 10, kUserDown = 50; // Mbit/s when the user's line is not known
        auto const transfer = [](double bytes, double mbit) { return std::max(bytes, 0.0) * 8 / (std::max(mbit, 0.5) * 1e6 * kLineShare); };

        VastEstimate e;
        e.tileSeconds = std::clamp(TileSeconds(offer) * job.modelFactor, 0.05, 60.0);
        double const model = transfer(job.modelBytes, std::min(offer.downMbit, kModelMbit));
        double const up = transfer(job.bytesUp, std::min(job.userUpMbit > 0 ? job.userUpMbit : kUserUp, offer.downMbit));
        double const compute = static_cast<double>(std::max<int64_t>(job.tiles, 0)) * e.tileSeconds;
        double const down = transfer(job.bytesDown, std::min(job.userDownMbit > 0 ? job.userDownMbit : kUserDown, offer.upMbit));
        // Sending, computing and fetching overlap from one picture to the next: the slowest sets the pace, and the other
        // two add their time for one picture.
        double const slowest = std::max({up, compute, down});
        double const run = slowest + (up + compute + down - slowest) / std::max(job.pictures, 1);
        e.seconds = kStart + model + run * 1.1 + kEnd;
        double const in = kImageBytes + std::max(job.modelBytes, 0.0) + std::max(job.bytesUp, 0.0);
        e.cost = VastCostSoFar(offer, e.seconds, in, std::max(job.bytesDown, 0.0));
        e.traffic = VastCostSoFar(offer, 0, in, std::max(job.bytesDown, 0.0));
        return e;
    }

    // A GB as 10^9 bytes: if vast.ai counts 2^30, the cost is a little lower.
    double VastCostSoFar(VastOffer const& offer, double seconds, double bytesIn, double bytesOut)
    {
        return seconds / 3600 * offer.perHour + bytesIn / 1e9 * offer.downPerGb + bytesOut / 1e9 * offer.upPerGb;
    }

    // ---- offers --------------------------------------------------------------------------------------------------

    static bool ReadOffer(Json const& j, VastNeeds const& needs, VastLimits const& limits, std::vector<uint64_t> const& ignored, VastOffer& o)
    {
        std::string verification, gpuArch, cpuArch;
        double gpus = 0, cap = 0, cuda = 0, ram = 0, ports = 0, disk = 0;
        if (!Get(j, "id", o.id) || o.id <= 0 || !Get(j, "machine_id", o.machine) || o.machine <= 0 || IsIgnored(ignored, o.machine)) return false;
        if (!Get(j, "verification", verification) || verification != "verified") return false;
        if (!Is(j, "rentable", true) || !Is(j, "rented", false) || !Is(j, "is_bid", false)) return false;
        if (!Get(j, "num_gpus", gpus) || gpus != 1) return false;
        if (!Get(j, "gpu_arch", gpuArch) || gpuArch != "nvidia" || !Get(j, "cpu_arch", cpuArch) || cpuArch != "amd64") return false;
        if (!Get(j, "compute_cap", cap) || (cap != 860 && cap != 890 && cap != 1200)) return false; // what the kernels are built for
        if (!Get(j, "cuda_max_good", cuda) || cuda < 12.8) return false;
        if (!Get(j, "gpu_ram", ram) || ram < needs.gpuRamMiB || ram > 1e8) return false;
        if (!Get(j, "reliability", o.reliability) || o.reliability < limits.minReliability) return false;
        if (!Get(j, "direct_port_count", ports) || ports < 1) return false;
        if (!Get(j, "disk_space", disk) || disk < needs.diskGb) return false;
        if (!Get(j, "dph_total", o.perHour) || o.perHour <= 0 || o.perHour > limits.maxPerHour) return false;
        if (!Get(j, "duration", o.contractSeconds) || o.contractSeconds < needs.maxMinutes * 60.0) return false;
        double hosting = 0;
        o.datacenter = Get(j, "hosting_type", hosting) && hosting == 1;
        if (limits.datacenterOnly && !o.datacenter) return false;
        // What the estimate needs.
        if (!Get(j, "dlperf", o.dlperf) || !Get(j, "inet_down", o.downMbit) || !Get(j, "inet_up", o.upMbit)) return false;
        if (!Get(j, "inet_down_cost", o.downPerGb) || o.downPerGb < 0 || !Get(j, "inet_up_cost", o.upPerGb) || o.upPerGb < 0) return false;
        o.gpuRamMiB = static_cast<int>(ram);
        o.diskGb = needs.diskGb;
        if (std::string s; Get(j, "gpu_name", s)) o.gpuName = CleanText(s);
        if (std::string s; Get(j, "geolocation", s)) o.location = CleanText(s);
        o.estimate = EstimateVast(needs.job, o);
        o.overRunLimit = !(o.estimate.cost <= limits.maxPerRun);
        o.overTimeLimit = !(o.estimate.seconds <= needs.maxMinutes * 60.0);
        return true;
    }

    bool ReadVastOffers(std::string_view reply, VastNeeds const& needs, VastLimits const& limits, std::vector<uint64_t> const& ignored,
                        std::vector<VastOffer>& offers)
    {
        offers.clear();
        auto const json = Parse(reply);
        Json const* list = json ? json->find("offers") : nullptr;
        if (!list || !list->is_array()) return false;
        for (Json const& j : list->array())
            if (VastOffer o; ReadOffer(j, needs, limits, ignored, o)) offers.push_back(std::move(o));
        std::sort(offers.begin(), offers.end(), [](VastOffer const& a, VastOffer const& b) {
            if (a.estimate.cost != b.estimate.cost) return a.estimate.cost < b.estimate.cost;
            if (a.perHour != b.perHour) return a.perHour < b.perHour;
            return a.machine != b.machine ? a.machine < b.machine : a.id < b.id;
        });
        return true;
    }

    // ---- the journal ---------------------------------------------------------------------------------------------

    void VastJournal::SetAside(fs::path const& file)
    {
        if (std::find(m_damaged.begin(), m_damaged.end(), file) != m_damaged.end()) return;
        m_damaged.push_back(file);
        fs::path copy = file;
        copy += ".damaged";
        std::error_code ec;
        fs::copy_file(file, copy, fs::copy_options::overwrite_existing, ec);
    }

    bool VastJournal::Open()
    {
        if (!m_install.empty()) return true;
        std::error_code ec;
        fs::create_directories(m_folder, ec);
        fs::path const file = m_folder / "install-id";
        auto const status = fs::status(file, ec);
        if (status.type() != fs::file_type::not_found)
        {
            std::string text;
            char const* why = nullptr;
            if (!ReadAll(file, 4096, text, why)) return false; // there, but perhaps only in use: no new ID over it
            std::string_view const id = Trimmed(text);
            if (id.size() == 16 && IsHex(id))
            {
                m_install = std::string(id);
                return true;
            }
            // Machines with the old ID are still found by their entries here, or listed as from elsewhere.
            SetAside(file);
        }
        std::string const id = RandomHex16();
        if (!WriteDurably(file, id + "\n")) return false;
        m_install = id;
        return true;
    }

    std::string VastJournal::NewLabel() const { return kProduct + m_install + "-" + RandomHex16(); }

    bool VastJournal::OurPrefix(std::string_view label) const
    {
        return !m_install.empty() && IsLabel(label) && label.substr(5, 16) == m_install;
    }

    bool VastJournal::Entries(std::vector<VastEntry>& entries)
    {
        entries.clear();
        std::error_code ec;
        fs::directory_iterator it(m_folder, ec);
        for (; !ec && it != fs::directory_iterator(); it.increment(ec))
        {
            fs::path const& file = it->path();
            if (file.extension() != ".json") continue;
            VastEntry e;
            fs::path const stem = file.stem();
            for (auto const c : stem.native()) e.label += c > 0x20 && c < 0x7F ? static_cast<char>(c) : '?';
            if (!IsLabel(e.label)) continue;
            std::string text, label;
            char const* why = nullptr;
            std::optional<Json> json;
            if (ReadAll(file, 65536, text, why)) json = Parse(text);
            VastEntry read = e;
            if (json && Get(*json, "label", label) && label == e.label && Get(*json, "offer", read.offer) && Get(*json, "machine", read.machine) &&
                Get(*json, "price", read.perHour) && Get(*json, "time", read.time) && Get(*json, "instance", read.id) &&
                Get(*json, "missing_since", read.missingSince))
                e = read;
            else SetAside(file); // the name is enough to look for the machine
            entries.push_back(std::move(e));
        }
        if (ec) entries.clear();
        std::sort(entries.begin(), entries.end(), [](VastEntry const& a, VastEntry const& b) { return a.label < b.label; });
        return !ec;
    }

    bool VastJournal::Save(VastEntry const& e)
    {
        if (!IsLabel(e.label)) return false;
        return WriteDurably(m_folder / (e.label + ".json"),
                            "{\"label\": " + Quoted(e.label) + ", \"offer\": " + std::to_string(e.offer) + ", \"machine\": " + std::to_string(e.machine) +
                                ", \"price\": " + Number(e.perHour) + ", \"time\": " + std::to_string(e.time) + ", \"instance\": " + std::to_string(e.id) +
                                ", \"missing_since\": " + std::to_string(e.missingSince) + "}\n");
    }

    bool VastJournal::Close(std::string const& label)
    {
        std::error_code ec;
        if (IsLabel(label)) fs::remove(m_folder / (label + ".json"), ec);
        return !ec;
    }

    // ---- the client: calls ---------------------------------------------------------------------------------------

    struct VastClient::Instance
    {
        int64_t id = 0;
        std::optional<std::string> label;
        int64_t machine = 0;                // 0: not given
        std::optional<double> perHour;
        std::string status, message;
        std::vector<VastSsh> ssh;
        bool direct = false;                // ssh.front() is the direct way

        bool Read(Json const& j);
    };

    // False when it is not an instance. The reply also holds a key and tokens of the machine: they are not kept.
    bool VastClient::Instance::Read(Json const& j)
    {
        Json const* l = j.find("label");
        if (!Get(j, "id", id) || id <= 0 || !l || !(l->is_null() || l->is_string())) return false;
        if (l->is_string()) label = l->str();
        if (!Get(j, "machine_id", machine)) machine = 0;
        if (double v = 0; Get(j, "dph_total", v)) perHour = v;
        Get(j, "actual_status", status);
        if (std::string s; Get(j, "status_msg", s)) message = CleanText(s);

        if (std::string address, port; Get(j, "public_ipaddr", address))
        {
            Json const* ports = j.find("ports");
            Json const* bound = ports ? ports->find("22/tcp") : nullptr;
            address = std::string(Trimmed(address));
            int number = 0;
            if (bound && bound->is_array() && !bound->array().empty() && Get(bound->array().front(), "HostPort", port) && UsableHost(address))
            {
                auto const r = std::from_chars(port.data(), port.data() + port.size(), number);
                if (r.ec == std::errc() && r.ptr == port.data() + port.size() && number >= 1 && number <= 65535)
                {
                    ssh.push_back({address, number});
                    direct = true;
                }
            }
        }
        if (std::string host; Get(j, "ssh_host", host))
            if (int64_t port = 0; Get(j, "ssh_port", port) && port >= 1 && port <= 65535 && UsableHost(host)) ssh.push_back({host, static_cast<int>(port)});
        return true;
    }

    bool VastClient::Wait(int64_t ms, std::atomic<bool> const& cancel)
    {
        for (int64_t const end = m_clock.NowMs() + ms;;)
        {
            if (cancel) return false;
            int64_t const left = end - m_clock.NowMs();
            if (left <= 0) return true;
            m_clock.Sleep(std::min<int64_t>(left, 200));
        }
    }

    // A call that is sent again when vast.ai says that it was too early: such a call was not carried out.
    VastReply VastClient::CallPaced(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& cancel)
    {
        for (int64_t pause = kPollMs;; pause *= 2)
        {
            VastReply r = m_transport.Call(method, path, body, cancel);
            if (r.state != VastReply::State::Answered || r.status != 429 || pause > 8 * kPollMs || !Wait(pause, cancel)) return r;
        }
    }

    VastClient::Look VastClient::LookAt(int64_t id, Instance& instance, VastError& error, std::atomic<bool> const& cancel)
    {
        VastReply const r = CallPaced("GET", InstancePath(id), {}, cancel);
        auto const json = Parse(r.body);
        error = ErrorOf(r, json ? &*json : nullptr);
        if (error.kind == Kind::NotFound && error.status == 404)
        {
            error = {};
            return Look::Gone;
        }
        if (error) return Look::Unreadable;
        Json const* j = json->find("instances");
        if (r.status == 200 && j && j->is_null()) return Look::Gone;
        instance = {};
        if (j && instance.Read(*j) && instance.id == id) return Look::Present;
        error = Failed(Kind::BadReply, {}, r.status);
        return Look::Unreadable;
    }

    // Every instance of the account, or an error: a part of the list is never returned as the whole.
    VastError VastClient::List(std::vector<Instance>& all, std::atomic<bool> const& cancel)
    {
        all.clear();
        std::vector<std::string> tokens;
        std::string path = "/api/v1/instances/?limit=" + std::to_string(kPageSize);
        std::string const first = path;
        for (int page = 0; page < kPagesMost; ++page)
        {
            VastReply const r = CallPaced("GET", path, {}, cancel);
            auto const json = Parse(r.body);
            if (VastError const e = ErrorOf(r, json ? &*json : nullptr)) return e;
            VastError const bad = Failed(Kind::BadReply, {}, r.status);
            Json const* list = json->find("instances");
            Json const* next = json->find("next_token");
            if (r.status != 200 || !Is(*json, "success", true) || !list || !list->is_array() || !next) return bad;
            for (Json const& j : list->array())
            {
                Instance i;
                if (!i.Read(j)) return bad;
                all.push_back(std::move(i));
            }
            if (next->is_null()) return {};
            if (!next->is_string() || next->str().empty() || std::find(tokens.begin(), tokens.end(), next->str()) != tokens.end()) return bad;
            tokens.push_back(next->str());
            path = first + "&after_token=" + UrlEncoded(next->str());
        }
        return Failed(Kind::BadReply, "the list does not end");
    }

    VastError VastClient::TestKey(VastAccount& account, std::atomic<bool> const& cancel)
    {
        account = {};
        VastReply r = CallPaced("GET", "/api/v0/users/current/", {}, cancel);
        auto json = Parse(r.body);
        VastError error = ErrorOf(r, json ? &*json : nullptr);
        if (!error)
        {
            if (double v = 0; Get(*json, "credit", v)) account.credit = v;
            if (Json const* v = json->find("can_pay"); v && v->is_bool()) account.canPay = v->boolean();
        }
        else if (error.kind == Kind::KeyRejected)
        {
            // A restricted key may do all that is needed without being allowed to read the account.
            std::vector<Instance> all;
            if (VastError const list = List(all, cancel); list.kind != Kind::KeyRejected) error = list;
        }
        return cancel ? Failed(Kind::Cancelled) : error;
    }

    VastError VastClient::Search(VastNeeds const& needs, VastLimits const& limits, std::vector<VastOffer>& offers, std::atomic<bool> const& cancel)
    {
        offers.clear();
        if (needs.gpuRamMiB <= 0 || needs.diskGb <= 0 || needs.maxMinutes <= 0) return Failed(Kind::BadRequest, "needs");
        if (!(limits.maxPerHour > 0) || !(limits.maxPerRun > 0) || !std::isfinite(limits.maxPerHour) || !std::isfinite(limits.minReliability))
            return Failed(Kind::BadRequest, "limits");
        std::vector<uint64_t> ignored;
        if (VastError const e = LoadVastIgnored(limits, ignored)) return e;

        std::string body = "{\"verified\":{\"eq\":true},\"rentable\":{\"eq\":true},\"rented\":{\"eq\":false},\"num_gpus\":{\"eq\":1},"
                           "\"compute_cap\":{\"in\":[860,890,1200]},\"cuda_max_good\":{\"gte\":12.8},\"direct_port_count\":{\"gte\":1},\"type\":\"on-demand\"";
        body += ",\"gpu_ram\":{\"gte\":" + std::to_string(needs.gpuRamMiB) + "}";
        body += ",\"reliability\":{\"gte\":" + Number(limits.minReliability) + "}";
        body += ",\"disk_space\":{\"gte\":" + std::to_string(needs.diskGb) + "},\"allocated_storage\":" + std::to_string(needs.diskGb);
        body += ",\"dph_total\":{\"lte\":" + Number(limits.maxPerHour) + "}";
        std::string without;
        size_t sent = 0;
        for (uint64_t id : ignored)
            if (id <= 0x7FFFFFFF && sent++ < kIgnoredSent) without += (without.empty() ? "" : ",") + std::to_string(id);
        if (!without.empty()) body += ",\"machine_id\":{\"notin\":[" + without + "]}";
        body += ",\"order\":[[\"dph_total\",\"asc\"]],\"limit\":" + std::to_string(kSearchLimit) + "}";

        VastReply const r = CallPaced("POST", "/api/v0/bundles/", body, cancel);
        if (cancel) return Failed(Kind::Cancelled);
        auto const json = Parse(r.body);
        if (VastError const e = ErrorOf(r, json ? &*json : nullptr)) return e;
        return ReadVastOffers(r.body, needs, limits, ignored, offers) ? VastError{} : Failed(Kind::BadReply, {}, r.status);
    }

    // ---- the client: renting -------------------------------------------------------------------------------------

    // Rents the first candidate that can be had, from `next` on, but not on the machine `avoid`. Without an error `rental`
    // is a machine of ours. With one, it is a machine that runs (it has an ID) or may exist (it has none), or it is empty.
    VastError VastClient::Rent(VastStart const& request, size_t& next, int64_t avoid, std::optional<VastRental>& rental, VastOffer& offer,
                               std::atomic<bool> const& cancel)
    {
        rental.reset();
        VastError last = Failed(Kind::NoOffer);
        std::string const script = "export SRUP_MAX_MINUTES=" + std::to_string(std::clamp(request.maxMinutes, 1, 10080)) +
                                   " SRUP_IDLE_MINUTES=" + std::to_string(std::clamp(request.limits.idleMinutes, 5, 10080)) +
                                   " SRUP_FIRST_CONTACT_MINUTES=" + std::to_string(std::clamp(request.firstContactMinutes, 1, 10080)) +
                                   "\n/opt/srup/bin/srup-start\n";
        for (int tries = 0; next < request.candidates.size() && tries < kRentTries;)
        {
            offer = request.candidates[next++];
            if (offer.id <= 0 || offer.machine <= 0 || offer.machine == avoid || offer.diskGb <= 0 ||
                !(offer.perHour > 0) || !(offer.perHour <= request.confirmedPerHour) || !(offer.estimate.cost <= request.confirmedTotal))
                continue;
            VastRental asked(VastEntry{m_journal.NewLabel(), offer.id, offer.machine, request.confirmedPerHour, m_clock.UnixSeconds()});
            std::string const body = "{\"image\":" + Quoted(request.image) + ",\"disk\":" + std::to_string(offer.diskGb) +
                                     ",\"runtype\":\"ssh_direct\",\"onstart\":" + Quoted(script) + ",\"label\":" + Quoted(asked.Label()) +
                                     ",\"target_state\":\"running\",\"cancel_unavail\":true}";
            VastReply r;
            bool sent = false;
            for (int64_t pause = kPollMs;; pause *= 2)
            {
                // The list may have changed since the search, or while waiting: read it before every single request.
                std::vector<uint64_t> ignored;
                VastError stop = LoadVastIgnored(request.limits, ignored);
                bool const skip = !stop && IsIgnored(ignored, offer.machine);
                if (!stop && !skip && !sent && !m_journal.Save(asked.m_entry)) stop = Failed(Kind::Journal);
                if (!stop && cancel) stop = Failed(Kind::Cancelled);
                if (stop || skip)
                {
                    m_journal.Close(asked.Label());
                    if (stop) return stop;
                    break;
                }
                sent = true;
                r = m_transport.Call("PUT", "/api/v0/asks/" + std::to_string(offer.id) + "/", body, cancel);
                // "Too many requests" is a refusal: nothing was rented, and the same request may be made again.
                if (r.state != VastReply::State::Answered || r.status != 429 || pause > 8 * kPollMs) break;
                Wait(pause, cancel);
                sent = false;
            }
            if (!sent) continue; // ignored by now
            ++tries;

            auto const json = Parse(r.body);
            VastError const error = ErrorOf(r, json ? &*json : nullptr);
            int64_t id = 0;
            if (!error && Is(*json, "success", true) && Get(*json, "new_contract", id) && id > 0)
            {
                asked.m_entry.id = id;
                asked.m_ownReply = true;
                m_journal.Save(asked.m_entry); // if this fails, the label alone still finds it
                rental = asked;
                return {};
            }

            // Surely nothing rented: not sent, or refused in so many words.
            bool const words = json && json->is_object() && (Is(*json, "success", false) || json->has("error") || json->has("detail") || json->has("msg"));
            bool const refused = r.state == VastReply::State::NotSent ||
                                 (r.state == VastReply::State::Answered && (r.status == 401 || r.status == 403 || r.status == 429 ||
                                                                            (r.status >= 400 && r.status < 500 && r.status != 408 && words)));
            if (refused)
            {
                m_journal.Close(asked.Label());
                if (cancel) return Failed(Kind::Cancelled);
                std::string code;
                if (error.kind == Kind::NotFound && Get(*json, "error", code) && code == "no_such_ask")
                {
                    last = Failed(Kind::Taken, error.text, error.status);
                    continue;
                }
                return error.kind == Kind::NotFound ? Failed(Kind::Rejected, error.text, error.status) : error;
            }

            // Anything else may have rented it. Never ask for another one now: look for the label.
            VastError const found = FindUnclear(asked);
            rental = asked;
            if (cancel) return Failed(Kind::Cancelled);
            return found ? Failed(Kind::Unclear, error ? error.text : std::string(), error.status) : VastError{};
        }
        return last;
    }

    // Looks for a rental whose request got no clear answer. Without an error it is there, and has its ID. Not to be
    // cancelled: what may have been rented must be found to be destroyed.
    VastError VastClient::FindUnclear(VastRental& rental)
    {
        for (int64_t pause : {5, 5, 10, 20, 30, 30})
        {
            Wait(pause * 1000, kNever);
            std::vector<Instance> all;
            if (List(all, kNever)) continue;
            int found = 0;
            for (Instance const& i : all)
                if (i.label == rental.Label())
                {
                    rental.m_entry.id = i.id;
                    ++found;
                }
            if (found == 0) continue;
            rental.m_seen = true;
            m_journal.Save(rental.m_entry);
            return found == 1 ? VastError{} : Failed(Kind::Unclear); // with two of them, all are destroyed by their label
        }
        return Failed(Kind::Unclear);
    }

    VastError VastClient::WaitUntilReady(VastStart const& request, VastRental& rental, std::vector<VastSsh>& ssh, std::atomic<bool> const& cancel)
    {
        int64_t const start = m_clock.NowMs();
        std::string const keyBody = "{\"ssh_key\":" + Quoted(Trimmed(request.sshPublicKey)) + "}";
        double const highest = request.confirmedPerHour + std::max(0.0005, request.confirmedPerHour * 0.005); // rounding
        bool attached = false;
        int stopped = 0, failing = 0, keyless = 0, unattached = 0, indirect = 0;
        VastError last;
        for (;; Wait(kPollMs, cancel))
        {
            if (cancel) return Failed(Kind::Cancelled);
            int64_t const elapsed = m_clock.NowMs() - start;
            if (elapsed >= kStartMs) return Failed(Kind::StartTimeout, last.text, last.status);

            Instance i;
            VastError error;
            Look const look = LookAt(rental.Id(), i, error, cancel);
            if (look == Look::Unreadable)
            {
                last = error;
                keyless = error.kind == Kind::KeyRejected ? keyless + 1 : 0;
                if (keyless >= kInARow) return error;
                continue;
            }
            keyless = 0;
            if (look == Look::Gone)
            {
                if (rental.m_seen || elapsed >= kSettleS * 1000) return Failed(Kind::StartFailed, "the machine is gone");
                continue;
            }
            // A field that is not there yet is waited for; one that is wrong ends it.
            if (!i.label) continue;
            if (*i.label != rental.Label()) return Failed(Kind::WrongMachine, "label");
            rental.m_seen = true;
            if (i.machine != 0 && i.machine != rental.Machine()) return Failed(Kind::WrongMachine, "machine");
            if (i.perHour && !(*i.perHour <= highest)) return Failed(Kind::PriceChanged, Number(*i.perHour));
            bool const runs = i.status == "running";
            stopped = i.status == "exited" || i.status == "offline" ? stopped + 1 : 0;
            failing = !runs && (i.message.find("rror") != std::string::npos || i.message.find("ERROR") != std::string::npos) ? failing + 1 : 0;
            if (!i.message.empty()) last = Failed(Kind::StartTimeout, i.message);
            if (stopped >= kInARow || failing >= kInARow) return Failed(Kind::StartFailed, i.message.empty() ? i.status : i.message);

            if (!attached)
            {
                VastReply const r = CallPaced("POST", InstancePath(rental.Id()) + "ssh/", keyBody, cancel);
                auto const json = Parse(r.body);
                error = ErrorOf(r, json ? &*json : nullptr);
                attached = !error && !Is(*json, "success", false);
                if (!attached)
                {
                    if (!error) error = Failed(Kind::Rejected, ServerText(*json), r.status);
                    last = error;
                    // Perhaps it is only too early; not when the machine already runs.
                    if (runs && error.kind != Kind::Network && error.kind != Kind::Server && ++unattached >= 2 * kInARow) return error;
                }
            }
            if (!attached || !runs || i.ssh.empty() || i.machine == 0 || !i.perHour) continue;
            if (!i.direct && ++indirect <= kInARow) continue; // the direct way may show up a little later
            ssh = i.ssh;
            return cancel ? Failed(Kind::Cancelled) : VastError{};
        }
    }

    VastStarted VastClient::Start(VastStart const& request, std::atomic<bool> const& cancel)
    {
        VastStarted result;
        auto const fail = [&](VastError error) {
            result.error = std::move(error);
            return result;
        };
        size_t const digest = request.image.find("@sha256:");
        if (digest == std::string::npos || digest == 0 || request.image.size() != digest + 72 || !IsHex(std::string_view(request.image).substr(digest + 8)))
            return fail(Failed(Kind::BadRequest, "image"));
        std::string_view const key = Trimmed(request.sshPublicKey);
        if (!(key.starts_with("ssh-") || key.starts_with("ecdsa-")) || key.size() > 8192 ||
            std::any_of(key.begin(), key.end(), [](char c) { return c < 0x20 || c == 0x7F; }))
            return fail(Failed(Kind::BadRequest, "SSH key"));
        if (!(request.confirmedPerHour > 0) || !(request.confirmedPerHour <= request.limits.maxPerHour)) return fail(Failed(Kind::BadRequest, "price per hour"));
        if (!(request.confirmedTotal > 0) || !(request.confirmedTotal <= request.limits.maxPerRun)) return fail(Failed(Kind::BadRequest, "total"));

        std::vector<VastEntry> open;
        if (!m_journal.Open() || !m_journal.Entries(open)) return fail(Failed(Kind::Journal));
        if (!open.empty() && !request.despiteOpenRental) return fail(Failed(Kind::OpenRental));

        size_t next = 0;
        int64_t avoid = 0; // the machine that did not start may have other offers
        VastError last;
        for (int machine = 0; machine < std::max(request.machines, 1); ++machine)
        {
            std::optional<VastRental> rental;
            VastError error = Rent(request, next, avoid, rental, result.offer, cancel);
            if (!error) error = WaitUntilReady(request, *rental, result.ssh, cancel);
            if (!error)
            {
                result.rental = rental;
                return result;
            }
            if (!rental) return fail(error.kind == Kind::NoOffer && last ? last : error);
            // With no ID there is nothing to destroy: the journal keeps the label, and the next search looks again.
            auto const outcome = rental->Id() == 0 ? VastDestroyed::Outcome::NotConfirmed : Destroy(*rental, kCleanUpMs).outcome;
            if (outcome != VastDestroyed::Outcome::Destroyed)
            {
                if (outcome == VastDestroyed::Outcome::NotOurs) rental->m_entry.id = 0;
                result.rental = rental;
                return fail(error);
            }
            last = error;
            avoid = rental->Machine();
            if (error.kind != Kind::StartTimeout && error.kind != Kind::StartFailed) break;
        }
        return fail(last);
    }

    // ---- the client: destroying ----------------------------------------------------------------------------------

    VastDestroyed VastClient::Destroy(VastRental const& given, int64_t forMs, std::atomic<bool> const* abandon)
    {
        VastDestroyed result;
        std::atomic<bool> const& stop = abandon ? *abandon : kNever;
        VastRental rental = given;
        int64_t const start = m_clock.NowMs();
        bool labelRead = false; // the server has shown our label on this ID
        bool foreign = false;   // the ID we had is a machine with another label
        m_journal.Save(rental.m_entry); // a leftover that was found only by its label is not in there yet

        // The only place that destroys: the label read last on this ID was ours, or it has none and is the machine that was
        // rented, or the ID is from our own request and the server cannot be read.
        auto const destroy = [&] {
            VastReply const r = CallPaced("DELETE", InstancePath(rental.Id()), "{}", stop);
            auto const json = Parse(r.body);
            if (VastError const e = ErrorOf(r, json ? &*json : nullptr); e && e.kind != Kind::NotFound) result.last = e;
        };

        static constexpr int64_t pauses[] = {5, 5, 5, 10, 10, 20, 30};
        for (size_t round = 0;; ++round)
        {
            if (round > 0 && (m_clock.NowMs() - start >= forMs || !Wait(pauses[std::min(round, std::size(pauses)) - 1] * 1000, stop))) return result;
            if (stop) return result;

            if (rental.Id() != 0)
            {
                Instance i;
                VastError error;
                Look const look = LookAt(rental.Id(), i, error, stop);
                if (look == Look::Unreadable)
                {
                    result.last = error;
                    if (labelRead || rental.m_ownReply) destroy();
                    continue;
                }
                if (look == Look::Present)
                {
                    rental.m_seen = true;
                    rental.m_ownReply = false; // from here on the label decides
                    labelRead = i.label == rental.Label();
                    // No label at all does not say that it is someone else's: the ID was ours, and so is the machine then.
                    if (labelRead || (!i.label && i.machine != 0 && i.machine == rental.Machine()))
                    {
                        destroy();
                        continue;
                    }
                    if (!i.label)
                    {
                        result.last = Failed(Kind::WrongMachine, "no label");
                        continue;
                    }
                    // Someone else's machine. Ours, if there is one, has our label.
                    result.last = Failed(Kind::WrongMachine, "label");
                    foreign = true;
                    rental.m_entry.id = 0;
                    rental.m_entry.missingSince = 0;
                    m_journal.Save(rental.m_entry);
                }
            }

            // Not under its ID: is there one with our label?
            std::vector<Instance> all;
            if (VastError const e = List(all, stop))
            {
                result.last = e;
                continue;
            }
            auto const ours = std::find_if(all.begin(), all.end(), [&](Instance const& i) { return i.label == rental.Label(); });
            if (ours != all.end())
            {
                rental.m_entry.id = ours->id;
                rental.m_seen = labelRead = true;
                m_journal.Save(rental.m_entry);
                destroy();
                continue;
            }
            if (rental.Id() == 0)
            {
                if (!foreign) continue;
                result.outcome = VastDestroyed::Outcome::NotOurs;
                return result;
            }
            if (std::any_of(all.begin(), all.end(), [&](Instance const& i) { return i.id == rental.Id(); })) continue;
            // A machine that was never seen may only be late to show up.
            if (!rental.m_seen && m_clock.NowMs() - start < kSettleS * 1000 && m_clock.UnixSeconds() - rental.Since() < kSettleS) continue;
            m_journal.Close(rental.Label());
            result.outcome = VastDestroyed::Outcome::Destroyed;
            return result;
        }
    }

    VastLeftovers VastClient::FindLeftovers(std::atomic<bool> const& cancel)
    {
        VastLeftovers result;
        std::vector<VastEntry> entries;
        bool const journal = m_journal.Open() && m_journal.Entries(entries);
        std::vector<Instance> all;
        result.error = List(all, cancel);
        if (cancel) result.error = Failed(Kind::Cancelled);
        bool const complete = !result.error;
        if (complete && !journal) result.error = Failed(Kind::Journal);

        // What the list shows, also when it broke off.
        for (Instance const& i : all)
        {
            if (!i.label) continue;
            auto const entry = std::find_if(entries.begin(), entries.end(), [&](VastEntry const& e) { return e.label == *i.label; });
            if (entry == entries.end() && !m_journal.OurPrefix(*i.label))
            {
                if (i.label->starts_with(kProduct)) result.elsewhere.push_back({i.id, CleanText(*i.label)});
                continue;
            }
            VastRental r(entry != entries.end() ? *entry : VastEntry{*i.label, 0, i.machine, i.perHour.value_or(0), 0});
            r.m_entry.id = i.id;
            r.m_entry.missingSince = 0;
            r.m_seen = true;
            if (entry != entries.end()) m_journal.Save(r.m_entry);
            result.running.push_back(std::move(r));
        }

        // What the journal knows and the list does not show.
        int64_t const now = m_clock.UnixSeconds();
        for (VastEntry& e : entries)
        {
            if (std::any_of(all.begin(), all.end(), [&](Instance const& i) { return i.label == e.label; })) continue;
            VastRental const r(e);
            if (!complete)
            {
                result.possible.push_back(r);
                continue;
            }
            if (e.id != 0)
            {
                Instance i;
                VastError error;
                Look const look = LookAt(e.id, i, error, cancel);
                if (look == Look::Gone && now - e.time >= kSettleS)
                {
                    m_journal.Close(e.label);
                    continue;
                }
                if (look == Look::Unreadable && !result.error) result.error = cancel ? Failed(Kind::Cancelled) : error;
                if (look == Look::Gone && now < e.time) e.time = now; // the PC's clock was put back: settled next time
                else if (look != Look::Present || !i.label || *i.label == e.label)
                {
                    result.possible.push_back(r);
                    continue;
                }
                else e.id = 0; // the ID is someone else's machine: only the label counts
            }
            else if (e.missingSince != 0 && now - e.missingSince >= kPossibleS)
            {
                m_journal.Close(e.label);
                continue;
            }
            else if (e.missingSince == 0 || now < e.missingSince) e.missingSince = now;
            m_journal.Save(e);
            result.possible.push_back(VastRental(e));
        }
        return result;
    }
}
