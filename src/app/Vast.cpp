#include "Vast.h"

#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <stdlib.h>
#include <sys/stat.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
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
        constexpr int64_t kAwayMs = 3 * 60000;  // without a look at a machine that starts: the PC slept
        constexpr int64_t kCleanUpMs = 5 * 60000;
        constexpr int64_t kShowMs = 60000;      // until then a new machine is expected to show up
        constexpr int64_t kSettleS = 600;       // but it may be this late: only then does "no such machine" count for it
        constexpr int64_t kPossibleS = 3600;    // of complete lists without its label, and a possible machine never was
        constexpr int64_t kPossibleLooks = 3;   // at least so many of them
        constexpr int64_t kDeletedLooks = 2;    // without a machine that was not seen, after its DELETE was accepted
        constexpr int kRentTries = 3;
        constexpr int kInARow = 3;              // bad readings that count
        constexpr int kGoneInARow = 2;          // "no such machine", of one that was there or should be by now
        constexpr char kProduct[] = "srup-";    // every machine of the application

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

        // The last line of a status text when it reports an error, or nothing. While a machine loads, the text is the end of
        // docker's and apt's output, where a package may be named libgpg-error0 and an error further up was got over. A
        // failure that is missed only costs waiting; a false alarm destroys a good machine.
        std::string_view ReportedError(std::string_view text)
        {
            size_t const end = text.find_last_not_of(" \t\r\n");
            if (end == std::string_view::npos) return {};
            std::string_view line = text.substr(0, end + 1);
            line.remove_prefix(line.find_last_of("\r\n") + 1); // npos + 1 is 0
            line.remove_prefix(line.find_first_not_of(" \t"));
            std::string_view rest = line;
            if (rest.starts_with('#')) // a docker build step: "#7 11.65 " or "#7 "
            {
                size_t const step = rest.find_first_not_of("0123456789", 1);
                if (step == std::string_view::npos || step == 1 || rest[step] != ' ') return {};
                rest.remove_prefix(step + 1);
                size_t const time = rest.find_first_not_of("0123456789.");
                if (time != std::string_view::npos && time != 0 && rest[time] == ' ') rest.remove_prefix(time + 1);
            }
            if (rest.starts_with("docker: ")) rest.remove_prefix(8);
            for (std::string_view word : {"Error", "ERROR", "error"})
                if (rest.starts_with(word) && rest.size() > word.size() && (rest[word.size()] == ':' || rest[word.size()] == ' ')) return line;
            // Not "Failed to": the scripts of packages say that when there is no systemd, and go on.
            return rest.starts_with("failed to ") ? line : std::string_view{};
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
            // The search is documented to answer 404 to a key that is not known.
            if (s == 401 || (s == 404 && text.find("Invalid user key") != std::string::npos)) return Failed(Kind::KeyRejected, text, s);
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

        enum class FileRead { Ok, Missing, TooLarge, Failed };

        // A plain file of at most `limit` bytes.
        FileRead ReadAll(fs::path const& path, size_t limit, std::string& out)
        {
            std::error_code ec;
            out.clear();
            if (!fs::is_regular_file(path, ec) || ec) return FileRead::Missing;
            std::ifstream in(path, std::ios::binary);
            if (!in) return FileRead::Failed;
            char buffer[65536];
            while (in.read(buffer, sizeof(buffer)) || in.gcount() > 0)
            {
                out.append(buffer, static_cast<size_t>(in.gcount()));
                if (out.size() > limit) return FileRead::TooLarge;
            }
            if (!in.eof() || in.bad()) return FileRead::Failed;
            auto const size = fs::file_size(path, ec);
            return !ec && size == out.size() ? FileRead::Ok : FileRead::Failed;
        }

        // Opens a file that no other process can have open meanwhile, also not one started from here. The system lets go
        // of it when this process ends, however it ends.
        int LockFile(fs::path const& path, bool& inUse)
        {
            int file = -1;
#ifdef _WIN32
            inUse = false;
            if (_wsopen_s(&file, path.c_str(), _O_RDWR | _O_CREAT | _O_NOINHERIT, _SH_DENYRW, _S_IREAD | _S_IWRITE) != 0)
            {
                unsigned long error = 0;
                _get_doserrno(&error);
                inUse = error == 32; // ERROR_SHARING_VIOLATION
                return -1;
            }
#else
            file = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
            inUse = file >= 0 && flock(file, LOCK_EX | LOCK_NB) != 0;
            if (inUse)
            {
                inUse = errno == EWOULDBLOCK;
                close(file);
                return -1;
            }
#endif
            return file;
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
        // The text with only what matters left: digits, ' ' for what may stand between groups of them, '~' for what cannot be
        // seen, 'x' for the rest.
        std::string text;
        auto const add = [&](uint32_t c) {
            if (c >= '0' && c <= '9') text += static_cast<char>(c);
            else if (c >= 0xFF10 && c <= 0xFF19) text += static_cast<char>(c - 0xFF10 + '0'); // full width
            else if (c == 0xAD || (c >= 0x200B && c <= 0x200F) || c == 0x2060 || c == 0xFEFF) text += '~';
            else if (c == ',' || c == '.' || c == ' ' || c == '_' || c == '\'' || c == '`' || c == 0x91 || c == 0x92 || c == 0xA0 || c == 0xB4 ||
                     c == 0xB7 || c == 0x2BC || c == 0x66C || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2018 || c == 0x2019 ||
                     c == 0x202F || c == 0x2032 || c == 0x205F || c == 0x3000 || c == 0xFF07 || c == 0xFF0C || c == 0xFF0E || c == 0xFF3F)
                text += ' ';
            else text += 'x';
        };
        auto const at = [&](size_t i) { return i < bytes.size() ? static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) : 0u; };
        bool const little = at(0) == 0xFF && at(1) == 0xFE, big = at(0) == 0xFE && at(1) == 0xFF;
        if (little || big)
        {
            if (bytes.size() % 2 != 0) return false;
            for (size_t i = 2; i < bytes.size(); i += 2)
            {
                uint32_t const c = little ? at(i) | at(i + 1) << 8 : at(i) << 8 | at(i + 1);
                if (c == 0) return false; // UTF-32, or not text
                add(c);
            }
        }
        else
        {
            for (size_t i = 0; i < bytes.size();)
            {
                uint32_t c = at(i);
                if (c == 0) return false; // UTF-16 without its mark, or not text
                // A byte that does not begin a UTF-8 character is one of another code page.
                size_t const more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC2 ? 1 : 0;
                uint32_t whole = c & (0x3Fu >> more);
                size_t k = 1;
                for (; k <= more && (at(i + k) & 0xC0) == 0x80; ++k) whole = whole << 6 | (at(i + k) & 0x3F);
                if (more != 0 && k > more) c = whole;
                else k = 1;
                add(c);
                i += k;
            }
        }

        auto const isDigit = [](char c) { return c >= '0' && c <= '9'; };
        auto const keep = [&](std::string_view digits) {
            uint64_t v = 0;
            auto const r = std::from_chars(digits.data(), digits.data() + digits.size(), v);
            if (r.ec == std::errc() && v != 0) ids.push_back(v); // a number that does not fit is no machine
        };
        struct Run
        {
            size_t begin, size;
        };
        auto const scan = [&] {
            std::vector<Run> chain; // runs of digits, each one separator from the next
            for (size_t i = 0; i < text.size();)
            {
                if (!isDigit(text[i]))
                {
                    ++i;
                    continue;
                }
                size_t end = i;
                while (end < text.size() && isDigit(text[end])) ++end;
                keep(std::string_view(text).substr(i, end - i));
                if (!chain.empty() && !(chain.back().begin + chain.back().size + 1 == i && text[i - 1] == ' ')) chain.clear();
                chain.push_back({i, end - i});
                if (end - i == 2 || end - i == 3)
                {
                    std::string joined = text.substr(i, end - i);
                    for (size_t k = chain.size() - 1; k-- > 0 && chain[k].size <= 3 && joined.size() < 18;)
                    {
                        joined.insert(0, text, chain[k].begin, chain[k].size);
                        keep(joined);
                        if (chain[k].size == 1) break;
                    }
                }
                i = end;
            }
        };
        // What cannot be seen may be inside a number or stand between two.
        std::string const all = text;
        std::erase(text, '~');
        scan();
        if (text.size() != all.size())
        {
            text = all;
            std::replace(text.begin(), text.end(), '~', ' ');
            scan();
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
            FileRead const read = ReadAll(limits.ignoredFile, kIgnoredFileLimit, text);
            if (read != FileRead::Ok)
                return Failed(Kind::IgnoredList, read == FileRead::Missing    ? "there is no such file"
                                                 : read == FileRead::TooLarge ? "it is too large"
                                                                              : "it cannot be read");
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

    static constexpr double kImageBytes = 0.22e9; // the worker's container image

    VastEstimate EstimateVast(VastJob const& job, VastOffer const& offer)
    {
        constexpr double kStart = 120;         // 40 to 80 s until it runs, then connecting and loading the model
        constexpr double kEnd = 30;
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

    VastJournal::~VastJournal()
    {
        if (m_lock < 0) return;
#ifdef _WIN32
        _close(m_lock);
#else
        close(m_lock);
#endif
    }

    VastError VastJournal::Open()
    {
        if (!m_install.empty()) return {};
        std::error_code ec;
        fs::create_directories(m_folder, ec);
        if (bool inUse = false; m_lock < 0 && (m_lock = LockFile(m_folder / "lock", inUse)) < 0) return Failed(inUse ? Kind::InUse : Kind::Journal);
        fs::path const file = m_folder / "install-id";
        if (fs::status(file, ec).type() != fs::file_type::not_found)
        {
            std::string text;
            if (ReadAll(file, 4096, text) != FileRead::Ok) return Failed(Kind::Journal); // it may only be in use: no new ID over it
            std::string_view const id = Trimmed(text);
            if (id.size() == 16 && IsHex(id))
            {
                m_install = std::string(id);
                return {};
            }
            // Machines with the old ID are still found by their entries here, or listed as from elsewhere.
            SetAside(file);
        }
        std::string const id = RandomHex16();
        if (!WriteDurably(file, id + "\n")) return Failed(Kind::Journal);
        m_install = id;
        return {};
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
            FileRead const done = ReadAll(file, 65536, text);
            // In use or out of reach for the moment: what it says is still worth keeping.
            e.unreadable = done == FileRead::Failed || done == FileRead::Missing;
            if (!e.unreadable)
            {
                auto const json = done == FileRead::Ok ? Parse(text) : std::nullopt;
                VastEntry read = e;
                int64_t seen = 0, deleted = 0, tried = 0, foreign = 0;
                if (json && Get(*json, "label", label) && label == e.label && Get(*json, "offer", read.offer) && Get(*json, "machine", read.machine) &&
                    Get(*json, "price", read.perHour) && Get(*json, "time", read.time) && Get(*json, "instance", read.id) &&
                    Get(*json, "instance_time", read.idTime) && Get(*json, "seen", seen) && Get(*json, "deleted", deleted) &&
                    Get(*json, "looks", read.looks) && Get(*json, "missing_since", read.missingSince) &&
                    Get(*json, "tried", tried) && Get(*json, "foreign", foreign))
                {
                    e = read;
                    e.seen = seen != 0;
                    e.deleted = deleted != 0;
                    e.tried = tried != 0;
                    e.foreign = foreign != 0;
                    // Optional. One that is there but no text is no key of ours: then the machine is not given up for its absence.
                    if (Json const* key = json->find("key")) e.key = key->is_string() ? key->str() : "?";
                }
                else SetAside(file); // the name is enough to look for the machine
            }
            entries.push_back(std::move(e));
        }
        if (ec) entries.clear();
        std::sort(entries.begin(), entries.end(), [](VastEntry const& a, VastEntry const& b) { return a.label < b.label; });
        return !ec;
    }

    bool VastJournal::Save(VastEntry const& e)
    {
        if (!IsLabel(e.label) || e.unreadable) return false;
        auto const number = [](char const* name, int64_t v) { return std::string(", \"") + name + "\": " + std::to_string(v); };
        return WriteDurably(m_folder / (e.label + ".json"),
                            "{\"label\": " + Quoted(e.label) + number("offer", e.offer) + number("machine", e.machine) + ", \"price\": " + Number(e.perHour) +
                                number("time", e.time) + number("instance", e.id) + number("instance_time", e.idTime) + number("seen", e.seen) +
                                number("deleted", e.deleted) + number("looks", e.looks) + number("missing_since", e.missingSince) +
                                number("tried", e.tried) + number("foreign", e.foreign) + (e.key.empty() ? "" : ", \"key\": " + Quoted(e.key)) + "}\n");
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
        std::string fullMessage;            // as received: to see whether it changes
        std::string failure;                // the error that it reports, if it does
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
        if (Get(j, "status_msg", fullMessage))
        {
            message = CleanText(fullMessage);
            failure = CleanText(ReportedError(fullMessage));
        }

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

    bool VastClient::Wait(int64_t ms, VastStop const& cancel)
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
    VastReply VastClient::CallPaced(char const* method, std::string const& path, std::string const& body, VastStop const& cancel)
    {
        for (int64_t pause = kPollMs;; pause *= 2)
        {
            if (cancel) return {}; // not sent
            VastReply r = m_transport.Call(method, path, body, cancel);
            if (r.state != VastReply::State::Answered || r.status != 429 || pause > 8 * kPollMs || !Wait(pause, cancel)) return r;
        }
    }

    VastClient::Look VastClient::LookAt(int64_t id, Instance& instance, VastError& error, VastStop const& cancel)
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
    VastError VastClient::List(std::vector<Instance>& all, VastStop const& cancel)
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

    VastError VastClient::TestKey(VastAccount& account, VastStop const& cancel)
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

    VastError VastClient::Search(VastNeeds const& needs, VastLimits const& limits, std::vector<VastOffer>& offers, VastStop const& cancel)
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

    VastClient::Owner VastClient::OwnerOf(Instance const& i, VastEntry const& e)
    {
        if (i.label) return *i.label == e.label ? Owner::Ours : Owner::Foreign;
        // No label at all does not say that it is someone else's: the ID was ours, and on the machine rented it is ours.
        return i.machine != 0 && i.machine == e.machine ? Owner::Ours : Owner::NotSaid;
    }

    void VastClient::SetId(VastEntry& e, int64_t id)
    {
        if (e.id == id) return;
        ForgetId(e);
        e.id = id;
        e.idTime = m_clock.UnixSeconds();
        m_journal.KnowFrom(e.label, m_clock.NowMs());
    }

    void VastClient::ForgetId(VastEntry& e)
    {
        e.id = e.idTime = e.looks = e.missingSince = 0;
        e.seen = e.deleted = e.tried = e.foreign = false;
    }

    // The server has shown another label on the ID we had. From here on only our label finds a machine to destroy.
    void VastClient::Disown(VastRental& rental)
    {
        ForgetId(rental.m_entry);
        rental.m_entry.foreign = true;
        rental.m_ownReply = false;
        if (!Closed(rental.Label())) m_journal.Save(rental.m_entry);
    }

    bool VastClient::OtherKey(VastEntry const& e) const
    {
        std::string const mine = m_transport.KeyMark();
        return !e.key.empty() && !mine.empty() && e.key != mine;
    }

    // This key has shown the machine under our label, so it is of the same account, and its absence counts from now on. True:
    // the entry has changed.
    bool VastClient::Adopt(VastEntry& e) const
    {
        std::string mine = m_transport.KeyMark();
        if (mine.empty() || e.key == mine) return false;
        e.key = std::move(mine);
        return true;
    }

    // For a rental of another key, the only thing that is done: a look for its label. Shown, it is a rental like any other from
    // here on. If not, nothing is changed, in the journal either: that would count against the machine once its key is back.
    // `error`: the list could not be read whole.
    bool VastClient::ShownAfterAll(VastEntry& e, VastError& error, VastStop const& stop)
    {
        std::vector<Instance> all;
        error = List(all, stop);
        Instance i;
        VastError other; // this key may not be allowed to read the machine: that is no trouble
        auto const ours = std::find_if(all.begin(), all.end(), [&](Instance const& x) { return x.label == e.label; });
        if (ours != all.end()) i = *ours;
        else if (e.id == 0 || LookAt(e.id, i, other, stop) != Look::Present || i.label != e.label) return false;
        SetId(e, i.id);
        e.seen = true;
        e.looks = e.missingSince = 0;
        Adopt(e);
        m_journal.Save(e);
        return true;
    }

    // Whether the rental was surely gone and has no entry since. One that showed up again has an entry, and that counts.
    bool VastClient::Closed(std::string const& label)
    {
        std::vector<VastEntry> entries;
        return m_journal.WasGone(label) && m_journal.Entries(entries) &&
               std::none_of(entries.begin(), entries.end(), [&](VastEntry const& e) { return e.label == label; });
    }

    // The journal may know more by now than the caller's copy of a rental.
    VastError VastClient::Refresh(VastRental& rental)
    {
        std::vector<VastEntry> entries;
        if (VastError const e = m_journal.Open()) return e;
        if (!m_journal.Entries(entries)) return {};
        VastEntry& mine = rental.m_entry;
        auto const e = std::find_if(entries.begin(), entries.end(), [&](VastEntry const& x) { return x.label == mine.label; });
        if (e == entries.end())
        {
            // It was gone once, and so was seen or waited for: one look is enough now.
            if (m_journal.WasGone(mine.label)) mine.seen = true;
            else m_journal.Save(mine);
            return {};
        }
        // Without an ID it may be a damaged one: then the copy knows more.
        if (e->id != 0 || e->foreign)
        {
            rental.m_ownReply = rental.m_ownReply && e->id == mine.id;
            mine = *e;
        }
        else if (!e->key.empty()) mine.key = e->key;
        mine.unreadable = e->unreadable;
        m_journal.Save(mine);
        return {};
    }

    // Whether a machine that the server has never shown would have shown up by now, and was asked to be destroyed. The wall clock may have been put
    // forward, so the time since this process knows of it must be long enough too.
    bool VastClient::Settled(VastEntry const& e)
    {
        int64_t const now = m_clock.NowMs();
        return e.tried && m_clock.UnixSeconds() - e.idTime >= kSettleS && now - m_journal.KnownSince(e.label, now) >= kSettleS * 1000;
    }

    // ---- the client: renting -------------------------------------------------------------------------------------

    // The caller's code: whatever it throws must not leave a machine behind.
    static void Tell(VastStart const& request, VastEvent const& event)
    {
        if (!request.events) return;
        try
        {
            request.events(event);
        }
        catch (...)
        {
        }
    }

    // Rents the first candidate that can be had, from `next` on, but not on the machine `avoid`. Without an error `rental`
    // is a machine of ours. With one, it is a machine that runs (it has an ID) or may exist (it has none), or it is empty.
    VastError VastClient::Rent(VastStart const& request, size_t& next, int64_t avoid, double spent, std::optional<VastRental>& rental, VastOffer& offer,
                               VastStop const& cancel, VastStop const& abandon)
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
                !(offer.perHour > 0) || !(offer.perHour <= request.confirmedPerHour) || !(spent + offer.estimate.cost <= request.confirmedTotal))
                continue;
            VastRental asked(VastEntry{m_journal.NewLabel(), offer.id, offer.machine, request.confirmedPerHour, m_clock.UnixSeconds()});
            asked.m_entry.key = m_transport.KeyMark();
            std::string const body = "{\"image\":" + Quoted(request.image) + ",\"disk\":" + std::to_string(offer.diskGb) +
                                     ",\"runtype\":\"ssh_direct\",\"onstart\":" + Quoted(script) + ",\"label\":" + Quoted(asked.Label()) +
                                     ",\"target_state\":\"running\",\"cancel_unavail\":true}";
            Tell(request, {VastEvent::Kind::Renting, offer, &asked});
            VastReply r;
            bool sent = false;
            for (int64_t pause = kPollMs;; pause *= 2)
            {
                // The list may have changed since the search, or while waiting: read it before every single request.
                std::vector<uint64_t> ignored;
                VastError stop = LoadVastIgnored(request.limits, ignored);
                bool const skip = !stop && IsIgnored(ignored, offer.machine);
                asked.m_entry.time = m_clock.UnixSeconds();
                asked.m_askedMs = m_clock.NowMs();
                if (!stop && !skip && !m_journal.Save(asked.m_entry)) stop = Failed(Kind::Journal);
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
                SetId(asked.m_entry, id);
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
                // Taken by somebody else: the word stands in "error" (410) or only in "msg" (404).
                auto const gone = [&](char const* key) { std::string t; return Get(*json, key, t) && t.find("no_such_ask") != std::string::npos; };
                if (words && (gone("error") || gone("msg")))
                {
                    last = Failed(Kind::Taken, error.text, error.status);
                    continue;
                }
                return error.kind == Kind::NotFound ? Failed(Kind::Rejected, error.text, error.status) : error;
            }

            // Anything else may have rented it. Never ask for another one now: look for the label.
            m_journal.KnowFrom(asked.Label(), m_clock.NowMs());
            VastError const found = FindUnclear(asked, abandon);
            rental = asked;
            if (cancel) return Failed(Kind::Cancelled);
            return found ? Failed(Kind::Unclear, error ? error.text : std::string(), error.status) : VastError{};
        }
        return last;
    }

    // Looks for a rental whose request got no clear answer. Without an error it is there, and has its ID. A cancel does
    // not end it: what may have been rented must be found to be destroyed.
    VastError VastClient::FindUnclear(VastRental& rental, VastStop const& abandon)
    {
        for (int64_t pause : {5, 5, 10, 20, 30, 30})
        {
            if (!Wait(pause * 1000, abandon)) break;
            std::vector<Instance> all;
            if (List(all, abandon)) continue;
            int found = 0;
            for (Instance const& i : all)
                if (i.label == rental.Label())
                {
                    SetId(rental.m_entry, i.id);
                    ++found;
                }
            if (found == 0) continue;
            rental.m_entry.seen = true;
            m_journal.Save(rental.m_entry);
            return found == 1 ? VastError{} : Failed(Kind::Unclear); // with two of them, all are destroyed by their label
        }
        return Failed(Kind::Unclear);
    }

    VastError VastClient::WaitUntilReady(VastStart const& request, VastRental& rental, VastStarted& started, VastStop const& cancel)
    {
        VastOffer& offer = started.offer;
        int64_t start = m_clock.NowMs(), looked = start;
        std::string const keyBody = "{\"ssh_key\":" + Quoted(Trimmed(request.sshPublicKey)) + "}";
        double const highest = request.confirmedPerHour + std::max(0.0005, request.confirmedPerHour * 0.005); // rounding
        bool attached = false;
        int stopped = 0, failing = 0, keyless = 0, unattached = 0, indirect = 0, vanished = 0;
        std::string failingMessage;
        VastError last;
        for (;; Wait(kPollMs, cancel))
        {
            if (cancel) return Failed(Kind::Cancelled);
            int64_t const now = m_clock.NowMs(), away = now - std::exchange(looked, now);
            if (away > kAwayMs) start += away;
            int64_t const elapsed = now - start;
            if (elapsed >= kStartMs) return Failed(Kind::StartTimeout, last.text, last.status);

            Instance i;
            VastError error;
            Look const look = LookAt(rental.Id(), i, error, cancel);
            vanished = look == Look::Gone ? vanished + 1 : 0;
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
                // One answer is no proof: a good machine would be destroyed for it.
                if (vanished >= kGoneInARow && (rental.m_entry.seen || elapsed >= kShowMs))
                    return Failed(Kind::StartFailed, "the machine is gone");
                continue;
            }
            // A field that is not there yet is waited for; one that is wrong ends it.
            if (i.label && *i.label != rental.Label())
            {
                Disown(rental);
                return Failed(Kind::WrongMachine, "label");
            }
            if (!rental.m_entry.seen)
            {
                rental.m_entry.seen = true;
                m_journal.Save(rental.m_entry);
            }
            Tell(request, {VastEvent::Kind::Waiting, offer, &rental, m_clock.UnixSeconds(), i.message.empty() ? i.status : i.message});
            if (!i.label) continue;
            if (i.perHour) offer.perHour = std::max(offer.perHour, *i.perHour); // the cost limit counts with it: never less than offered
            if (i.machine != 0 && i.machine != rental.Machine()) return Failed(Kind::WrongMachine, "machine");
            if (i.perHour && !(*i.perHour <= highest)) return Failed(Kind::PriceChanged, Number(*i.perHour));
            bool const runs = i.status == "running";
            stopped = i.status == "exited" || i.status == "offline" ? stopped + 1 : 0;
            // Another message is progress, also when it is an error again.
            if (runs || i.failure.empty()) failing = 0;
            else failing = i.fullMessage == failingMessage ? failing + 1 : 1;
            failingMessage = i.fullMessage;
            if (!i.message.empty()) last = Failed(Kind::StartTimeout, i.message);
            if (failing >= kInARow) return Failed(Kind::StartFailed, i.failure);
            if (stopped >= kInARow) return Failed(Kind::StartFailed, i.message.empty() ? i.status : i.message);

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
            started.ssh = i.ssh, started.direct = i.direct;
            return cancel ? Failed(Kind::Cancelled) : VastError{};
        }
    }

    VastStarted VastClient::Start(VastStart const& request, std::atomic<bool> const& cancelled, std::atomic<bool> const* abandoned)
    {
        VastStop const cancel(&cancelled, abandoned), abandon(abandoned, nullptr);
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
        if (VastError const e = m_journal.Open()) return fail(e);
        if (!m_journal.Entries(open)) return fail(Failed(Kind::Journal));
        if (!open.empty() && !request.despiteOpenRental) return fail(Failed(Kind::OpenRental));

        size_t next = 0;
        int64_t avoid = 0; // the machine that did not start may have other offers
        double spent = 0; // by the machines that are gone again
        VastError last;
        for (int machine = 0; machine < std::max(request.machines, 1); ++machine)
        {
            if (last) Tell(request, {VastEvent::Kind::TryingAnother, result.offer});
            std::optional<VastRental> rental;
            VastError error = Rent(request, next, avoid, spent, rental, result.offer, cancel, abandon);
            if (rental && rental->Id() != 0) Tell(request, {VastEvent::Kind::Rented, result.offer, &*rental, rental->Since()});
            if (!error) error = WaitUntilReady(request, *rental, result, cancel);
            if (!error)
            {
                result.rental = rental;
                return result;
            }
            if (!rental) return fail(error.kind == Kind::NoOffer && last ? last : error);
            // With no ID there is nothing to destroy: the journal keeps the label, and the next search looks again.
            VastDestroyed destroyed;
            if (rental->Id() != 0 || rental->m_entry.foreign)
            {
                Tell(request, {VastEvent::Kind::Destroying, result.offer, &*rental});
                destroyed = Remove(*rental, kCleanUpMs, abandon);
            }
            if (destroyed.outcome != VastDestroyed::Outcome::Destroyed)
            {
                result.rental = rental;
                return fail(error);
            }
            result.earlier.push_back({result.offer, static_cast<double>(m_clock.NowMs() - rental->m_askedMs) / 1000});
            spent += VastCostSoFar(result.offer, result.earlier.back().seconds, kImageBytes, 0);
            last = error;
            avoid = rental->Machine();
            // Another one only when this one was there and is gone. One that was never shown may still turn up, even when the
            // server has accepted to destroy it.
            if (!rental->m_entry.seen || (error.kind != Kind::StartTimeout && error.kind != Kind::StartFailed)) break;
        }
        return fail(last);
    }

    // ---- the client: destroying ----------------------------------------------------------------------------------

    VastDestroyed VastClient::Destroy(VastRental const& given, int64_t forMs, std::atomic<bool> const* abandon)
    {
        VastRental rental = given;
        if (VastError const e = Refresh(rental)) return {VastDestroyed::Outcome::NotConfirmed, e};
        return Remove(rental, forMs, {abandon, nullptr});
    }

    VastError VastClient::Forget(std::string const& label, VastRental const* copy)
    {
        std::vector<VastEntry> entries;
        if (VastError const e = m_journal.Open()) return e;
        if (!m_journal.Entries(entries)) return Failed(Kind::Journal);
        auto const e = std::find_if(entries.begin(), entries.end(), [&](VastEntry const& x) { return x.label == label; });
        if (e == entries.end()) return !copy || OtherKey(*copy) ? VastError{} : Failed(Kind::OpenRental);
        if (e->unreadable) return Failed(Kind::Journal);
        if (!OtherKey(*e)) return Failed(Kind::OpenRental);
        return m_journal.CloseGone(label) ? VastError{} : Failed(Kind::Journal);
    }

    VastDestroyed VastClient::Remove(VastRental& rental, int64_t forMs, VastStop const& stop)
    {
        VastDestroyed result;
        VastEntry& entry = rental.m_entry;
        int64_t const start = m_clock.NowMs();
        bool ownerRead = false; // the server has shown that the machine with this ID is ours

        // Before anything else: no answer to another key says that the machine is gone, and nothing is to be asked of it.
        if (VastError e; OtherKey(entry) && !ShownAfterAll(entry, e, stop))
        {
            result.last = Failed(Kind::OtherKey, e.text, e.status);
            result.looked = !e;
            return result;
        }

        // The only place that destroys. The server has said that the machine with this ID is ours, or cannot be read and
        // the ID is from our own request, or it has never shown the machine: then the ID can be from nowhere else.
        auto const destroy = [&] {
            VastReply const r = CallPaced("DELETE", InstancePath(entry.id), "{}", stop);
            auto const json = Parse(r.body);
            VastError const e = ErrorOf(r, json ? &*json : nullptr);
            if (e && e.kind != Kind::NotFound) result.last = e;
            bool const accepted = !e && !Is(*json, "success", false);
            if (entry.seen || !(accepted ? !entry.deleted : e.kind == Kind::NotFound && !entry.tried)) return;
            entry.tried = true;
            if (accepted)
            {
                entry.deleted = true;
                entry.looks = 0;
            }
            m_journal.Save(entry);
        };
        auto const gone = [&](bool byTime) {
            m_journal.CloseGone(entry.label);
            result.outcome = VastDestroyed::Outcome::Destroyed;
            result.byTime = byTime;
            return result;
        };

        static constexpr int64_t pauses[] = {5, 5, 5, 10, 10, 20, 30};
        for (size_t round = 0;; ++round)
        {
            if (round > 0 && (m_clock.NowMs() - start >= forMs || !Wait(pauses[std::min(round, std::size(pauses)) - 1] * 1000, stop))) return result;
            if (stop) return result;

            if (entry.id != 0)
            {
                Instance i;
                VastError error;
                Look const look = LookAt(entry.id, i, error, stop);
                if (look == Look::Unreadable)
                {
                    result.last = error;
                    if (ownerRead || rental.m_ownReply || !entry.seen) destroy();
                    continue;
                }
                if (look == Look::Present)
                {
                    Owner const owner = OwnerOf(i, entry);
                    rental.m_ownReply = false; // from here on the label decides
                    ownerRead = owner == Owner::Ours;
                    if (owner != Owner::Foreign)
                    {
                        bool const adopted = i.label && Adopt(entry);
                        // Also when its entry was closed: it is there after all, and must be known until it is gone again.
                        if (!entry.seen || adopted || Closed(entry.label))
                        {
                            entry.seen = true;
                            m_journal.Save(entry);
                        }
                        if (ownerRead) destroy();
                        else result.last = Failed(Kind::WrongMachine, "no label");
                        continue;
                    }
                    // Someone else's machine. Ours, if there is one, has our label.
                    result.last = Failed(Kind::WrongMachine, "label");
                    Disown(rental);
                }
            }

            // Not under its ID: is there one with our label?
            std::vector<Instance> all;
            if (VastError const e = List(all, stop))
            {
                result.last = e;
                continue;
            }
            auto const ours = std::find_if(all.begin(), all.end(), [&](Instance const& i) { return i.label == entry.label; });
            if (ours != all.end())
            {
                SetId(entry, ours->id);
                entry.seen = ownerRead = true;
                Adopt(entry);
                m_journal.Save(entry);
                destroy();
                continue;
            }
            if (entry.id == 0)
            {
                if (Closed(entry.label)) return gone(false); // an old copy of a rental that was surely gone
                if (!entry.foreign) continue;
                result.outcome = VastDestroyed::Outcome::NotOurs;
                return result;
            }
            if (std::any_of(all.begin(), all.end(), [&](Instance const& i) { return i.id == entry.id; })) continue;
            if (entry.seen) return gone(false);
            // A machine that was never seen may only be late to show up: it is destroyed by its ID all the same, and
            // again, until the server has accepted that and still does not show it, or enough time has passed.
            if (entry.deleted && ++entry.looks >= kDeletedLooks) return gone(false);
            if (Settled(entry)) return gone(true);
            destroy();
        }
    }

    VastCheck VastClient::Check(VastRental const& given, VastStop const& cancel)
    {
        VastCheck result;
        VastRental rental = given;
        Refresh(rental); // looking is possible without the journal
        Instance i;
        if (rental.m_entry.foreign) result.error = Failed(Kind::WrongMachine, "label");
        else if (rental.Id() == 0) result.error = Failed(Kind::Unclear);
        else if (Look const look = LookAt(rental.Id(), i, result.error, cancel);
                 OtherKey(rental) && !(look == Look::Present && i.label == rental.Label())) result.error = Failed(Kind::OtherKey);
        else if (look == Look::Gone)
        {
            if (rental.m_entry.seen) result.state = VastCheck::State::Gone;
            else result.error = Failed(Kind::NotFound); // perhaps not yet there
        }
        else if (look == Look::Present)
        {
            if (Owner const owner = OwnerOf(i, rental.m_entry); owner != Owner::Ours)
            {
                result.error = Failed(Kind::WrongMachine, owner == Owner::Foreign ? "label" : "no label");
                if (owner == Owner::Foreign) Disown(rental);
            }
            else result.state = i.status == "running" ? VastCheck::State::Running : VastCheck::State::NotRunning;
            result.status = CleanText(i.status);
            result.message = i.message;
        }
        else if (cancel) result.error = Failed(Kind::Cancelled);
        return result;
    }

    VastLeftovers VastClient::FindLeftovers(VastStop const& cancel)
    {
        VastLeftovers result;
        std::vector<VastEntry> entries;
        VastError journal = m_journal.Open();
        if (journal.kind == Kind::InUse) // the machines are the other copy's business
        {
            result.error = journal;
            return result;
        }
        if (!journal && !m_journal.Entries(entries)) journal = Failed(Kind::Journal);
        std::vector<Instance> all;
        result.error = List(all, cancel);
        if (cancel) result.error = Failed(Kind::Cancelled);
        bool const complete = !result.error;
        if (complete) result.error = journal;
        int64_t const now = m_clock.UnixSeconds();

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
            VastRental r(entry != entries.end() ? *entry : VastEntry{*i.label, 0, i.machine, i.perHour.value_or(0), now});
            SetId(r.m_entry, i.id);
            r.m_entry.seen = true;
            r.m_entry.looks = r.m_entry.missingSince = 0;
            Adopt(r.m_entry);
            // Without an entry too: the next Start must know of it.
            // Not when the entries could not be read: one of them may know more.
            if (!journal && !m_journal.Save(r.m_entry) && !r.m_entry.unreadable && !result.error) result.error = Failed(Kind::Journal);
            result.running.push_back(std::move(r));
        }

        // What the journal knows and the list does not show.
        for (VastEntry& e : entries)
        {
            int64_t const known = m_clock.NowMs() - m_journal.KnownSince(e.label, m_clock.NowMs());
            if (std::any_of(all.begin(), all.end(), [&](Instance const& i) { return i.label == e.label; })) continue;
            if (OtherKey(e))
            {
                // Nothing is wrong with the search, and the list says nothing about this one: it stays as it is noted.
                Instance i;
                VastError error;
                if (complete && e.id != 0 && LookAt(e.id, i, error, cancel) == Look::Present && i.label == e.label)
                {
                    e.seen = true;
                    e.looks = e.missingSince = 0;
                    Adopt(e);
                    m_journal.Save(e);
                    result.running.push_back(VastRental(e));
                }
                else result.possible.push_back(VastRental(e, true));
                continue;
            }
            bool close = false;
            if (complete && !e.unreadable)
            {
                Instance i;
                VastError error;
                if (e.id != 0)
                {
                    Look const look = LookAt(e.id, i, error, cancel);
                    if (look == Look::Unreadable)
                    {
                        if (!result.error) result.error = cancel ? Failed(Kind::Cancelled) : error;
                        result.possible.push_back(VastRental(e));
                        continue;
                    }
                    if (Owner const owner = look == Look::Present ? OwnerOf(i, e) : Owner::NotSaid; owner == Owner::Foreign)
                    {
                        ForgetId(e); // only the label counts now
                        e.foreign = true;
                    }
                    else if (look == Look::Present)
                    {
                        e.seen = true;
                        e.looks = 0;
                        if (i.label) Adopt(e);
                        m_journal.Save(e);
                        (owner == Owner::Ours ? result.running : result.possible).push_back(VastRental(e));
                        continue;
                    }
                }
                ++e.looks;
                if (e.idTime > now) e.idTime = now; // the PC's clock was put back
                if (e.missingSince == 0 || e.missingSince > now) e.missingSince = now;
                if (e.id != 0)
                    close = (e.seen && std::none_of(all.begin(), all.end(), [&](Instance const& x) { return x.id == e.id; })) ||
                            (!e.seen && ((e.deleted && e.looks >= kDeletedLooks) || Settled(e)));
                // Unclear whether there ever was one. The clock may have been put forward, so an hour by it is not enough.
                else close = now - e.missingSince >= kPossibleS && e.looks >= kPossibleLooks && known >= kSettleS * 1000;
                if (close) m_journal.CloseGone(e.label);
                else m_journal.Save(e);
            }
            if (!close) result.possible.push_back(VastRental(e));
        }
        return result;
    }
}
