#include "RunRecord.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <optional>
#include <random>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "../engine/json.h"

namespace fs = std::filesystem;

namespace srup_app
{
    // ---- foreign text ----------------------------------------------------------------------------------------------

    namespace
    {
        constexpr size_t kForeignMost = 4096; // of a text that is looked at
        constexpr char kPath[] = "<path>", kAddress[] = "<address>", kName[] = "<name>", kSecret[] = "<key>";

        bool Digit(char c) { return c >= '0' && c <= '9'; }
        bool Letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || static_cast<unsigned char>(c) >= 0x80; }
        bool Hex(char c) { return Digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
        bool Quote(char c) { return c == '"' || c == '\'' || c == '`'; }
        // Between the words that are looked at one by one.
        bool Between(char c) { return c == ' ' || Quote(c) || std::string_view("<>()[]{},;=|!?").find(c) != std::string_view::npos; }

        std::string Lower(std::string_view s)
        {
            std::string out(s);
            for (char& c : out) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
            return out;
        }

        bool OneOf(std::string_view word, std::initializer_list<std::string_view> words)
        {
            return std::find(words.begin(), words.end(), word) != words.end();
        }

        // The length of the UTF-8 character at the beginning, 0: it is none.
        size_t CharacterAt(std::string_view s, uint32_t& code)
        {
            auto const byte = [&](size_t i) { return static_cast<uint32_t>(static_cast<unsigned char>(s[i])); };
            uint32_t const b = byte(0);
            size_t const n = b < 0x80 ? 1 : b >= 0xC2 && b < 0xE0 ? 2 : b >= 0xE0 && b < 0xF0 ? 3 : b >= 0xF0 && b < 0xF5 ? 4 : 0;
            if (n == 0 || n > s.size()) return 0;
            code = n == 1 ? b : b & (0x7Fu >> n);
            for (size_t i = 1; i < n; ++i)
            {
                if ((byte(i) & 0xC0) != 0x80) return 0;
                code = code << 6 | (byte(i) & 0x3F);
            }
            if ((n == 3 && code < 0x800) || (n == 4 && (code < 0x10000 || code > 0x10FFFF)) || (code >= 0xD800 && code < 0xE000)) return 0;
            return n;
        }

        // Its lines, without control characters and marks that change the direction of text or are not seen.
        std::vector<std::string> LinesOf(std::string_view text)
        {
            std::vector<std::string> lines(1);
            for (size_t i = 0; i < text.size();)
            {
                uint32_t code = 0;
                size_t const n = CharacterAt(text.substr(i), code);
                std::string& line = lines.back();
                bool const unseen = code < 0x20 || (code >= 0x7F && code <= 0xA0) || code == 0xAD || (code >= 0x200B && code <= 0x200F) ||
                                    (code >= 0x2028 && code <= 0x202F) || (code >= 0x2060 && code <= 0x206F) || code == 0xFEFF;
                if (n == 0) line += '?';
                else if (code == '\n' || code == '\r') lines.emplace_back();
                else if (!unseen && code != ' ') line.append(text.substr(i, n));
                else if (!line.empty() && line.back() != ' ') line += ' ';
                i += std::max<size_t>(n, 1);
            }
            return lines;
        }

        // Anything like "2001:db8::7", also with a zone, and "::ffff:1.2.3.4".
        bool IsIpV6(std::string_view word)
        {
            word = word.substr(0, word.find('%'));
            return std::count(word.begin(), word.end(), ':') >= 2 &&
                   std::all_of(word.begin(), word.end(), [](char c) { return Hex(c) || c == ':' || c == '.'; });
        }

        // "ip-203-0-113-7": four numbers in a row.
        bool HasDashedAddress(std::string_view word)
        {
            int numbers = 0;
            for (size_t i = 0; i < word.size();)
            {
                size_t const from = i;
                while (i < word.size() && Digit(word[i])) ++i;
                numbers = i == from || i - from > 3 ? 0 : numbers + 1;
                if (numbers >= 4) return true;
                if (i < word.size() && word[i] != '-') numbers = 0;
                ++i;
            }
            return false;
        }

        // A run of letters and digits as no word has it: a key, a fingerprint, a random name.
        bool IsSecret(std::string_view word)
        {
            auto const looks = [](std::string_view s, size_t most, size_t hexMost) {
                bool digit = false, upper = false, lower = false, hex = true;
                size_t turns = 0; // from small to capital letters, or back
                for (size_t i = 0; i < s.size(); ++i)
                {
                    bool const up = s[i] >= 'A' && s[i] <= 'Z', low = s[i] >= 'a' && s[i] <= 'z';
                    digit = digit || Digit(s[i]), upper = upper || up, lower = lower || low, hex = hex && Hex(s[i]);
                    if (i > 0) turns += (up && s[i - 1] >= 'a' && s[i - 1] <= 'z') || (low && s[i - 1] >= 'A' && s[i - 1] <= 'Z');
                }
                if (hex && s.size() >= hexMost) return true;
                return (s.size() >= most && digit && (upper || lower)) || (s.size() >= 20 && 5 * turns > 2 * s.size());
            };
            if (word.size() < 12) return false;
            if (word.size() >= 40) return true;
            std::string joined;
            bool capital = false, small = false, digit = false;
            for (size_t from = 0; from <= word.size();)
            {
                size_t const to = std::min(word.find_first_of("-_:+", from), word.size());
                std::string_view const piece = word.substr(from, to - from);
                if (looks(piece, 16, 12)) return true;
                joined += piece;
                from = to + 1;
            }
            for (char const c : joined)
                capital = capital || (c >= 'A' && c <= 'Z'), small = small || (c >= 'a' && c <= 'z'), digit = digit || Digit(c);
            if (joined.size() >= 16 && std::all_of(joined.begin(), joined.end(), Hex)) return true;
            return joined.size() >= 20 && capital && small && digit;
        }

        // One line, from left to right.
        class Redaction
        {
        public:
            explicit Redaction(std::string_view line) : m_line(line) {}

            std::string Result()
            {
                while (m_at < m_line.size())
                {
                    if (Between(m_line[m_at])) m_out += m_line[m_at++];
                    else Word();
                }
                return std::move(m_out);
            }

        private:
            // Where the sentence with a path goes on: at the next ": ", or not at all. A path may have blanks in it, and where it
            // ends then cannot be seen.
            size_t ClauseEnd(size_t from) const
            {
                for (size_t i = m_line.find(':', from); i != std::string_view::npos; i = m_line.find(':', i + 1))
                    if (i + 1 == m_line.size() || m_line[i + 1] == ' ') return i;
                return m_line.size();
            }

            // The last quotation mark like the one before the word that can be the closing one: there may be others in the path.
            size_t PathEnd() const
            {
                size_t const end = ClauseEnd(m_at + 2);
                if (m_at == 0 || !Quote(m_line[m_at - 1])) return end;
                auto const within = [&](size_t i) { return i < m_line.size() && (Letter(m_line[i]) || Digit(m_line[i])); };
                for (size_t i = end; i-- > m_at;)
                    if (m_line[i] == m_line[m_at - 1] && !within(i + 1)) return i;
                return end;
            }

            void Word()
            {
                size_t end = m_at;
                while (end < m_line.size() && !Between(m_line[end])) ++end;
                std::string_view const whole = m_line.substr(m_at, end - m_at);
                std::string const small = Lower(whole);
                auto const has = [&](std::string_view what) { return small.find(what) != std::string::npos; };

                bool const drive = whole.size() > 2 && small[0] >= 'a' && small[0] <= 'z' && whole[1] == ':';
                bool const back = whole.find('\\') != std::string_view::npos;
                bool const begins = whole[0] == '~' || (whole.size() > 1 && (whole[0] == '%' || whole[0] == '/'));
                if (drive || back || begins || has("/home/") || has("/users/") || has("/documents and settings/") || has("file:/"))
                {
                    // Not from its beginning: what is before it may belong to it.
                    if (back && !drive && !whole.starts_with("\\\\"))
                    {
                        size_t const clause = m_out.rfind(": ");
                        m_out.resize(clause == std::string::npos ? 0 : clause + 2);
                    }
                    m_at = PathEnd();
                    m_out += kPath;
                    m_before.clear();
                    return;
                }

                std::string_view word = whole;
                while (!word.empty() && (word.back() == '.' || word.back() == ':')) word.remove_suffix(1);
                std::string const plain = small.substr(0, word.size());
                std::string const before = m_before;
                if (!word.empty()) m_before = plain; // the ":" between two quotation marks is no word
                char const* instead = nullptr;
                if (word.empty())
                {
                }
                else if (word.find('/') != std::string_view::npos)
                {
                    if (word.size() > 1 && !OneOf(plain, {"i/o", "input/output", "n/a", "and/or", "tcp/ip", "read/write"})) instead = kAddress;
                }
                else if (word.find('@') != std::string_view::npos || IsIpV6(whole) || IsIpV6(whole.substr(std::min(whole.find(':'), whole.size() - 1) + 1)) || // also "ip:2001:db8::7"
                         HasDashedAddress(word)) instead = kAddress;
                else if (size_t const dots = static_cast<size_t>(std::count(word.begin(), word.end(), '.')); dots > 0)
                {
                    // A computer, a file, or an address of digits. "8.1" is a version.
                    bool const letters = std::any_of(word.begin(), word.end(), Letter);
                    if (letters ? !OneOf(plain, {"ssh.exe", "ssh-keygen.exe"}) : dots > 1) instead = letters ? kName : kAddress;
                }
                if (!instead && !word.empty())
                {
                    if (IsSecret(word) || plain.starts_with("sha256:") || plain.starts_with("md5:") || FollowsSecret(before)) instead = kSecret;
                    else if (FollowsHost(before, plain, end)) instead = kAddress;
                }
                if (instead) m_out += instead;
                else m_out += word;
                m_out += whole.substr(word.size());
                m_at = end;
            }

            // After "ssh-ed25519 ", "token=" and the like.
            bool FollowsSecret(std::string const& before) const
            {
                char const mark = m_at > 0 ? m_line[m_at - 1] : ' ';
                if (OneOf(before, {"ssh-ed25519", "ssh-rsa", "bearer", "token", "password", "passphrase", "secret"})) return true;
                return mark == '=' && (before.ends_with("key") || before.ends_with("token") || before.ends_with("secret"));
            }

            // "connect to host tower port 22", "Connection closed by tower port 22", "resolve hostname tower".
            bool FollowsHost(std::string const& before, std::string const& word, size_t next) const
            {
                std::string_view const rest = m_line.substr(next);
                bool const port = rest.starts_with(" port ") && rest.size() > 6 && Digit(rest[6]);
                if (port && !OneOf(word, {"to", "on", "at", "the", "a", "remote", "local", "ssh"})) return true;
                if (OneOf(before, {"hostname", "user", "username"})) return !OneOf(word, {"is", "name", "not", "or", "and", "lookup"});
                return before == "host" && !OneOf(word, {"key", "keys", "is", "was", "has", "not", "name", "and", "or", "closed", "by", "down", "for", "to",
                                                         "identification", "unreachable", "verification"});
            }

            std::string_view const m_line;
            size_t m_at = 0;
            std::string m_out;
            std::string m_before; // the word before, in small letters
        };

        void CutBetweenCharacters(std::string& s, size_t most)
        {
            if (s.size() <= most) return;
            while (most > 0 && (static_cast<unsigned char>(s[most]) & 0xC0) == 0x80) --most;
            s.resize(most);
        }
    }

    std::string Redacted(std::string_view text, size_t most)
    {
        bool const cut = text.size() > kForeignMost;
        if (cut)
        {
            // Not within a word: the rest of an address need not look like one.
            text = text.substr(0, kForeignMost);
            text = text.substr(0, std::min(text.find_last_of(" \r\n"), text.size()));
        }
        std::string out;
        for (std::string const& line : LinesOf(text))
        {
            std::string const clean = Redaction(line).Result();
            size_t const from = clean.find_first_not_of(' '), to = clean.find_last_not_of(' ');
            if (from == std::string::npos) continue;
            if (!out.empty()) out += " / ";
            out.append(clean, from, to - from + 1);
        }
        if (out.size() <= most) return out;
        CutBetweenCharacters(out, most > 3 ? most - 3 : 0);
        return out + "...";
    }

    // ---- the files -------------------------------------------------------------------------------------------------

    namespace
    {
        constexpr size_t kLastBytes = 8 << 10; // for the last lines of a full file
        constexpr int kTries = 5;              // to write a line: a virus scanner may have the file for a moment
        constexpr std::chrono::milliseconds kPause{200};
        constexpr char kMark[] = "open-run.json";
        constexpr int64_t kLastTime = 253402300799; // the end of the year 9999

        struct Moment
        {
            int year, month, day, hour, minute, second;
        };
        Moment Utc(int64_t time)
        {
            using namespace std::chrono;
            sys_seconds const t{seconds(std::clamp<int64_t>(time, 0, kLastTime))};
            sys_days const d = floor<days>(t);
            year_month_day const ymd(d);
            hh_mm_ss const hms(t - d);
            return {int(ymd.year()), static_cast<int>(unsigned(ymd.month())), static_cast<int>(unsigned(ymd.day())),
                    static_cast<int>(hms.hours().count()), static_cast<int>(hms.minutes().count()), static_cast<int>(hms.seconds().count())};
        }
        // The pattern with each run of '#' replaced by the next value, with zeros before it.
        std::string Stamp(std::string_view pattern, Moment const& m)
        {
            std::string out(pattern);
            int const values[] = {m.year, m.month, m.day, m.hour, m.minute, m.second};
            size_t end = 0;
            for (int value : values)
            {
                size_t const n = value == m.year && end == 0 ? 4 : 2;
                size_t const from = out.find('#', end);
                end = from + n;
                for (size_t i = end; i-- > from; value /= 10) out[i] = static_cast<char>('0' + value % 10);
            }
            return out;
        }

        // As Begin says. Every other file in the folder is somebody else's.
        bool IsRecord(fs::path::string_type const& name)
        {
            static constexpr std::string_view pattern = "run-########-######-******.txt"; // digits, and small hex digits
            if (name.size() != pattern.size()) return false;
            for (size_t i = 0; i < name.size(); ++i)
            {
                auto const c = name[i];
                bool const digit = c >= '0' && c <= '9';
                bool const fits = pattern[i] == '#'   ? digit
                                  : pattern[i] == '*' ? digit || (c >= 'a' && c <= 'f')
                                                      : c == static_cast<fs::path::value_type>(pattern[i]);
                if (!fits) return false;
            }
            return true;
        }

        enum class Place
        {
            New,
            End,    // of a file that is there
            Instead // of what is in it, if it is there
        };
        // Others may read it, and rename or delete it between two lines.
        int OpenFile(fs::path const& path, Place place, int& error)
        {
            error = 0;
            int file = -1;
#ifdef _WIN32
            int const how = place == Place::New ? _O_APPEND | _O_CREAT | _O_EXCL : place == Place::End ? _O_APPEND : _O_CREAT | _O_TRUNC;
            error = _wsopen_s(&file, path.c_str(), _O_WRONLY | _O_BINARY | _O_NOINHERIT | how, _SH_DENYWR, _S_IREAD | _S_IWRITE);
#else
            int const how = place == Place::New ? O_APPEND | O_CREAT | O_EXCL : place == Place::End ? O_APPEND : O_CREAT | O_TRUNC;
            file = open(path.c_str(), O_WRONLY | O_CLOEXEC | how, 0600);
            if (file < 0) error = errno;
#endif
            return file;
        }

        // With one call: what is written once is in the system's hands, also when this process ends.
        void WriteAndClose(int file, std::string const& text)
        {
#ifdef _WIN32
            [[maybe_unused]] int const written = _write(file, text.data(), static_cast<unsigned>(text.size()));
            _close(file);
#else
            [[maybe_unused]] ssize_t const written = write(file, text.data(), text.size());
            close(file);
#endif
        }

        // A whole number from 0. Nothing: it is not there, or is none.
        std::optional<int64_t> CountIn(srup::Json const& j, char const* key)
        {
            srup::Json const* v = j.find(key);
            if (!v || !v->is_number() || !(v->number() >= 0) || v->number() > 1e15 || v->number() != std::floor(v->number())) return {};
            return static_cast<int64_t>(v->number());
        }
    }

    std::optional<OpenRun> TakeOpenRun(fs::path const& folder) noexcept
    {
        try
        {
            fs::path const path = folder / kMark;
            std::error_code ec;
            if (folder.empty() || !fs::exists(fs::symlink_status(path, ec))) return {};
            std::string text;
            for (int tries = 1; tries <= kTries; ++tries)
            {
                std::ifstream in(path, std::ios::binary);
                if (in)
                {
                    char buffer[1024];
                    in.read(buffer, sizeof(buffer));
                    text.assign(buffer, static_cast<size_t>(in.gcount()));
                    break;
                }
                if (tries < kTries) std::this_thread::sleep_for(kPause);
            }
            OpenRun run;
            try
            {
                srup::Json const j = srup::Json::parse(text);
                if (std::optional<int64_t> const since = CountIn(j, "time"); since && *since > 0 && *since <= kLastTime) run = {*since, CountIn(j, "saved")};
            }
            catch (std::exception const&) // damaged: a run was cut off all the same
            {
            }
            for (int tries = 1; !fs::remove(path, ec) && ec && tries < kTries; ++tries) std::this_thread::sleep_for(kPause);
            return run;
        }
        catch (...)
        {
            return {};
        }
    }

    struct RunRecord::State
    {
        struct Job
        {
            std::optional<int64_t> begin; // a new file
            std::string text;             // for the file before it
            bool mark = false;            // `text` is that of the mark; empty: it goes
        };

        fs::path folder;
        std::mutex mutex; // of what follows, never held while the disk is used
        std::condition_variable wake, told;
        std::deque<Job> jobs;
        bool working = false, closing = false, over = false;
        bool begun = false, full = false;
        size_t bytes = 0;

        fs::path file; // the thread's; empty: there is none

        void Begin(int64_t time)
        {
            file.clear();
            std::error_code ec;
            fs::create_directories(folder, ec);
            std::string const name = Stamp("run-########-######-", Utc(time));
            std::random_device random;
            for (int tries = 0; tries < kTries && file.empty(); ++tries)
            {
                std::string number;
                for (int i = 0; i < 6; ++i) number += "0123456789abcdef"[random() & 15];
                fs::path const path = folder / (name + number + ".txt");
                int error = 0;
                int const f = OpenFile(path, Place::New, error);
                if (f < 0) continue;
                WriteAndClose(f, {});
                file = path;
            }
            if (!file.empty()) RemoveOld();
        }

        void RemoveOld() const
        {
            std::vector<fs::path::string_type> names;
            std::error_code ec;
            for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
            {
                fs::path::string_type name = it->path().filename().native();
                std::error_code other;
                if (!IsRecord(name) || name == file.filename().native()) continue;
                if (it->symlink_status(other).type() == fs::file_type::regular) names.push_back(std::move(name));
            }
            if (names.size() < kFiles) return; // with the new one
            std::sort(names.begin(), names.end());
            for (size_t i = 0; i + kFiles <= names.size(); ++i) fs::remove(folder / names[i], ec);
        }

        // True: done with it, one way or the other.
        bool Append(std::string const& text) const
        {
            if (file.empty() || text.empty()) return true;
            int error = 0;
            int const f = OpenFile(file, Place::End, error);
            if (f < 0) return error == ENOENT; // somebody has deleted it
            WriteAndClose(f, text);
            return true;
        }

        bool PutMark(std::string const& text) const // the same
        {
            if (text.empty())
            {
                std::error_code ec;
                fs::remove(folder / kMark, ec);
                return !ec;
            }
            int error = 0;
            int const f = OpenFile(folder / kMark, Place::Instead, error);
            if (f < 0) return error == ENOENT; // there is no folder
            WriteAndClose(f, text);
            return true;
        }

        void Loop()
        {
            std::unique_lock lock(mutex);
            for (;;)
            {
                working = false;
                told.notify_all();
                wake.wait(lock, [&] { return closing || !jobs.empty(); });
                if (jobs.empty()) break;
                working = true;
                Job job = std::move(jobs.front());
                jobs.pop_front();
                for (; !job.begin && !job.mark && !jobs.empty() && !jobs.front().begin && !jobs.front().mark; jobs.pop_front()) job.text += jobs.front().text;
                lock.unlock();
                try
                {
                    if (job.begin) Begin(*job.begin);
                    for (int tries = 1; !(job.mark ? PutMark(job.text) : Append(job.text)) && tries < kTries; ++tries) std::this_thread::sleep_for(kPause);
                }
                catch (std::exception const&)
                {
                }
                lock.lock();
            }
            over = true;
            told.notify_all();
        }
    };

    RunRecord::RunRecord(fs::path folder)
    {
        if (folder.empty()) return;
        m_state = std::make_shared<State>();
        m_state->folder = std::move(folder);
    }

    RunRecord::~RunRecord()
    {
        if (!m_state) return;
        std::unique_lock lock(m_state->mutex);
        m_state->closing = true;
        m_state->wake.notify_all();
        if (m_state->begun) m_state->told.wait_for(lock, std::chrono::seconds(1), [&] { return m_state->over; });
    }

    void RunRecord::Begin(int64_t time) noexcept
    {
        if (!m_state) return;
        try
        {
            std::lock_guard lock(m_state->mutex);
            m_state->jobs.push_back({time, {}, false});
            m_state->bytes = 0, m_state->full = false;
            if (!m_state->begun)
            {
                // Not joined: a disk that does not answer must not keep anybody waiting.
                std::thread([state = m_state] {
                    try
                    {
                        state->Loop();
                    }
                    catch (...) // no memory: nothing more is written
                    {
                    }
                }).detach();
                m_state->begun = true;
            }
            m_state->wake.notify_all();
        }
        catch (...)
        {
        }
    }

    void RunRecord::Write(int64_t time, std::string_view line, bool last) noexcept
    {
        if (!m_state) return;
        try
        {
            State& s = *m_state;
            std::lock_guard lock(s.mutex);
            if (!s.begun || (s.full && !last)) return;
            std::string const when = Stamp("####-##-## ##:##:##  ", Utc(time));
            std::string text(line);
            for (char& c : text) c = static_cast<unsigned char>(c) < 0x20 || c == 0x7F ? ' ' : c;
            CutBetweenCharacters(text, kLineBytes);
            text = when + text + "\n";
            if (!last && s.bytes + text.size() > kBytes)
            {
                s.full = true;
                text = when + "This file is full: from here on only the end of the run is noted.\n";
            }
            else if (last && s.bytes + text.size() > kBytes + kLastBytes) return;
            size_t const size = text.size();
            s.jobs.push_back({std::nullopt, std::move(text), false});
            s.bytes += size;
            s.wake.notify_all();
        }
        catch (...)
        {
        }
    }

    void RunRecord::Mark(OpenRun const& run) noexcept
    {
        try
        {
            PutMark("{\"time\": " + std::to_string(run.since) + (run.saved ? ", \"saved\": " + std::to_string(*run.saved) : std::string()) + "}\n");
        }
        catch (...) // no memory
        {
        }
    }

    void RunRecord::Unmark() noexcept { PutMark({}); }

    void RunRecord::PutMark(std::string text) noexcept
    {
        if (!m_state) return;
        try
        {
            std::lock_guard lock(m_state->mutex);
            if (!m_state->begun) return;
            m_state->jobs.push_back({std::nullopt, std::move(text), true});
            m_state->wake.notify_all();
        }
        catch (...)
        {
        }
    }

    bool RunRecord::Wait(int64_t ms) noexcept
    {
        if (!m_state) return true;
        try
        {
            State& s = *m_state;
            std::unique_lock lock(s.mutex);
            auto const done = [&] { return s.over || (s.jobs.empty() && !s.working); };
            return !s.begun || s.told.wait_for(lock, std::chrono::milliseconds(ms), done);
        }
        catch (...)
        {
            return false;
        }
    }
}
