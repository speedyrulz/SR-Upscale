// The record of a rented run (src/app/RunRecord.h): what it takes out of the words of others, and its files.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "../../src/app/RunRecord.h"
#include "test.h"

using namespace srup_app;
namespace fs = std::filesystem;

namespace
{
    constexpr int64_t kTime = 1798230114; // 2026-12-25 20:21:54 UTC

    struct TempFolder
    {
        fs::path path = fs::temp_directory_path() / ("srup_record_test_" + std::to_string(std::random_device{}()));
        TempFolder() = default;
        TempFolder(TempFolder const&) = delete;
        TempFolder& operator=(TempFolder const&) = delete;
        ~TempFolder()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
        std::vector<std::string> Names() const
        {
            std::vector<std::string> names;
            std::error_code ec;
            for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) names.push_back(it->path().filename().string());
            std::sort(names.begin(), names.end());
            return names;
        }
        void Put(char const* name, std::string const& text = "x") const
        {
            std::error_code ec;
            fs::create_directories(path, ec);
            std::ofstream(path / name, std::ios::binary) << text;
        }
    };

    std::string Read(fs::path const& file)
    {
        std::ifstream in(file, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), {}};
    }

    bool Is(char const* text, char const* expected)
    {
        std::string const out = Redacted(text);
        if (out != expected) std::printf("  '%s'\n  is '%s'\n", text, out.c_str());
        return out == expected;
    }
    bool Without(std::string const& text, std::vector<char const*> const& gone)
    {
        std::string const out = Redacted(text);
        bool const good = std::none_of(gone.begin(), gone.end(), [&](char const* g) { return out.find(g) != std::string::npos; });
        if (!good) std::printf("  '%s'\n  is '%s'\n", text.c_str(), out.c_str());
        return good;
    }
}

TEST(record_keeps_the_words_of_errors)
{
    for (char const* same :
         {"Permission denied (publickey)", "Host key verification failed.", "Too many authentication failures", "silent for too long",
          "kex_exchange_identification: read: Connection reset by peer", "the worker does not answer: the line ended", "nothing advances",
          "ssh.exe ended with code 255.", "ssh.exe does not start: Access is denied.", "command-line: line 0: Bad configuration option: updatehostkeys",
          "Another SSH host key than at the first connection: this may not be the same machine.", "No route to host", "protocol 2", "CUDA out of memory",
          "Your account lacks credit; please add some.", "Error response from daemon: no such image", "I/O error", "this / that", "HTTP 503, 12 s", "exited",
          "command-line: Bad configuration option: KbdInteractiveAuthentication", "Bad configuration option: StrictHostKeyChecking", "RTX 4060 Ti",
          "TEST: the machine does not answer", "libgpg-error0 1.47 std::bad_alloc", "\xC3\x9C" "berpr\xC3\xBC" "fen Sie die Verbindung", ""})
        CHECK(Is(same, same));
}

TEST(record_of_what_ssh_says)
{
    CHECK(Is("ssh: connect to host 1.2.3.4 port 40123: Connection timed out", "ssh: connect to host <address> port 40123: Connection timed out"));
    CHECK(Is("ssh: connect to host ssh5.vast.ai port 12345: Connection refused", "ssh: connect to host <name> port 12345: Connection refused"));
    CHECK(Is("ssh: connect to host 2001:db8::7 port 22: Network is unreachable", "ssh: connect to host <address> port 22: Network is unreachable"));
    CHECK(Is("ssh: connect to host tower port 22: Connection refused", "ssh: connect to host <address> port 22: Connection refused"));
    CHECK(Is("root@203.0.113.7: Permission denied (publickey).", "<address>: Permission denied (publickey)."));
    CHECK(Is("root@ssh5.vast.ai: Permission denied (publickey,password).", "<address>: Permission denied (publickey,password)."));
    CHECK(Is("ssh: Could not resolve hostname ssh5.vast.ai: No such host is known.", "ssh: Could not resolve hostname <name>: No such host is known."));
    CHECK(Is("ssh: Could not resolve hostname tower: No such host is known.", "ssh: Could not resolve hostname <address>: No such host is known."));
    CHECK(Is("Connection closed by 203.0.113.7 port 40022", "Connection closed by <address> port 40022"));
    CHECK(Is("Connection to 203.0.113.7 closed by remote host.", "Connection to <address> closed by remote host."));
    CHECK(Is("client_loop: send disconnect: Connection reset", "client_loop: send disconnect: Connection reset"));
    CHECK(Is("Load key \"C:\\\\Users\\\\Some Name\\\\AppData\\\\Local\\\\SRUpscale\\\\ssh\\\\srup-ssh-0123456789abcdef\\\\key\": bad permissions",
             "Load key \"<path>\": bad permissions"));
    CHECK(Is("Load key \"C:\\Users\\Some Name\\AppData\\Local\\key\": invalid format", "Load key \"<path>\": invalid format"));
    CHECK(Is("Permissions for 'C:\\Users\\Some O'Brien\\key' are too open.", "Permissions for '<path>' are too open."));
    CHECK(Is("Could not create directory 'C:\\Users\\Some Name/.ssh' (No such file or directory).", "Could not create directory '<path>' (No such file or directory)."));
    CHECK(Is("Failed to add the host to the list of known hosts (C:\\Users\\Some Name/.ssh/known_hosts).", "Failed to add the host to the list of known hosts (<path>"));
    CHECK(Is("hostkeys_foreach failed for /c/Users/Some Name/.ssh/known_hosts: Permission denied", "hostkeys_foreach failed for <path>: Permission denied"));
    CHECK(Is("Identity file C:/Users/Some Name/.ssh/id not accessible: No such file or directory.", "Identity file <path>: No such file or directory."));
    CHECK(Is("Warning: Permanently added 'srup-machine' (ED25519) to the list of known hosts.", "Warning: Permanently added 'srup-machine' (ED25519) to the list of known hosts."));
    CHECK(Is("Warning: Permanently added '[ssh5.vast.ai]:12345' (ED25519) to the list of known hosts.",
             "Warning: Permanently added '[<name>]:12345' (ED25519) to the list of known hosts."));
    CHECK(Is("Warning: Permanently added '[2001:db8::7]:22' (ED25519)", "Warning: Permanently added '[<address>]:22' (ED25519)"));
    CHECK(Is("SHA256:uNiVztksCsDhcc0u9e8BrLJXVeSGMNOTREAL0123456.", "<key>."));
    CHECK(Is("Offending ECDSA key in C:\\Users\\Some Name/.ssh/known_hosts:12", "Offending ECDSA key in <path>"));
    CHECK(Is("connect: /run/srup/worker.sock: No such file or directory", "connect: <path>: No such file or directory"));
    // Two lines, and as the session joins them.
    CHECK(Is("ssh: connect to host 1.2.3.4 port 1: Connection refused\r\nLost at C:\\a b\\c", "ssh: connect to host <address> port 1: Connection refused / Lost at <path>"));
    CHECK(Is("Load key \"key\": bad permissions root@1.2.3.4: Permission denied (publickey).", "Load key \"key\": bad permissions <address>: Permission denied (publickey)."));
}

TEST(record_of_paths_and_names)
{
    for (char const* text :
         {"C:\\Users\\Some Name\\AppData\\Local\\Temp\\x", "\"C:\\Users\\Some Name\\Pictures\\Our Holiday.jpg\" cannot be read", "cannot read D:\\Some Name\\Our Holiday.jpg",
          "\\\\nas\\Some Name\\Our Holiday.jpg: the network path was not found", "\\\\?\\C:\\Users\\Some Name\\Holiday", "file:///C:/Users/Some%20Name/Holiday.jpg",
          "/home/some Name/Holiday.jpg is missing", "cannot open ~/Some Name/Holiday: denied", "c:/users/Some Name/Holiday", "%TEMP%\\Some Name\\Holiday",
          "/Users/Some Name/Holiday", "'/mnt/c/Users/Some Name/Holiday'", "DESKTOP-Holiday\\Some Name: denied", "bad 'C:\\Users\\Some' Name\\Holiday' x",
          "Some Name\\Holiday: x", "/data/Some other Name/Holiday.png x", "/data/Some Name", "'/data/Some Name' x", "C:Some Name\\Holiday", "`C:\\Users\\Some Name\\Holiday` and `D:\\Some Name\\Holiday`",
          "the user Some-Name: x: C:\\Users\\Some N", "Holiday.jpg: not a picture", "Holiday@Name.example"})
        CHECK(Without(text, {"Some", "Name", "Holiday", "C:", "c:", "nas"}));
    // Cut by whoever passed it on.
    CHECK(Without("Load key \"C:\\\\Users\\\\Some Na", {"Some", "Na"}) && Without("Load key \"C:\\\\Us", {"Us"}));
    CHECK(Is("cannot open 'C:\\a b\\c.jpg': Access is denied.", "cannot open '<path>': Access is denied."));
    CHECK(Is("cannot read the model: Input/output error", "cannot read the model: Input/output error"));
}

TEST(record_of_addresses_and_keys)
{
    for (char const* text : {"203.0.113.7", "203.0.113.7:40022", "(203.0.113.7)", "addr=203.0.113.7,port=1", "[::ffff:203.0.113.7]", "at 203.0.113.7.", "http://203.0.113.7/x",
                             "ip-203-0-113-7", "203.0.113", "x203.0.113.7", "203.0.113.7-1", "tcp:203.0.113.7:1"})
        CHECK(Without(text, {"203", "113"}));
    for (char const* text : {"2001:db8::7", "2001:0db8:0000:0000:0000:ff00:0042:8329", "[2001:db8::7]:22", "fe80::db8%eth0", "2001:DB8::7.", "2001:db8::", "2001:db8::: x", "ip:2001:db8::7", "addr:fe80::db8:23:7"})
        CHECK(Without(text, {"db8", "DB8", "8329", "eth0"}));
    for (char const* text : {"ssh5.vast.ai", "ssh5.vast.ai:12345", "https://ssh5.vast.ai/api/v0", "ssh5.vast.a", "SSH5.VAST.AI", "\"ssh5.vast.ai\"", "machine.ssh5.vast.ai."})
        CHECK(Without(text, {"ssh5", "SSH5", "vast"}));
    for (char const* text : {"\"username\": \"some_name\"", "\"username\":\"some_name\"", "{'username': 'some_name', 'id': 123456}", "username: some_name"})
        CHECK(Without(text, {"some", "_name"}));
    std::string const key = "AAAAC3NzaC1lZDI1NTE5AAAAIJ4bVv0example0example0example0example0ab";
    for (std::string const& text : std::vector<std::string>{"ssh-ed25519 " + key + " sr-upscale", key, "key=" + key, "'" + key + "'", "ssh-ed25519 AAAAC3Nz",
                                                            "Bearer AAAAC3Nz", "token: AAAAC3Nz", "api_key=AAAAC3Nz", key.substr(0, 20)})
        CHECK(Without(text, {"AAAAC3Nz"}));
    for (char const* text : {"0123456789abcdef0123456789abcdef", "0123456789ab", "0123-4567-89ab-cdef-0123", "01234567-89ab-cdef-0123-456789abcdef", "srup-0123456789abcdef-0123456789abcdef",
                             "0123/4567+89ab==", "0123_4567_89ab_cdef", "0123:4567:89ab", "0123GHJKLMNPQRSTUVwxyz", "x-0123GHjkLMnp0QRstu-x"})
        CHECK(Without(text, {"0123", "4567"}));
}

TEST(record_of_odd_text)
{
    CHECK(Is("a\tb\x01 c\x7F" "d  e \n\n f\r\n", "a b c d e / f"));
    CHECK(Is("a\xFFz \xC3", "a?z ?") && Is("a\xE2\x80\xAE" "b\xE2\x80\x8B" "c\xEF\xBB\xBF" "d\xC2\x85" "e", "a b c d e"));
    std::string const many(5000, 'x');
    CHECK(Redacted(many) == "<key>" || Redacted(many).empty());
    std::string words;
    for (int i = 0; i < 2000; ++i) words += "\xC3\xA4\xC3\xB6 ";
    std::string const cut = Redacted(words, 100);
    CHECK(cut.size() <= 100 && cut.size() > 90 && cut.ends_with("...") && cut.find('?') == std::string::npos);
    CHECK(Redacted("abcdef", 2).size() <= 5);
    // Whatever comes, it ends, and gives one line without control characters.
    std::mt19937 rng(1);
    static constexpr char kOften[] = "\\/:.'\" ~%@=-?C1a\n<";
    for (int round = 0; round < 20000; ++round)
    {
        std::string text;
        for (unsigned n = rng() % 40; n > 0; --n) text += rng() % 4 ? kOften[rng() % (sizeof(kOften) - 1)] : static_cast<char>(rng());
        std::string const out = Redacted(text);
        bool const good = out.size() <= 303 && std::all_of(out.begin(), out.end(), [](char c) { return static_cast<unsigned char>(c) >= 0x20 && c != 0x7F; }) &&
                          out.find('\\') == std::string::npos && out.find('@') == std::string::npos;
        if (!good) std::printf("  '%s' is '%s'\n", text.c_str(), out.c_str());
        CHECK(good);
        if (!good) break;
    }
}

TEST(record_file)
{
    TempFolder folder;
    fs::path const deep = folder.path / fs::path(u8"\u00dcber \u5199\u771f") / "runs"; // made when it is needed
    std::string text;
    {
        RunRecord record(deep);
        record.Write(kTime, "before there is a file");
        CHECK(record.Wait(0) && !fs::exists(folder.path));
        record.Begin(kTime);
        record.Write(kTime, "one");
        record.Write(kTime + 1, "two\nlines \xC3\xA9");
        CHECK(record.Wait(10000)); // on the disk while the run goes on
        fs::directory_iterator it(deep);
        fs::path const file = it->path();
        CHECK(++it == fs::directory_iterator());
        std::string const name = file.filename().string();
        CHECK(name.size() == 30 && name.starts_with("run-20261225-202154-") && name.ends_with(".txt"));
        text = Read(file);
        CHECK(text == "2026-12-25 20:21:54  one\n2026-12-25 20:21:55  two lines \xC3\xA9\n");
        // It may be deleted meanwhile, and is not made again.
        CHECK(fs::remove(file));
        record.Write(kTime + 2, "three");
        CHECK(record.Wait(10000) && !fs::exists(file));
    }
    TempFolder other;
    {
        RunRecord record(other.path);
        record.Begin(0);
        for (int i = 0; i < 100; ++i) record.Write(int64_t{1} << 60, "x");
        record.Begin(kTime);
        record.Write(kTime, "y");
    } // and at the end
    std::vector<std::string> const names = other.Names();
    CHECK(names.size() == 2 && names[0].starts_with("run-19700101-000000-"));
    if (names.size() == 2) CHECK(Read(other.path / names[0]).size() == 100 * 23 && Read(other.path / names[1]) == "2026-12-25 20:21:54  y\n");
}

TEST(record_file_is_bounded)
{
    TempFolder folder;
    {
        RunRecord record(folder.path);
        record.Begin(kTime);
        for (int i = 0; i < 5000; ++i) record.Write(kTime, "line " + std::to_string(i) + std::string(80, '.'));
        for (int i = 0; i < 3; ++i) record.Write(kTime, "the end " + std::to_string(i), true);
        for (int i = 0; i < 100; ++i) record.Write(kTime, std::string(5000, 'x'), true);
        record.Write(kTime, "late");
        CHECK(record.Wait(10000));
        std::string const text = Read(folder.path / folder.Names().at(0));
        CHECK(text.size() > RunRecord::kBytes - 200 && text.size() <= RunRecord::kBytes + (8 << 10));
        size_t const full = text.find("This file is full");
        CHECK(full != std::string::npos && full > RunRecord::kBytes - 300 && text.find("This file is full", full + 1) == std::string::npos);
        CHECK(text.find("the end 0") > full && text.find("the end 2") != std::string::npos && text.find("late") == std::string::npos);
        // The next one has room again.
        record.Begin(kTime + 1);
        record.Write(kTime + 1, "new");
    }
    CHECK(Read(folder.path / folder.Names().at(1)) == "2026-12-25 20:21:55  new\n");
}

TEST(record_keeps_the_latest)
{
    TempFolder folder;
    // None of these is a record.
    std::vector<std::string> const others = {"run-20000101-000000-aaaaaa.txt.bak", "run-20000101-000000-AAAAAA.txt", "run-20000101-000000-aaaaag.txt", "run-2000010-0000000-aaaaaa.txt",
                                             "Run-20000101-000000-aaaaaa.tx", "notes.txt", "run-20000101-000000-aaaaaa.log"};
    for (std::string const& name : others) folder.Put(name.c_str());
    fs::create_directory(folder.path / "run-20000101-000000-bbbbbb.txt"); // a folder; Windows takes AAAAAA and aaaaaa for one
    for (int i = 0; i < 9; ++i) folder.Put(("run-2001010" + std::to_string(i + 1) + "-000000-aaaaaa.txt").c_str());
    folder.Put("run-29990101-000000-aaaaaa.txt"); // the clock was wrong once
    {
        RunRecord record(folder.path);
        for (int i = 0; i < 15; ++i)
        {
            record.Begin(kTime + i);
            record.Write(kTime + i, std::to_string(i));
        }
    }
    std::vector<std::string> names = folder.Names();
    for (std::string const& name : others) CHECK(std::erase(names, name) == 1);
    CHECK(std::erase(names, "run-20000101-000000-bbbbbb.txt") == 1);
    CHECK(names.size() == RunRecord::kFiles && names[0] == "run-20010106-000000-aaaaaa.txt" && names.back() == "run-29990101-000000-aaaaaa.txt");
    // A new one is never taken for an old one, whatever the clock says.
    {
        RunRecord record(folder.path);
        record.Begin(5);
        record.Write(5, "x");
    }
    names = folder.Names();
    CHECK(std::any_of(names.begin(), names.end(), [](std::string const& n) { return n.starts_with("run-19700101-000005-"); }));
    CHECK(std::count_if(names.begin(), names.end(), [](std::string const& n) { return n.size() == 30 && n.starts_with("run-2") && n.ends_with("a.txt"); }) >= 4);
}

// A folder that cannot be had, and no folder at all.
TEST(record_without_a_folder)
{
    {
        RunRecord none{fs::path()};
        none.Begin(kTime), none.Write(kTime, "x", true);
        CHECK(none.Wait(0));
    }
    TempFolder folder;
    folder.Put("file");
    RunRecord record(folder.path / "file" / "runs");
    record.Begin(kTime);
    for (int i = 0; i < 1000; ++i) record.Write(kTime, "x");
    CHECK(record.Wait(10000) && folder.Names().size() == 1);
}

TEST(record_mark_of_a_run)
{
    TempFolder folder;
    CHECK(!TakeOpenRun({}) && !TakeOpenRun(folder.path) && !fs::exists(folder.path));
    fs::path const mark = folder.path / "open-run.json";
    RunRecord record(folder.path);
    record.Mark({kTime, 0}); // no run
    CHECK(record.Wait(10000) && !fs::exists(folder.path));
    record.Begin(kTime);
    record.Mark({kTime, 0});
    record.Write(kTime, "one");
    CHECK(record.Wait(10000) && Read(mark) == "{\"time\": 1798230114, \"saved\": 0}\n");
    record.Write(kTime, "two");
    for (int i = 1; i <= 12; ++i) record.Mark({kTime, i});
    record.Write(kTime, "three");
    CHECK(record.Wait(10000) && Read(mark) == "{\"time\": 1798230114, \"saved\": 12}\n");
    record.Mark({kTime, {}});
    CHECK(record.Wait(10000) && Read(mark) == "{\"time\": 1798230114}\n");
    record.Unmark();
    CHECK(record.Wait(10000) && !fs::exists(mark));
    record.Unmark(); // it is gone already
    record.Mark({kTime, 3});
    CHECK(record.Wait(10000));
    std::vector<std::string> const names = folder.Names();
    CHECK(names.size() == 2 && Read(folder.path / names[1]).ends_with("one\n2026-12-25 20:21:54  two\n2026-12-25 20:21:54  three\n"));
    std::optional<OpenRun> const run = TakeOpenRun(folder.path);
    CHECK(run && run->since == kTime && run->saved == 3 && !fs::exists(mark) && !TakeOpenRun(folder.path));
}

TEST(record_mark_that_is_damaged)
{
    TempFolder folder;
    auto const take = [&](std::string const& text) {
        folder.Put("open-run.json", text);
        std::optional<OpenRun> const run = TakeOpenRun(folder.path);
        CHECK(run && folder.Names().empty()); // a run was cut off all the same, and it is told once
        return run.value_or(OpenRun{-1, -1});
    };
    for (std::string const& bad : std::vector<std::string>{"", "{\"time\": 179", "[]", "5", "null", "{}", "{\"saved\": 3}", "{\"time\": \"x\", \"saved\": 3}", "{\"time\": -5, \"saved\": 3}",
                                                           "{\"time\": 0, \"saved\": 3}", "{\"time\": 1e300, \"saved\": 3}", "{\"time\": 1.5}", std::string(100000, '['), std::string(50, '\0')})
    {
        OpenRun const run = take(bad);
        CHECK(run.since == 0 && !run.saved);
    }
    for (char const* some : {"{\"time\": 1798230114}", "{\"time\": 1798230114, \"saved\": -1}", "{\"time\": 1798230114, \"saved\": \"2\"}", "{\"time\": 1798230114, \"saved\": 1e99}"})
    {
        OpenRun const run = take(some);
        CHECK(run.since == kTime && !run.saved);
    }
    CHECK(take("{\"time\": 1798230114, \"saved\": 7, \"more\": {}}").saved == 7);
}

TEST(record_from_several_threads)
{
    TempFolder folder;
    {
        RunRecord record(folder.path);
        record.Begin(kTime);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
            threads.emplace_back([&] {
                for (int i = 0; i < 200; ++i) record.Write(kTime, "0123456789");
            });
        for (std::thread& t : threads) t.join();
    }
    CHECK(Read(folder.path / folder.Names().at(0)).size() == 800 * 32);
}
