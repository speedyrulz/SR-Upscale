// Tests of the vast.ai client's Windows side (VastWin.cpp): the connection, against a small server on 127.0.0.1, and the
// key in the Credential Manager, under a name of its own.
#include <winsock2.h>
#include <ws2tcpip.h>

#include <windows.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "VastWin.h"
#include "test.h"

using namespace srup_app;
using State = VastReply::State;

namespace
{
    // Answers each connection with what `answer` makes of the request; an empty answer drops the line.
    class Server
    {
    public:
        explicit Server(std::function<std::string(std::string const&)> answer) : m_answer(std::move(answer))
        {
            WSADATA data;
            WSAStartup(MAKEWORD(2, 2), &data);
            m_listen = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            int size = sizeof(a);
            bind(m_listen, reinterpret_cast<sockaddr*>(&a), size);
            listen(m_listen, 8);
            getsockname(m_listen, reinterpret_cast<sockaddr*>(&a), &size);
            port = ntohs(a.sin_port);
            m_thread = std::thread([this] { Run(); });
        }
        ~Server()
        {
            closesocket(m_listen);
            m_thread.join();
            WSACleanup();
        }

        uint16_t port = 0;
        std::vector<std::string> requests; // read them after a call has returned
        std::atomic<int> count{0};

    private:
        void Run()
        {
            for (;;)
            {
                SOCKET const s = accept(m_listen, nullptr, nullptr);
                if (s == INVALID_SOCKET) return;
                std::string text;
                char buffer[4096];
                for (;;)
                {
                    size_t const head = text.find("\r\n\r\n");
                    if (head != std::string::npos)
                    {
                        size_t const at = text.find("Content-Length: ");
                        size_t const body = at < head ? size_t(std::stoul(text.substr(at + 16))) : 0;
                        if (text.size() >= head + 4 + body) break;
                    }
                    int const n = recv(s, buffer, sizeof(buffer), 0);
                    if (n <= 0) break;
                    text.append(buffer, size_t(n));
                }
                requests.push_back(text);
                std::string const reply = m_answer(text);
                ++count;
                for (size_t sent = 0; sent < reply.size();)
                {
                    int const n = send(s, reply.data() + sent, int(reply.size() - sent), 0);
                    if (n <= 0) break;
                    sent += size_t(n);
                }
                shutdown(s, SD_SEND);
                closesocket(s);
            }
        }

        std::function<std::string(std::string const&)> m_answer;
        SOCKET m_listen = INVALID_SOCKET;
        std::thread m_thread;
    };

    std::string Http(char const* status, std::string const& body, std::string const& headers = {})
    {
        return "HTTP/1.1 " + std::string(status) + "\r\n" + headers + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    }

    std::atomic<bool> const never{false};
    char const kKey[] = "test-key-0123456789";
}

TEST(vastwin_sends_the_request)
{
    Server server([](std::string const&) { return Http("200 OK", "{\"a\":1}"); });
    VastWinHttp http(std::string(" ") + kKey + "\r\n", {server.port});
    VastReply r = http.Call("PUT", "/api/v0/asks/5/?x=a%2Fb", "{\"b\":2}", never);
    CHECK(r.state == State::Answered && r.status == 200 && r.body == "{\"a\":1}" && r.error.empty());
    r = http.Call("GET", "/api/v0/instances/7/", {}, never);
    CHECK(r.state == State::Answered);
    CHECK(server.requests.size() == 2);
    if (server.requests.size() == 2)
    {
        std::string const &put = server.requests[0], &get = server.requests[1];
        CHECK(put.starts_with("PUT /api/v0/asks/5/?x=a%2Fb HTTP/1.1\r\n") && put.ends_with("\r\n\r\n{\"b\":2}"));
        CHECK(put.find(std::string("\r\nAuthorization: Bearer ") + kKey + "\r\n") != std::string::npos);
        CHECK(put.find("\r\nContent-Type: application/json\r\n") != std::string::npos);
        CHECK(get.starts_with("GET /api/v0/instances/7/ HTTP/1.1\r\n") && get.find("Content-Type") == std::string::npos);
    }
}

TEST(vastwin_returns_errors_and_follows_no_redirect)
{
    Server other([](std::string const&) { return Http("200 OK", "{}"); });
    std::string status = "302 Found", body;
    Server server([&](std::string const&) {
        return Http(status.c_str(), body, "Location: http://127.0.0.1:" + std::to_string(other.port) + "/x\r\n");
    });
    VastWinHttp http(kKey, {server.port});
    CHECK(http.Call("GET", "/", {}, never).status == 302);
    status = "307 Temporary Redirect";
    CHECK(http.Call("PUT", "/", "{}", never).status == 307);
    CHECK(other.count == 0);
    status = "401 Unauthorized";
    body = std::string("{\"msg\":\"no such key: ") + kKey + "\"}";
    VastReply const r = http.Call("DELETE", "/", "{}", never);
    CHECK(r.state == State::Answered && r.status == 401 && r.body == "{\"msg\":\"no such key: ***\"}");
    // A key that is in its own replacement.
    body = "a*b****";
    CHECK(VastWinHttp("*", {server.port}).Call("GET", "/", {}, never).body == "a***b************");
    CHECK(VastWinHttp("***", {server.port}).Call("GET", "/", {}, never).body == "a*b****");
}

TEST(vastwin_tells_not_sent_from_perhaps_received)
{
    uint16_t closed = 0;
    {
        Server server([](std::string const&) { return std::string(); });
        closed = server.port;
        VastWinHttp http(kKey, {server.port});
        VastReply const r = http.Call("PUT", "/", "{}", never); // read, then dropped
        CHECK(r.state == State::Unknown && r.status == 0 && !r.error.empty() && r.error.find(kKey) == std::string::npos);
        CHECK(server.count == 1); // and not sent again
    }
    VastReply r = VastWinHttp(kKey, {closed}).Call("PUT", "/", "{}", never);
    CHECK(r.state == State::NotSent && !r.error.empty());
    r = VastWinHttp("two\nlines", {closed}).Call("PUT", "/", "{}", never);
    CHECK(r.state == State::NotSent && !r.error.empty());

    // Cut in the middle of the body.
    Server cut([](std::string const&) { return std::string("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"success\":true"); });
    r = VastWinHttp(kKey, {cut.port}).Call("PUT", "/", "{}", never);
    CHECK(r.state == State::Unknown && r.body.empty());
}

TEST(vastwin_limits_the_reply)
{
    Server server([](std::string const& request) { return Http("200 OK", std::string(request.starts_with("GET /a") ? 100000 : 100001, 'x')); });
    VastWinHttp http(kKey, {server.port, 100000});
    CHECK(http.Call("GET", "/a", {}, never).body.size() == 100000);
    VastReply const r = http.Call("GET", "/b", {}, never);
    CHECK(r.state == State::Unknown && r.body.empty());
}

TEST(vastwin_stops_waiting)
{
    std::atomic<bool> got{false}, done{false};
    Server server([&](std::string const&) {
        got = true;
        for (int i = 0; i < 200 && !done; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return std::string();
    });
    std::atomic<bool> cancel{false};
    std::thread user([&] { // cancels once the server has the request, which it leaves unanswered for 10 s
        while (!got) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        cancel = true;
    });
    VastReply const r = VastWinHttp(kKey, {server.port}).Call("PUT", "/", "{}", cancel);
    CHECK(r.state == State::Unknown && server.count == 0); // it came back before the server had answered
    done = true;
    user.join();
    while (server.count == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(VastWinHttp(kKey, {server.port}).Call("PUT", "/", "{}", cancel).state == State::NotSent);

    // The second flag of a stop ends the wait too, and so does the time limit.
    got = done = cancel = false;
    std::atomic<bool> abandon{false};
    std::thread second([&] {
        while (!got) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        abandon = true;
    });
    CHECK(VastWinHttp(kKey, {server.port}).Call("PUT", "/", "{}", {&cancel, &abandon}).state == State::Unknown);
    done = true;
    second.join();
    Server silent([&](std::string const&) {
        for (int i = 0; i < 200 && !cancel; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return std::string();
    });
    VastReply const late = VastWinHttp(kKey, {silent.port, 0, 2000}).Call("PUT", "/", "{}", never);
    CHECK(late.state == State::Unknown && silent.count == 0);
    cancel = true;
}

// The notes on the users' disks hold these: another one for the same key would make every one of them of another key.
TEST(vastwin_mark_of_the_key)
{
    std::string const mark = VastWinHttp(kKey, {}).KeyMark();
    CHECK(mark == "5bce117dad7da97e");
    CHECK(VastWinHttp(std::string("  ") + kKey + "\r\n", {}).KeyMark() == mark);
    std::string const other = VastWinHttp(std::string(kKey) + "0", {}).KeyMark();
    CHECK(other.size() == 16 && other != mark && other.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(VastWinHttp("", {}).KeyMark().empty() && VastWinHttp("two\nlines", {}).KeyMark().empty());
}

TEST(vastwin_journal_has_one_owner)
{
    wchar_t temp[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    std::filesystem::path const folder = std::filesystem::path(temp) / (L"srup_vastwin_test_" + std::to_wstring(GetCurrentProcessId()));
    std::string label;
    {
        VastJournal journal(folder);
        CHECK(!journal.Open());
        CHECK(VastJournal(folder).Open().kind == VastError::Kind::InUse);
        label = journal.NewLabel();
        VastEntry e{label, 1, 2, 0.1, 3, 77, 3, true};
        CHECK(journal.Save(e));

        // Another program has the entry open: it is reported, and what it says survives.
        HANDLE const file = CreateFileW((folder / (label + ".json")).c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        CHECK(file != INVALID_HANDLE_VALUE);
        std::vector<VastEntry> entries;
        CHECK(journal.Entries(entries) && entries.size() == 1 && entries[0].unreadable && entries[0].label == label && journal.Damaged().empty());
        CloseHandle(file);
        CHECK(entries.empty() || !journal.Save(entries[0]));
        CHECK(journal.Entries(entries) && entries.size() == 1 && !entries[0].unreadable && entries[0].id == 77 && entries[0].seen);
    }
    CHECK(!VastJournal(folder).Open()); // released with its owner
    std::error_code ec;
    std::filesystem::remove_all(folder, ec);
}

TEST(vastwin_key_round_trip)
{
    wchar_t const target[] = L"SRUpscale/vast.ai unit test";
    std::string key = "old";
    uint32_t const error = SaveVastKey(std::string("  ") + kKey + "\n", target);
    if (error == ERROR_NO_SUCH_LOGON_SESSION)
    {
        std::printf("  skipped: this machine has no credential store\n");
        return;
    }
    CHECK(error == 0);
    CHECK(LoadVastKey(key, target) == VastKeyState::Found && key == kKey);
    CHECK(SaveVastKey("a b", target) == ERROR_INVALID_PARAMETER && LoadVastKey(key, target) == VastKeyState::Found && key == kKey);
    CHECK(SaveVastKey("other", target) == 0 && LoadVastKey(key, target) == VastKeyState::Found && key == "other");
    CHECK(DeleteVastKey(target) && DeleteVastKey(target));
    CHECK(LoadVastKey(key, target) == VastKeyState::None && key.empty());
}
