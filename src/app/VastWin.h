// The Windows side of the vast.ai client (Vast.h): the connection, on WinHTTP, and the account's key, in the Windows
// Credential Manager. The key is never written to a file, a log or an error.
#pragma once

#include "Vast.h"

namespace srup_app
{
    // Requests to https://console.vast.ai, each on a connection of its own.
    class VastWinHttp : public VastTransport
    {
    public:
        explicit VastWinHttp(std::string key);
        ~VastWinHttp() override;
        VastWinHttp(VastWinHttp const&) = delete;
        VastWinHttp& operator=(VastWinHttp const&) = delete;

        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) override;
        std::string KeyMark() const override { return m_mark; } // empty without a usable key: then no call is made either

        // For the tests only: plain HTTP to 127.0.0.1.
        struct Loopback
        {
            uint16_t port = 0;
            size_t replyLimit = 0;   // 0: the usual one
            uint32_t deadlineMs = 0; // 0: the usual one
        };
        VastWinHttp(std::string key, Loopback test);

    private:
        std::string m_key, m_mark;
        Loopback m_test;
        void* m_session = nullptr; // HINTERNET
    };

    enum class VastKeyState { Found, None, Failed };

    inline constexpr wchar_t kVastKeyTarget[] = L"SRUpscale/vast.ai"; // the credential's name; the tests use another one
    // The key as pasted, trimmed. Returns 0, or Windows' error (WinHttpErrorText has the text): ERROR_INVALID_PARAMETER when
    // it cannot be a key.
    uint32_t SaveVastKey(std::string key, wchar_t const* target = kVastKeyTarget);
    VastKeyState LoadVastKey(std::string& key, wchar_t const* target = kVastKeyTarget);
    bool DeleteVastKey(wchar_t const* target = kVastKeyTarget); // also true when there was none
}
