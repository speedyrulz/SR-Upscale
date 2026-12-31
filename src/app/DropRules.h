// What may be dropped on the main window, and how. Plain C++ and Win32.
#pragma once

#include <windows.h>

#include <cstdint>

namespace srup_app
{
    // How files that are dragged here are taken, of what the program they come from allows (DataPackageOperation: 1 copy, 2 move, 4 link): as a copy,
    // or as a link where it allows links and no copies, for they are only read. Never a move: that program may delete its files after one. It allows
    // nothing else: Windows refuses the copy.
    inline constexpr uint32_t DropAs(uint32_t allowed) { return (allowed & 5) == 4 ? 4u : 1u; }

    // Started as administrator while the user's other programs are not: Windows lets none of them drop anything here. With User Account Control
    // switched off all programs run alike, and dropping works.
    inline bool RunsAboveOthers()
    {
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
        TOKEN_ELEVATION_TYPE type = TokenElevationTypeDefault;
        DWORD size = 0;
        bool const known = GetTokenInformation(token, TokenElevationType, &type, sizeof(type), &size);
        CloseHandle(token);
        return known && type == TokenElevationTypeFull;
    }
}
