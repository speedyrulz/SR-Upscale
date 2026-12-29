#include "MemoryCheck.h"

#include <windows.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace srup_app
{
    uint64_t FreeDeviceMemory(EngineApi const& api, int32_t device)
    {
        if (!api.srup_device_get_info) return 0;
        srup_device_info info{};
        info.size = sizeof(info);
        if (api.srup_device_get_info(device, &info) != SRUP_OK) return 0;
        LUID luid;
        static_assert(sizeof(luid) == sizeof(info.luid));
        std::memcpy(&luid, info.luid, sizeof(luid));
        IDXGIFactory4* factory = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) return 0;
        uint64_t free = 0;
        IDXGIAdapter3* adapter = nullptr;
        if (SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter))))
        {
            DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
            if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory)) && memory.Budget > memory.CurrentUsage)
                free = memory.Budget - memory.CurrentUsage;
            adapter->Release();
        }
        factory->Release();
        return free;
    }

    uint64_t AvailableHostMemory()
    {
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : 0;
    }

    namespace
    {
        std::atomic<uint64_t> g_beingFreed{0};
    }

    BeingFreed::BeingFreed(uint64_t bytes) : m_bytes(bytes) { g_beingFreed += bytes; }
    BeingFreed::~BeingFreed() { g_beingFreed -= m_bytes; }

    HostMemory ReadHostMemory()
    {
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) return {};
        HostMemory m{status.ullTotalPhys, std::min(status.ullAvailPhys, status.ullAvailPageFile)};
        m.free = std::min(m.total, m.free + g_beingFreed.load()); // read after the system's figure: what has gone meanwhile is missing, not counted twice
        wchar_t taken[32]{}; // for tests: MB of it that count as in use by other programs
        if (GetEnvironmentVariableW(L"SRUP_HOST_TAKEN", taken, DWORD(std::size(taken))))
            m.free -= std::min<uint64_t>(m.free, uint64_t(_wcstoui64(taken, nullptr, 10)) << 20);
        return m;
    }

    bool EstimateMemory(EngineApi const& api, srup_file_info const& transformer, srup_file_info const& vae, srup_int8_path int8,
                        srup_attention attention, srup_grid const* grid, srup_memory_estimate& out, srup_adapter_info const* adapter)
    {
        if (!api.srup_estimate_memory) return false;
        out = {};
        out.size = sizeof(out);
        if (adapter) return api.srup_estimate_adapter_memory(adapter, &transformer, &vae, int8, attention, grid, &out) == SRUP_OK;
        return api.srup_estimate_memory(&transformer, &vae, int8, attention, grid, &out) == SRUP_OK;
    }
}
