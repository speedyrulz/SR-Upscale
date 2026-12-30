// operator new and delete of the app: large blocks come from Windows directly. The heap gives them back to Windows under its one lock, some milliseconds for a
// picture, and while the threads that compose do so the window's own thread waits for every small block it needs: up to 70 ms were seen.
//
// A block of its own begins at a multiple of 64 KB, and no other pointer from here does: that is how delete knows it.

#include <cstdint>
#include <cstdlib>
#include <new>

#include <windows.h>

namespace
{
    constexpr size_t kLarge = size_t(256) << 10;
    constexpr uintptr_t kStart = (uintptr_t(64) << 10) - 1;

    void* Block(size_t bytes) noexcept
    {
        if (bytes >= kLarge) return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        void* const p = std::malloc(bytes ? bytes : 1);
        if (!p || (uintptr_t(p) & kStart)) return p;
        void* const other = Block(bytes); // (while this one is held it cannot be the same place)
        std::free(p);
        return other;
    }

    void Free(void* p) noexcept
    {
        if (!p) return;
        if (uintptr_t(p) & kStart) std::free(p);
        else VirtualFree(p, 0, MEM_RELEASE);
    }
}

void* operator new(size_t bytes)
{
    for (;;)
    {
        if (void* const p = Block(bytes)) return p;
        std::new_handler const handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}

void* operator new(size_t bytes, std::nothrow_t const&) noexcept
{
    try
    {
        return operator new(bytes);
    }
    catch (std::bad_alloc const&)
    {
        return nullptr;
    }
}

void* operator new[](size_t bytes) { return operator new(bytes); }
void* operator new[](size_t bytes, std::nothrow_t const& none) noexcept { return operator new(bytes, none); }
void operator delete(void* p) noexcept { Free(p); }
void operator delete(void* p, size_t) noexcept { Free(p); }
void operator delete(void* p, std::nothrow_t const&) noexcept { Free(p); }
void operator delete[](void* p) noexcept { Free(p); }
void operator delete[](void* p, size_t) noexcept { Free(p); }
void operator delete[](void* p, std::nothrow_t const&) noexcept { Free(p); }
