// The thread that composes the viewer's "after" side (Compose.h: SerialWorker).
#include "test.h"

#include "Compose.h"

#include <chrono>
#include <future>
#include <new>

using namespace srup_app;

// A part there was no memory for is left out: the program and the parts after it go on.
TEST(compositor_survives_a_failed_part)
{
    SerialWorker worker;
    worker.Post([] { throw std::bad_alloc(); });
    std::promise<void> next;
    worker.Post([&] { next.set_value(); });
    CHECK(next.get_future().wait_for(std::chrono::seconds(30)) == std::future_status::ready);
}
