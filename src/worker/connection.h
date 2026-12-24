// One client connection: the socket, its reader thread and its writer thread with the frames still to send.
#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "encode.h"
#include "wire_frame.h"

namespace srup {

class Connection {
public:
    explicit Connection(int fd) : fd_(fd) {}  // takes over the socket
    ~Connection();
    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;

    // Starts the writer, which sends the greeting, and the reader, which runs on_frames until it returns.
    void start(std::function<void()> on_frames);
    // Bytes from the client; 0 when the connection has ended.
    size_t receive(uint8_t* buf, size_t size);

    // These never wait for the client. A client that lets too many small frames pile up is disconnected.
    void send(const wire::Json& header);
    void send_progress(const wire::Json& header);  // left out when the client is slow to read
    void send_part(std::string id, int index, std::shared_ptr<const Result> result);  // once while it waits
    void drop_parts(const std::string& id);

    void finish();  // closes once the small frames are sent
    void close();   // now: also ends a send or receive in progress
    void join();    // after close

private:
    struct Part {
        std::string id;
        int index;
        std::shared_ptr<const Result> result;
    };
    void write_loop();
    bool write_all(const void* data, size_t bytes);
    void push(const wire::Json& header, size_t limit, bool fatal);

    const int fd_;
    std::thread reader_, writer_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> small_;  // whole frames; sent before the parts
    std::deque<Part> parts_;
    bool finishing_ = false, closed_ = false;
};

}  // namespace srup
