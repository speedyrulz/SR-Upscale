#include "connection.h"

#include <algorithm>
#include <cerrno>

#include <sys/socket.h>
#include <unistd.h>

namespace srup {

Connection::~Connection() {
    close();
    join();
    ::close(fd_);
}

void Connection::start(std::function<void()> on_frames) {
    writer_ = std::thread([this] { write_loop(); });
    reader_ = std::thread(std::move(on_frames));
}

size_t Connection::receive(uint8_t* buf, size_t size) {
    for (;;) {
        const ssize_t n = ::recv(fd_, buf, size, 0);
        if (n >= 0) return static_cast<size_t>(n);
        if (errno != EINTR) return 0;
    }
}

void Connection::push(const wire::Json& header, size_t limit, bool fatal) {
    bool full = false;
    {
        std::lock_guard lk(m_);
        if (closed_ || finishing_) return;
        full = small_.size() >= limit;
        if (!full) small_.push_back(wire::frame_head(header));
    }
    if (!full) cv_.notify_one();
    else if (fatal) close();
}

void Connection::send(const wire::Json& header) { push(header, 2000, true); }
void Connection::send_progress(const wire::Json& header) { push(header, 100, false); }

void Connection::send_part(std::string id, int index, std::shared_ptr<const Result> result) {
    {
        std::lock_guard lk(m_);
        if (closed_ || finishing_) return;
        for (const Part& p : parts_)
            if (p.index == index && p.id == id) return;
        parts_.push_back({std::move(id), index, std::move(result)});
    }
    cv_.notify_one();
}

void Connection::drop_parts(const std::string& id) {
    std::lock_guard lk(m_);
    std::erase_if(parts_, [&](const Part& p) { return p.id == id; });
}

void Connection::finish() {
    {
        std::lock_guard lk(m_);
        finishing_ = true;
        parts_.clear();
    }
    cv_.notify_one();
}

void Connection::close() {
    {
        std::lock_guard lk(m_);
        if (closed_) return;
        closed_ = true;
        small_.clear();
        parts_.clear();
    }
    ::shutdown(fd_, SHUT_RDWR);
    cv_.notify_one();
}

void Connection::join() {
    if (reader_.joinable()) reader_.join();
    if (writer_.joinable()) writer_.join();
}

bool Connection::write_all(const void* data, size_t bytes) {
    const char* p = static_cast<const char*>(data);
    while (bytes > 0) {
        const ssize_t n = ::send(fd_, p, std::min<size_t>(bytes, 1 << 20), MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n, bytes -= static_cast<size_t>(n);
    }
    return true;
}

void Connection::write_loop() {
    bool ok = write_all(wire::kGreeting.data(), wire::kGreeting.size());
    std::unique_lock lk(m_);
    while (ok) {
        cv_.wait(lk, [&] { return closed_ || finishing_ || !small_.empty() || !parts_.empty(); });
        if (closed_ || (small_.empty() && parts_.empty())) break;
        if (!small_.empty()) {
            const std::string frame = std::move(small_.front());
            small_.pop_front();
            lk.unlock();
            ok = write_all(frame.data(), frame.size());
        } else {
            const Part part = std::move(parts_.front());
            parts_.pop_front();
            lk.unlock();
            const ResultPart& r = part.result->parts[static_cast<size_t>(part.index)];
            wire::Json h = wire::Json::object();
            h.set("type", "result_part"), h.set("id", part.id), h.set("index", part.index);
            h.set("codec", wire::codec_name(r.codec)), h.set("hi_bytes", static_cast<uint64_t>(r.hi_bytes));
            h.set("sha256", r.sha256);
            const std::string head = wire::frame_head(h, r.data.size());
            ok = write_all(head.data(), head.size()) && write_all(r.data.data(), r.data.size());
        }
        lk.lock();
    }
    lk.unlock();
    close();
}

}  // namespace srup
