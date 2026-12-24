#include "server.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace srup {

namespace {

[[noreturn]] void refuse(const std::string& what, int err = 0) {
    throw std::runtime_error(err ? what + ": " + std::strerror(err) : what);
}

sockaddr_un address(const std::string& path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (path.empty() || path.size() >= sizeof a.sun_path) refuse("the socket's path is empty or too long");
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    return a;
}

int new_socket() {
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) refuse("socket", errno);
    return fd;
}

bool try_connect(int fd, const sockaddr_un& a) {
    return ::connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof a) == 0;
}

// The folder of the socket: made if it is missing; it must be ours and closed to everyone else.
void check_folder(const std::string& socket_path) {
    std::filesystem::path dir = std::filesystem::path(socket_path).parent_path();
    if (dir.empty()) dir = ".";
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) refuse("cannot make " + dir.string(), errno);
    struct stat st {};
    if (::stat(dir.c_str(), &st) != 0) refuse(dir.string(), errno);
    if (!S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 077) != 0)
        refuse("the socket's folder " + dir.string() + " must belong to this user and be closed to others (chmod 700)");
}

// Removes the socket of a worker that is gone (we hold the lock). Anything else at the path stays, and is an error.
void remove_stale(const std::string& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) {
        if (errno == ENOENT) return;
        refuse(path, errno);
    }
    if (!S_ISSOCK(st.st_mode)) refuse(path + " exists and is not a socket");
    if (::unlink(path.c_str()) != 0) refuse("cannot remove the old " + path, errno);
}

void touch(const std::string& path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NONBLOCK, 0644);
    if (fd < 0) return;
    ::futimens(fd, nullptr);
    ::close(fd);
}

}  // namespace

Server::Server(std::string socket_path, std::string contact_file, Backend& backend, const WorkerLimits& limits,
               std::string watchdog_file)
    : path_(std::move(socket_path)),
      contact_(std::move(contact_file)),
      worker_(backend, limits, std::move(watchdog_file)) {
    const sockaddr_un a = address(path_);
    check_folder(path_);
    lock_.emplace(path_ + ".lock");
    if (const int err = lock_->try_lock(); err == EWOULDBLOCK) refuse("a worker is already running on " + path_);
    else if (err != 0) refuse("cannot lock " + path_ + ".lock", err);
    remove_stale(path_);
    try {
        listener_ = new_socket();
        const mode_t mask = ::umask(0177);  // the socket is 0600 from the start
        const int bound = ::bind(listener_, reinterpret_cast<const sockaddr*>(&a), sizeof a);
        const int err = errno;
        ::umask(mask);
        if (bound != 0) refuse("cannot open " + path_, err);
        struct stat st {};
        if (::lstat(path_.c_str(), &st) == 0) inode_ = st.st_ino;
        if (::listen(listener_, 4) != 0) refuse("listen", errno);
        if (::pipe2(wake_, O_CLOEXEC | O_NONBLOCK) != 0) refuse("pipe", errno);
    } catch (...) {
        if (listener_ >= 0) ::close(listener_);
        if (inode_) ::unlink(path_.c_str());
        throw;
    }
}

Server::~Server() {
    struct stat st {};
    if (::lstat(path_.c_str(), &st) == 0 && st.st_ino == inode_) ::unlink(path_.c_str());
    ::close(listener_);
    ::close(wake_[0]);
    ::close(wake_[1]);
}

void Server::stop() {
    const int err = errno;
    [[maybe_unused]] const ssize_t n = ::write(wake_[1], "x", 1);
    errno = err;
}

void Server::run() {
    std::shared_ptr<Connection> current;
    const auto end_current = [&] {
        if (!current) return;
        current->close();
        current->join();  // the reader finishes the frame it is on; nothing it does waits for a client or the GPU
        current.reset();
    };
    for (;;) {
        pollfd p[2] = {{listener_, POLLIN, 0}, {wake_[0], POLLIN, 0}};
        if (::poll(p, 2, -1) < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (p[1].revents) break;
        const int fd = ::accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0) {
            if (errno == EMFILE || errno == ENFILE || errno == ENOMEM) ::usleep(100000);
            continue;
        }
        const auto next = std::make_shared<Connection>(fd);
        worker_.attach(next);
        end_current();
        current = next;
        current->start([this, c = current.get()] { read_frames(*c); });
    }
    if (current) worker_.detach(*current);
    end_current();
}

void Server::read_frames(Connection& c) {
    wire::FrameReader reader;
    std::vector<uint8_t> buf(256 * 1024);
    try {
        while (const size_t n = c.receive(buf.data(), buf.size())) {
            std::span<const uint8_t> in(buf.data(), n);
            for (;;) {
                const auto status = reader.feed(in);
                if (status == wire::FrameReader::Status::More) break;
                bool go_on = false;
                if (status == wire::FrameReader::Status::Frame) {
                    if (!contact_.empty() && !worker_.stalled()) touch(contact_);
                    wire::Frame f = std::move(reader.frame());
                    go_on = worker_.handle(c, f);
                } else {
                    wire::Json e = wire::Json::object();
                    e.set("type", "error"), e.set("code", "protocol"), e.set("message", reader.error());
                    c.send(e);
                }
                if (!go_on) {
                    worker_.detach(c);
                    c.finish();
                    return;
                }
            }
        }
    } catch (const std::exception& e) {  // out of memory
        std::fprintf(stderr, "srup-worker: connection ended: %s\n", e.what());
    }
    worker_.detach(c);
    c.close();
}

/* ---- connect ---- */

namespace {

// Bytes on their way from one descriptor to another.
struct Pipe {
    int from, to;
    std::vector<char> buf = std::vector<char>(256 * 1024);
    size_t begin = 0, end = 0;
    bool eof = false, broken = false;

    bool pending() const { return end > begin && !broken; }
    void read_some() {
        const ssize_t n = ::read(from, buf.data(), buf.size());
        if (n > 0) begin = 0, end = static_cast<size_t>(n);
        else if (n == 0 || (errno != EAGAIN && errno != EINTR)) eof = true;
    }
    void write_some() {
        const ssize_t n = ::write(to, buf.data() + begin, end - begin);
        if (n > 0) begin += static_cast<size_t>(n);
        else if (n < 0 && errno != EAGAIN && errno != EINTR) broken = true;
    }
};

// Non-blocking while it lives: the descriptor may be shared with a terminal.
class NonBlocking {
public:
    explicit NonBlocking(int fd) : fd_(fd), flags_(::fcntl(fd, F_GETFL)) { ::fcntl(fd, F_SETFL, flags_ | O_NONBLOCK); }
    ~NonBlocking() { ::fcntl(fd_, F_SETFL, flags_); }

private:
    int fd_, flags_;
};

}  // namespace

int connect_stdio(const std::string& socket_path) {
    const sockaddr_un a = address(socket_path);
    int fd = -1;
    for (int tries = 0;; ++tries) {
        fd = new_socket();
        if (try_connect(fd, a)) break;
        const int err = errno;
        ::close(fd);
        if ((err != ENOENT && err != ECONNREFUSED) || tries == 300) refuse("cannot connect to " + socket_path, err);
        ::usleep(100000);
    }
    const NonBlocking in(0), out(1);
    ::fcntl(fd, F_SETFL, O_NONBLOCK);
    Pipe up{0, fd}, down{fd, 1};
    // Once one side has ended, what is under way gets ten seconds to arrive.
    using Clock = std::chrono::steady_clock;
    std::optional<Clock::time_point> deadline;
    int left_ms = -1;
    bool up_closed = false;
    for (;;) {
        if (down.broken || (down.eof && !down.pending())) break;
        if (up.eof && !up.pending() && !up_closed) {
            ::shutdown(fd, SHUT_WR);
            up_closed = true;
        }
        if (up.eof || down.eof) {
            if (!deadline) deadline = Clock::now() + std::chrono::seconds(10);
            left_ms = static_cast<int>(std::chrono::ceil<std::chrono::milliseconds>(*deadline - Clock::now()).count());
            if (left_ms <= 0) break;
        }
        pollfd p[4] = {{-1, POLLIN, 0}, {-1, POLLOUT, 0}, {-1, POLLIN, 0}, {-1, POLLOUT, 0}};
        if (up.pending()) p[1].fd = up.to;
        else if (!up.eof && !up.broken) p[0].fd = up.from;
        if (down.pending()) p[3].fd = down.to;
        else if (!down.eof) p[2].fd = down.from;
        if (::poll(p, 4, left_ms) < 0 && errno != EINTR) break;
        if (p[0].revents) up.read_some();
        if (p[1].revents) up.write_some();
        if (p[2].revents) down.read_some();
        if (p[3].revents) down.write_some();
    }
    ::close(fd);
    return 0;
}

}  // namespace srup
