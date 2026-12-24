// `srup-worker serve`: the Unix socket and its clients. And `srup-worker connect`, the other end.
#pragma once

#include <string>

#include "worker.h"

namespace srup {

class Server {
public:
    // Opens the socket. Throws std::runtime_error when that is not possible or not safe.
    Server(std::string socket_path, std::string contact_file, Backend& backend, const WorkerLimits& limits);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    void run();   // until stop
    void stop();  // any thread, also a signal handler

private:
    void read_frames(Connection& c);

    const std::string path_, contact_;
    int listener_ = -1, wake_[2] = {-1, -1};
    uint64_t inode_ = 0;  // of the socket file, which is removed only if it is still ours
    Worker worker_;
};

// Passes bytes between standard input and output and the socket until either side ends. The program's exit code.
int connect_stdio(const std::string& socket_path);

}  // namespace srup
