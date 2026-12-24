# The image of the rented machine: srup-worker, its start script and the watchdog. No models, pictures or passwords.
# Build from the repository root, with the submodules checked out:
#   docker build -f src/worker/container/Dockerfile -t srup-worker .

# A check of Dockerfile.dockerignore that needs no CUDA (CI: docker build --target context-check): the worker's own
# configure and build find in the context all that they read. No other stage uses it.
FROM ubuntu:24.04 AS context-check
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S src/worker -B /tmp/build -G Ninja -DSRUP_WORKER_TESTS=OFF && ninja -C /tmp/build

# CUDA 12.8 is the project's minimum, which accepts more hosts than the release toolkit.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
# nvcc needs several GB of memory for each CUTLASS and FlashAttention kernel: lower this on a small machine.
ARG BUILD_JOBS=3
# The tests stay off: they read files that are not in the context.
RUN cmake --preset linux -DSRUP_WORKER_TESTS=OFF \
    && cmake --build build/linux --target srup-worker --parallel "$BUILD_JOBS" \
    && binary="$(find build/linux -type f -name srup-worker -perm -u+x)" \
    && test "$(printf '%s\n' "$binary" | grep -c .)" -eq 1 \
    && install -D -m 0755 "$binary" /out/srup-worker

# The CUDA runtime is linked into the program; the driver is mounted by the host.
FROM ubuntu:24.04
LABEL org.opencontainers.image.source="https://github.com/speedyrulz/SR-Upscale" \
      org.opencontainers.image.description="SR Upscale worker for a rented GPU" \
      org.opencontainers.image.licenses="MIT"
# The host keys ssh-keygen made while installing are removed: in a public image every machine would share them.
# srup-start makes new ones on a machine that has none.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*
# What NVIDIA's own images set: without "compute" the host's driver does not mount the CUDA library.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN install -d -m 0755 /opt/srup /opt/srup/bin /opt/srup/share /opt/srup/models /run/sshd
COPY --from=build --chmod=0755 /out/srup-worker /opt/srup/bin/srup-worker
COPY --chmod=0755 src/worker/container/srup-start src/worker/container/srup-watchdog /opt/srup/bin/
COPY --chmod=0644 LICENSE THIRD_PARTY_NOTICES.md /opt/srup/share/
# Fails the build when a library the program needs is not in this image.
RUN /opt/srup/bin/srup-worker --version
# With vast.ai's SSH launch modes this is replaced: run "/opt/srup/bin/srup-start" as the onstart command there.
# This command is for tests only: it gives no SSH access, as nothing installs a key that may log in.
CMD ["/opt/srup/bin/srup-start", "--foreground"]
