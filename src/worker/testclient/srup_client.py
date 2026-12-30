#!/usr/bin/env python3
"""A test client of srup-worker, written from src/worker/PROTOCOL.md alone. Library and command line.

    srup_client.py [options] PICTURE... [-- COMMAND ...]

COMMAND carries the protocol on its standard input and output; without one it is "WORKER connect --socket SOCKET"
(--worker, --socket). Over SSH:

    srup_client.py --scale 4 in.png -- ssh -p 1234 root@host /opt/srup/bin/srup-worker connect --socket /run/srup/worker.sock

It follows the protocol's rules for not wasting money on a rented machine, and where those end in "destroy the machine"
it stops with GiveUp, after fetching the results that are done. It does not destroy anything itself. Against a worker that
is not on a rented machine there is no watchdog: give --no-watchdog-needed.

Standard library only; Pillow, when installed, does WebP and JPEG and reads picture files (without it: PPM input, raw codecs).
"""
import argparse
import array
import collections
import hashlib
import io
import json
import math
import os
import queue
import struct
import subprocess
import sys
import threading
import time
import uuid
import zlib

try:
    from PIL import Image
except ImportError:
    Image = None

MAGIC = b"SRUPWK1\n"
MAX_HEADER = 1 << 20
MAX_DATA = 32 << 20
MAX_LOGIN_TEXT = 64 << 10
PART_SIDE = 2048

LOAD_DEFAULTS = {"model": "int8", "vae": "vae", "vae_precision": "fp16", "int8_path": "auto"}
PICTURE_DEFAULTS = {"scale": 2, "creativity": 4, "timestep": 0, "overlap": 0.25, "attention": "default",
                    "exact_input": False, "seed": 0, "tiling": "fitted", "tile_pipeline": False, "low_bits": 4,
                    "codec": "webp" if Image else "raw"}


class LinkLost(Exception):
    """The connection ended or stopped answering. Reconnecting may help."""


class ProtocolError(Exception):
    """The other side sent something the protocol does not allow."""


class RemoteError(Exception):
    def __init__(self, code, message):
        super().__init__("%s: %s" % (code, message))
        self.code = code


class GiveUp(RemoteError):
    """Nothing more is to be expected of this machine: it should be destroyed."""


# ---- frames and pixels ----

def encode_frame(header, data=b""):
    """A frame: `header` is a dict, or bytes used as they are."""
    head = header if isinstance(header, bytes) else json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<II", len(head), len(data)) + head + data


def part_rects(width, height):
    """(x, y, width, height) of each part, in index order. Assumes that parts start at multiples of 2048."""
    return [(x, y, min(PART_SIDE, width - x), min(PART_SIDE, height - y))
            for y in range(0, height, PART_SIDE) for x in range(0, width, PART_SIDE)]


def crop(rgb, width, rect):
    x, y, w, h = rect
    if w == width:
        return bytes(rgb[y * width * 3:(y + h) * width * 3])
    return b"".join(rgb[(row * width + x) * 3:(row * width + x + w) * 3] for row in range(y, y + h))


def paste(target, width, rect, data):
    x, y, w, h = rect
    for row in range(h):
        start = ((y + row) * width + x) * 3
        target[start:start + w * 3] = data[row * w * 3:(row + 1) * w * 3]


def webp_encode(rgb, width, height):
    if Image is None:
        raise RuntimeError("WebP needs Pillow")
    out = io.BytesIO()
    Image.frombytes("RGB", (width, height), bytes(rgb)).save(out, "WEBP", lossless=True, quality=50, method=1)
    return out.getvalue()


def picture_decode(codec, data, width, height):
    """The RGB pixels of a WebP or JPEG picture that must be width x height."""
    if Image is None:
        raise RuntimeError("%s needs Pillow" % codec)
    try:
        with Image.open(io.BytesIO(data), formats=[codec.upper()]) as picture:
            if picture.size != (width, height):
                raise ProtocolError("a %s part of %dx%d where %dx%d was expected" % ((codec,) + picture.size + (width, height)))
            return picture.convert("RGB").tobytes()
    except (OSError, SyntaxError, ValueError) as error:
        raise ProtocolError("a damaged %s part: %s" % (codec, error)) from None


_LOW_NIBBLE = bytes(b & 15 for b in range(256))
_HIGH_NIBBLE = bytes(b >> 4 for b in range(256))


def low_length(samples, low_bits):
    return (samples * low_bits + 7) // 8


def unpack_low(data, low_bits, samples):
    """One byte per sample from the packed low bits."""
    if low_bits == 8:
        return bytes(data)
    out = bytearray(2 * len(data))
    out[0::2] = data.translate(_LOW_NIBBLE)
    out[1::2] = data.translate(_HIGH_NIBBLE)
    return bytes(out[:samples])


# ---- one connection ----

class Link:
    """The protocol over a command's standard input and output. A thread writes and another reads, so that neither
    side of a large transfer can block the other."""

    def __init__(self, command, stderr=None, reading=True, magic=True):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, bufsize=0)
        self.last_progress = time.monotonic()  # bytes received, or bytes of a large frame taken
        self.last_bulk = 0.0  # the same for large frames that bring something new: pings and pongs do not count
        self.bytes_received = 0
        self.bytes_sent = 0
        self._in = queue.Queue()
        self._out = queue.Queue()
        self._pending = 0
        self._flushed = threading.Condition()
        self._failed = None
        self._writer = threading.Thread(target=self._write, daemon=True)
        self._writer.start()
        self._reader = None
        if magic:
            self.send_raw(MAGIC)
        if reading:
            self.start_reading()

    def start_reading(self):
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def send(self, header, data=b"", new=True):
        """`new` is False for data that was sent before."""
        self.send_raw(encode_frame(header, data), new)

    def send_raw(self, data, new=True):
        with self._flushed:
            self._pending += 1
        self._out.put((data, new))

    def flush(self, timeout):
        """True when everything sent has been written within `timeout` seconds."""
        with self._flushed:
            return self._flushed.wait_for(lambda: not self._pending, timeout) and self._failed is None

    def _write(self):
        while True:
            item = self._out.get()
            if item is None:
                return
            data, new = item
            try:
                view = memoryview(data)
                while view:
                    n = self.proc.stdin.write(view[:65536])
                    view = view[n:]
                    self.bytes_sent += n
                    if len(data) > 65536:
                        self.last_progress = time.monotonic()
                        if new:
                            self.last_bulk = self.last_progress
            except (OSError, ValueError) as error:
                self._failed = self._failed or LinkLost("cannot write: %s" % error)
                self._in.put(self._failed)
            with self._flushed:
                self._pending -= 1
                self._flushed.notify_all()

    def _chunk(self, most):
        data = os.read(self.proc.stdout.fileno(), most)
        if not data:
            raise LinkLost("the connection ended")
        self.bytes_received += len(data)
        self.last_progress = time.monotonic()
        return data

    def _read(self):
        try:
            buffer = bytearray()
            while True:  # skip a login message
                buffer += self._chunk(4096)
                at = buffer.find(MAGIC)
                if at > MAX_LOGIN_TEXT or (at < 0 and len(buffer) >= MAX_LOGIN_TEXT + len(MAGIC)):
                    raise ProtocolError("no %r within the first 64 KiB" % MAGIC)
                if at >= 0:
                    del buffer[:at + len(MAGIC)]
                    break

            def exactly(n, bulk=False):
                while len(buffer) < n:
                    buffer.extend(self._chunk(1 << 20))
                    if bulk:
                        self.last_bulk = self.last_progress
                out = bytes(buffer[:n])
                del buffer[:n]
                return out

            while True:
                head_length, data_length = struct.unpack("<II", exactly(8))
                if not 2 <= head_length <= MAX_HEADER or data_length > MAX_DATA:
                    raise ProtocolError("frame lengths %d and %d" % (head_length, data_length))
                try:
                    header = json.loads(exactly(head_length).decode("utf-8"))
                except ValueError as error:
                    raise ProtocolError("a header that is not UTF-8 JSON: %s" % error) from None
                if not isinstance(header, dict) or not isinstance(header.get("type"), str):
                    raise ProtocolError("a header without a type: %r" % (header,))
                # only parts carry data, and only those asked for or not had yet are sent
                self._in.put((header, exactly(data_length, data_length > 65536)))
        except (LinkLost, ProtocolError) as error:
            self._failed = self._failed or error
            self._in.put(error)
        except (OSError, ValueError) as error:
            self._failed = self._failed or LinkLost(str(error))
            self._in.put(self._failed)

    def recv(self, timeout):
        """The next (header, data). TimeoutError when none came; LinkLost or ProtocolError when none will."""
        try:
            item = self._in.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        if isinstance(item, Exception):
            self._in.put(item)  # and every later call fails the same way
            raise item
        return item

    def close(self):
        """Ends the command; what was not yet written is lost."""
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self._out.put(None)
        self._writer.join(5)
        if self._reader:
            self._reader.join(5)
        for stream in (self.proc.stdin, self.proc.stdout):
            stream.close()


# ---- pictures ----

class Picture:
    def __init__(self, rgb, width, height, settings=None, picture_id=None, input_codec="raw", name=None):
        assert len(rgb) == width * height * 3
        self.rgb, self.width, self.height = bytes(rgb), width, height
        self.settings = dict(PICTURE_DEFAULTS, **(settings or {}))
        self.id = picture_id or uuid.uuid4().hex
        self.input_codec = input_codec
        self.name = name or self.id
        self._hash = hashlib.sha256(self.rgb).hexdigest()

    def header(self):
        return dict(self.settings, type="picture", id=self.id, width=self.width, height=self.height, sha256=self._hash)

    def part(self, index):
        rect = part_rects(self.width, self.height)[index]
        data = crop(self.rgb, self.width, rect)
        if self.input_codec == "webp":
            data = webp_encode(data, rect[2], rect[3])
        header = {"type": "picture_part", "id": self.id, "index": index, "codec": self.input_codec,
                  "sha256": hashlib.sha256(data).hexdigest()}
        return header, data


class Result:
    def __init__(self, width, height, low_bits, hi, low, meta):
        self.width, self.height, self.low_bits = width, height, low_bits
        self.hi = hi  # width * height * 3 bytes: the engine's 8-bit result
        self.low = low  # as many bytes, each below 2 ** low_bits; None for low_bits 0
        self.meta = meta  # the fields of `result`
        self.timings = {}

    def rgb16_be(self):
        """(hi + (lo + 0.5) / 2^L) / 255 as big-endian 16-bit samples."""
        if not self.low_bits:
            raise ValueError("an 8-bit result")
        scale = 1 << self.low_bits
        table = array.array("H", bytes(2 * 65536))
        for hi in range(256):
            for low in range(scale):
                table[hi << 8 | low] = min(65535, int((hi + (low + 0.5) / scale) / 255 * 65535 + 0.5))
        pairs = bytearray(2 * len(self.hi))
        pairs[0::2], pairs[1::2] = self.hi, self.low
        index = array.array("H", bytes(pairs))
        if sys.byteorder == "little":
            index.byteswap()
        out = array.array("H", map(table.__getitem__, index))
        if sys.byteorder == "little":
            out.byteswap()
        return out.tobytes()


_RANK = {"receiving": 1, "queued": 2, "running": 3, "done": 4, "failed": 4}


class _Job:
    def __init__(self, picture):
        self.picture = picture
        self.times = {"announced": time.monotonic()}
        self.up = 0
        self.attempts = collections.Counter()
        self.awaiting = False  # `picture` was sent: its parts wait for the `state` reply
        self.state = None  # the last `state` of the worker that holds it
        self.mark = (0, 0)  # the furthest it has come: (rank of the state, tiles done)
        self.sent = set()  # input parts sent at least once
        self.meta = None
        self.parts = {}

    def forget(self):
        """The worker does not hold it (any more): nothing it said counts."""
        self.awaiting, self.state, self.meta, self.parts = False, None, None, {}


class Client:
    """Sends pictures and collects their results, reconnecting as often as it takes."""

    def __init__(self, command, load=None, app="srup-testclient/1", reconnect_seconds=300, silence_seconds=60,
                 ping_seconds=5, no_progress_seconds=600, require_watchdog=True, stderr=None, log=None):
        self.command = list(command)
        self.load_settings = dict(LOAD_DEFAULTS, **(load or {}))
        self.app = app
        self.reconnect_seconds = reconnect_seconds
        self.silence_seconds = silence_seconds
        self.ping_seconds = ping_seconds
        self.no_progress_seconds = no_progress_seconds
        self.require_watchdog = require_watchdog
        self.stderr = stderr
        self.log = log or (lambda text: None)
        self.link = None
        self.welcome = None
        self.connections = 0
        self.bytes_sent = 0
        self.bytes_received = 0
        self._ping = 0
        self._last_ping = 0.0
        self._lost_at = None
        self._bulk_at = 0.0  # the latest new bulk data of links already closed

    # -- connection --

    def _send(self, header, data=b"", new=True):
        self.link.send(header, data, new)

    def connect(self):
        """Connects and says hello; returns `welcome`."""
        self.link = Link(self.command, stderr=self.stderr)
        self.connections += 1
        self._send({"type": "hello", "protocol": 1, "app": self.app})
        try:
            header, _ = self.link.recv(30)
        except TimeoutError:
            raise LinkLost("no answer to hello") from None
        if header["type"] == "error":
            raise RemoteError(header.get("code"), header.get("message"))
        if header["type"] != "welcome" or header.get("protocol") != 1:
            raise ProtocolError("expected welcome, got %r" % header)
        self.welcome = header
        return header

    def close(self):
        if self.link:
            self.bytes_sent += self.link.bytes_sent
            self.bytes_received += self.link.bytes_received
            self._bulk_at = max(self._bulk_at, self.link.last_bulk)
            self.link.close()
            self.link = None

    # -- work --

    def process(self, pictures, on_result):
        """Runs `pictures`. on_result(picture, result) must store the result: it is acknowledged when that returns.
        Returns {picture id: (code, message)} of those that failed. When it raises GiveUp, RemoteError, ProtocolError or
        LinkLost, it has first stored what was done, as far as the worker still answered."""
        self._waiting = collections.deque(pictures)
        self._active = {}
        self.stored = set()
        self._failed = {}
        self._on_result = on_result
        self._capacity = None  # lower than the worker's limit once it has refused a picture
        self._boot = None
        self._loading = {}  # (stage, file) -> the largest `done` seen
        self._was_loaded = False
        self._progress()
        self._bulk_at = 0.0
        try:
            while self._waiting or self._active:
                try:
                    if self.link is None:
                        self._resume()
                    self._announce_more()
                    try:
                        header, data = self.link.recv(0.2)
                    except TimeoutError:
                        pass
                    else:
                        self._handle(header, data)
                    self._keep_alive()
                    self._check_progress()
                    if time.monotonic() - self.link.last_progress > self.silence_seconds:
                        raise LinkLost("silent for %d s" % self.silence_seconds)
                except LinkLost as error:
                    self.log("connection lost: %s" % error)
                    self.close()
                    self._lost_at = self._lost_at or time.monotonic()
                    if time.monotonic() - self._lost_at > self.reconnect_seconds:
                        raise
                    self._check_progress()
                    time.sleep(0.2)
        except (RemoteError, ProtocolError, LinkLost) as error:
            self.log("giving up: %s" % error)
            self._salvage()
            raise
        self._confirm()
        return self._failed

    def _keep_alive(self):
        now = time.monotonic()
        if now - self._last_ping >= self.ping_seconds:
            self._ping += 1
            self._send({"type": "ping", "n": self._ping})
            self._last_ping = now

    def _progress(self):
        self._progress_at = time.monotonic()

    def _check_progress(self):
        """A `pong` is not progress: only a new state, tile, part or `loading` figure is."""
        last = max(self._progress_at, self._bulk_at, self.link.last_bulk if self.link else 0.0)
        if (self._waiting or self._active) and time.monotonic() - last > self.no_progress_seconds:
            raise GiveUp("no_progress", "nothing has advanced for %g s" % self.no_progress_seconds)

    def _salvage(self):
        """Before giving up: the results that are done are still in the worker. Fetches and stores those."""
        self.close()
        if not self._active:
            return
        try:
            welcome = self.connect()
            held = {s["id"]: s for s in welcome["pictures"]}
            wanted = []
            for job in list(self._active.values()):
                state = held.get(job.picture.id)
                if not state or state["state"] != "done":
                    continue
                if welcome.get("boot") != self._boot:
                    job.parts = {}
                job.meta = state
                wanted.append(job.picture.id)
                self._fetch(job)
            since = time.monotonic()  # pongs and other pictures' states do not put this off
            while any(picture_id in self._active for picture_id in wanted):
                self._keep_alive()
                if time.monotonic() - max(since, self.link.last_bulk) > self.silence_seconds:
                    raise LinkLost("the results do not come")
                try:
                    header, data = self.link.recv(0.2)
                except TimeoutError:
                    continue
                job = self._active.get(header.get("id"))
                if header["type"] == "error" and header.get("id") in wanted:
                    wanted.remove(header["id"])
                elif header["type"] == "result_part" and job and job.picture.id in wanted:
                    had = len(job.parts)
                    self._part(job, header, data)
                    if len(job.parts) > had:
                        since = time.monotonic()
            self._confirm()
        except (LinkLost, ProtocolError, RemoteError) as error:
            self.log("could not fetch the results that are done: %s" % error)

    def _confirm(self):
        """Waits until the worker has read what was sent: the last `ack` must not be lost when the command ends."""
        if self.link is None:
            return
        try:
            self._ping += 1
            self._send({"type": "ping", "n": self._ping})
            end = time.monotonic() + 15
            while time.monotonic() < end:
                header, _ = self.link.recv(max(0.1, end - time.monotonic()))
                if header["type"] == "pong" and header.get("n") == self._ping:
                    return
        except (TimeoutError, LinkLost):
            self.log("the worker did not confirm the last acknowledgement")

    def _resume(self):
        """A new connection: compares what the worker holds with what is wanted."""
        welcome = self.connect()
        self._lost_at = None
        if self.require_watchdog and welcome.get("watchdog") != "ok":
            raise GiveUp("watchdog", "the machine's watchdog is %r, not 'ok'" % welcome.get("watchdog"))
        boot = welcome.get("boot")
        restarted = self._boot is not None and boot != self._boot
        self._boot = boot
        held = {s["id"]: s for s in welcome["pictures"]}
        # Before `load`: what is not ours counts against the limits, and would keep our pictures waiting.
        ours = set(self._active) | {p.id for p in self._waiting}
        for picture_id in held:
            if picture_id in self.stored:  # the ack was lost
                self._send({"type": "ack", "id": picture_id})
            elif picture_id not in ours:
                self._send({"type": "cancel", "id": picture_id})
        self._send(dict(self.load_settings, type="load"))  # the same settings again are answered at once
        if restarted:
            self._restarted()
        for job in list(self._active.values()):
            state = held.get(job.picture.id)
            job.awaiting = False
            if state is None:  # never arrived, or the worker restarted
                job.forget()
                self._announce(job)
                continue
            self._note_state(job, state)
            if state["state"] == "receiving":
                self._send_parts(job, state["missing"])
            elif state["state"] == "done":
                job.meta = state
                self._fetch(job)
            elif state["state"] == "failed":
                self._failed_state(job, state)

    def _restarted(self):
        """The worker has started again. A picture it was running may be why: it gets two attempts."""
        jobs = list(self._active.values())
        # the one that ran; if that was not heard, the first that could have
        suspects = [j for j in jobs if j.state == "running"] or [j for j in jobs if j.state == "queued"][:1] or \
            [j for j in jobs if len(j.sent) == len(part_rects(j.picture.width, j.picture.height))][:1]
        for job in jobs:
            if job.state == "done" and not job.attempts["lost"]:  # its result is gone: computing it again is progress
                job.attempts["lost"] += 1
                job.mark = (0, 0)
            job.forget()
        for job in suspects:
            job.attempts["restart"] += 1
            job.mark = (0, 0)  # its second attempt is progress again; bounded by the count above
            if job.attempts["restart"] >= 2:
                self._fail(job, "worker_restarted", "the worker ended twice while running it")

    def _announce_more(self):
        capacity = max(1, self.welcome["limits"]["pictures"])
        if self._capacity is not None:
            capacity = min(capacity, self._capacity)
        while self._waiting and len(self._active) < capacity:
            job = _Job(self._waiting.popleft())
            self._active[job.picture.id] = job
            self._announce(job)

    def _announce(self, job):
        """Sends `picture`. The parts follow its `state` reply, so that no late refusal is taken for a new attempt's."""
        job.awaiting = True
        self._send(job.picture.header())

    def _send_parts(self, job, indices):
        for index in indices:
            header, data = job.picture.part(index)
            job.up += len(data)
            self._send(header, data, index not in job.sent)
            job.sent.add(index)

    def _fetch(self, job):
        """A `done` picture: asks for the result parts that are lacking."""
        lacking = [i for i in range(job.meta["parts"]) if i not in job.parts]
        if lacking:
            self._send({"type": "get", "id": job.picture.id, "parts": lacking})
        else:
            self._finish(job)

    def _fail(self, job, code, message):
        self.log("%s failed: %s: %s" % (job.picture.name, code, message))
        self._failed[job.picture.id] = (code, message)
        del self._active[job.picture.id]
        self._send({"type": "cancel", "id": job.picture.id})  # so that it does not count against the limit

    def _failed_state(self, job, state):
        if state.get("code") == "device_lost":
            raise GiveUp("device_lost", state.get("message"))
        self._fail(job, state.get("code"), state.get("message"))

    def _retry(self, job, what):
        job.attempts[what] += 1
        if job.attempts[what] > 3:
            self._fail(job, what, "still wrong after three tries")
            return False
        return True

    def _note_state(self, job, header):
        job.state = header["state"]
        if job.state != "receiving":
            job.times.setdefault("uploaded", time.monotonic())
        if job.state == "running":
            job.times.setdefault("running", time.monotonic())
        mark = (_RANK.get(job.state, 0), header.get("tiles_done") or 0)
        if mark > job.mark:
            job.mark = mark
            self._progress()

    def _handle(self, header, data):
        kind = header["type"]
        job = self._active.get(header.get("id"))
        if kind == "loading":
            key, done = (header.get("stage"), header.get("file")), header.get("done")
            if key not in self._loading or done > self._loading[key]:
                self._loading[key] = done
                self._progress()
            self.log("loading: %s %s %s/%s" % (key + (done, header.get("total"))))
        elif kind == "loaded":
            if not self._was_loaded:  # every new connection is told again
                self._was_loaded = True
                self._progress()
            self.log("model ready")
        elif kind == "error":
            self._error(job, header)
        elif job is None:
            return
        elif kind == "state":
            self._note_state(job, header)
            if header["state"] == "failed":
                self._failed_state(job, header)
            elif job.awaiting:  # the reply to `picture`
                job.awaiting = False
                if header["state"] == "receiving":
                    self._send_parts(job, header["missing"])
                elif header["state"] == "done":
                    job.meta = header
                    self._fetch(job)
            elif header["state"] == "done":
                job.meta = header
        elif kind == "result":
            job.meta = header
            job.times.setdefault("result", time.monotonic())
        elif kind == "result_part":
            self._part(job, header, data)

    def _error(self, job, header):
        code, message = header.get("code"), header.get("message")
        if code == "device_lost":
            raise GiveUp(code, message)
        if header.get("id") is None:
            if code == "unknown_type":
                self.log("the worker: %s: %s" % (code, message))
                return
            raise RemoteError(code, message)
        if job is None:
            return
        if code == "bad_part":
            if self._retry(job, code):
                index = header.get("index")
                if index in job.sent:
                    self._send_parts(job, [index])
                else:  # not said which: the reply to `picture` lists what is missing
                    self._announce(job)
        elif code == "bad_picture":
            if self._retry(job, code):
                self._announce(job)
        elif code == "limit":
            del self._active[job.picture.id]
            self._waiting.appendleft(job.picture)
            if not self._active:  # nothing of ours can end and make room
                raise GiveUp(code, "the worker refuses a picture while it holds none of ours: %s" % message)
            self._capacity = len(self._active)
        elif code == "unknown_id":
            if self._retry(job, code):
                job.forget()
                self._announce(job)
        else:
            self._fail(job, code, message)

    def _part(self, job, header, data):
        picture = job.picture
        scale, low_bits = picture.settings["scale"], picture.settings["low_bits"]
        width, height = picture.width * scale, picture.height * scale
        if job.meta is None:
            raise ProtocolError("a result part before its result")
        rects = part_rects(width, height)
        said = (job.meta["width"], job.meta["height"], job.meta["parts"], job.meta["low_bits"])
        if said != (width, height, len(rects), low_bits):
            raise ProtocolError("a result of %r for a picture of %dx%d" % (said, picture.width, picture.height))
        index = header["index"]
        if not 0 <= index < len(rects):
            raise ProtocolError("result part %d of %d" % (index, len(rects)))
        rect = rects[index]
        samples = rect[2] * rect[3] * 3
        try:
            if hashlib.sha256(data).hexdigest() != header["sha256"]:
                raise ProtocolError("hash")
            hi_bytes = header["hi_bytes"]
            if not 0 <= hi_bytes <= len(data) or len(data) - hi_bytes != low_length(samples, low_bits):
                raise ProtocolError("size")
            hi = data[:hi_bytes]
            if header["codec"] == "webp" or header["codec"] == "jpeg" == picture.settings["codec"]:
                hi = picture_decode(header["codec"], hi, rect[2], rect[3])
            elif header["codec"] != "raw" or len(hi) != samples:
                raise ProtocolError("codec or size")
        except ProtocolError as error:
            self.log("%s: bad result part %d (%s)" % (picture.name, index, error))
            if self._retry(job, "bad result part"):
                self._send({"type": "get", "id": picture.id, "parts": [index]})
            return
        low = unpack_low(data[hi_bytes:], low_bits, samples) if low_bits else None
        if index not in job.parts:
            self._progress()
        job.parts[index] = (hi, low, len(data))
        if len(job.parts) == len(rects):
            self._finish(job)

    def _finish(self, job):
        picture = job.picture
        low_bits = picture.settings["low_bits"]
        width, height = job.meta["width"], job.meta["height"]
        hi = bytearray(width * height * 3)
        low = bytearray(width * height * 3) if low_bits else None
        for index, rect in enumerate(part_rects(width, height)):
            paste(hi, width, rect, job.parts[index][0])
            if low_bits:
                paste(low, width, rect, job.parts[index][1])
        result = Result(width, height, low_bits, bytes(hi), bytes(low) if low_bits else None, job.meta)
        now = time.monotonic()
        t = job.times
        down = sum(p[2] for p in job.parts.values())
        uploaded = t.get("uploaded", t["announced"])
        result.timings = {"upload_s": uploaded - t["announced"], "upload_bytes": job.up,
                          "total_s": now - t["announced"], "gpu_s": job.meta.get("seconds"),
                          "download_s": now - t.get("result", now), "download_bytes": down}
        self._on_result(picture, result)
        self.stored.add(picture.id)
        del self._active[picture.id]
        self._send({"type": "ack", "id": picture.id})
        self._progress()  # storing took our time, not the worker's


# ---- files ----

def read_picture(path):
    """(rgb, width, height) of a picture file: any Pillow reads, or a binary PPM without it."""
    if Image is not None:
        with Image.open(path) as picture:
            rgb = picture.convert("RGB")
            return rgb.tobytes(), rgb.width, rgb.height
    with open(path, "rb") as f:
        data = f.read()
    fields, at = [], 0
    while len(fields) < 4 and at < len(data):
        if data[at:at + 1] == b"#":
            at = data.index(b"\n", at)
        elif data[at:at + 1].isspace():
            at += 1
        else:
            end = at
            while end < len(data) and not data[end:end + 1].isspace():
                end += 1
            fields.append(data[at:end])
            at = end
    if len(fields) != 4 or fields[0] != b"P6" or fields[3] != b"255":
        raise ValueError("%s: without Pillow only 8-bit binary PPM files are read" % path)
    width, height = int(fields[1]), int(fields[2])
    rgb = data[at + 1:at + 1 + width * height * 3]
    if len(rgb) != width * height * 3:
        raise ValueError("%s: cut short" % path)
    return rgb, width, height


def write_png(path, width, height, samples, bits):
    """An RGB PNG; 16-bit samples are big-endian."""
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    stride = width * 3 * bits // 8
    rows = b"".join(b"\0" + samples[y * stride:(y + 1) * stride] for y in range(height))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bits, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    command = None
    if "--" in argv:
        at = argv.index("--")
        argv, command = argv[:at], argv[at + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pictures", nargs="+")
    p.add_argument("--worker", default=os.environ.get("SRUP_WORKER", "srup-worker"))
    p.add_argument("--socket", default="/run/srup/worker.sock")
    p.add_argument("-o", "--out", default=".", help="folder for the results (NAME.x<scale>.png)")
    p.add_argument("--model", choices=["int8", "flash-int8", "bf16"], default=LOAD_DEFAULTS["model"])
    p.add_argument("--vae", choices=["vae", "taef1"], default=LOAD_DEFAULTS["vae"])
    p.add_argument("--vae-precision", choices=["fp16", "bf16"], default=LOAD_DEFAULTS["vae_precision"])
    p.add_argument("--int8-path", choices=["auto", "fused", "dequant"], default=LOAD_DEFAULTS["int8_path"])
    p.add_argument("--scale", type=int, default=PICTURE_DEFAULTS["scale"])
    p.add_argument("--creativity", type=int, default=PICTURE_DEFAULTS["creativity"])
    p.add_argument("--timestep", type=float, default=PICTURE_DEFAULTS["timestep"])
    p.add_argument("--overlap", type=float, default=PICTURE_DEFAULTS["overlap"])
    p.add_argument("--attention", choices=["default", "flash2", "mea", "int8"], default="default")
    p.add_argument("--exact-input", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiling", choices=["area", "fitted", "grid1024", "whole"], default="fitted")
    p.add_argument("--tile-pipeline", action="store_true")
    p.add_argument("--low-bits", type=int, choices=[0, 4, 8], default=PICTURE_DEFAULTS["low_bits"])
    p.add_argument("--codec", choices=["raw", "webp", "jpeg"], default=PICTURE_DEFAULTS["codec"], help="of the results")
    p.add_argument("--quality", type=int, default=98, help="1 to 100, with --codec jpeg, which needs --low-bits 0")
    p.add_argument("--input-codec", choices=["raw", "webp"], default=PICTURE_DEFAULTS["codec"])
    p.add_argument("--png-bits", type=int, choices=[8, 16], help="default: 16 unless --low-bits 0")
    p.add_argument("--reconnect-seconds", type=float, default=300)
    p.add_argument("--no-progress-seconds", type=float, default=600, help="give up when nothing advances for this long")
    p.add_argument("--no-watchdog-needed", action="store_true", help="for a worker that is not on a rented machine")
    a = p.parse_args(argv)

    settings = {k: getattr(a, k) for k in PICTURE_DEFAULTS}
    if a.codec == "jpeg":
        settings["quality"] = a.quality
        if a.low_bits:
            p.error("--codec jpeg needs --low-bits 0")
    png_bits = a.png_bits or (16 if a.low_bits else 8)
    if png_bits == 16 and not a.low_bits:
        p.error("--png-bits 16 needs --low-bits 4 or 8")
    os.makedirs(a.out, exist_ok=True)
    pictures, outputs = [], {}
    for path in a.pictures:
        rgb, width, height = read_picture(path)
        picture = Picture(rgb, width, height, settings, input_codec=a.input_codec, name=path)
        base = os.path.join(a.out, "%s.x%d" % (os.path.splitext(os.path.basename(path))[0], a.scale))
        output, n = base + ".png", 1
        while output in outputs.values() or os.path.exists(output):
            n += 1
            output = "%s.%d.png" % (base, n)
        outputs[picture.id] = output
        pictures.append(picture)

    def say(text):
        print(text, file=sys.stderr, flush=True)

    def store(picture, result):
        write_png(outputs[picture.id], result.width, result.height,
                  result.hi if png_bits == 8 else result.rgb16_be(), png_bits)
        t = result.timings
        say("%s -> %s %dx%d: total %.2f s, worker %s s; up %.2f MB in %.2f s (%.1f MB/s), "
            "down %.2f MB in %.2f s (%.1f MB/s)" %
            (picture.name, outputs[picture.id], result.width, result.height, t["total_s"], t["gpu_s"],
             t["upload_bytes"] / 1e6, t["upload_s"], t["upload_bytes"] / 1e6 / max(t["upload_s"], 1e-3),
             t["download_bytes"] / 1e6, t["download_s"], t["download_bytes"] / 1e6 / max(t["download_s"], 1e-3)))

    client = Client(command or [a.worker, "connect", "--socket", a.socket],
                    load={k: getattr(a, k) for k in LOAD_DEFAULTS}, reconnect_seconds=a.reconnect_seconds,
                    no_progress_seconds=a.no_progress_seconds, require_watchdog=not a.no_watchdog_needed, log=say)
    started = time.monotonic()
    try:
        failed = client.process(pictures, store)
    except (LinkLost, ProtocolError, RemoteError) as error:
        say("stopped: %s. %d of %d pictures were stored. DESTROY THE MACHINE and check that it is gone." %
            (error, len(client.stored), len(pictures)))
        return 2
    finally:
        client.close()
    took = time.monotonic() - started
    say("%d of %d pictures in %.1f s, %d connection(s); %.2f MB sent, %.2f MB received (%.1f MB/s overall)" %
        (len(pictures) - len(failed), len(pictures), took, client.connections, client.bytes_sent / 1e6,
         client.bytes_received / 1e6, (client.bytes_sent + client.bytes_received) / 1e6 / max(took, 1e-3)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
