#!/usr/bin/env python3
"""A stand-in for "srup-worker serve --fake" and "connect", to check the tests and the client without the real program.

It is one reading of PROTOCOL.md, not a reference: that the tests pass against it shows that they can pass, no more.

The --stub-* options are faults for test_client.py, about a picture id (ID):
  --stub-restart-on ID[:N]     when ID starts to run, the worker "starts again" (new boot, nothing kept); N times only
  --stub-hang-on ID            ID runs and never gets a tile done
  --stub-device-lost-on ID     when ID starts to run, every unfinished picture fails with device_lost
  --stub-cut-on ID             when ID starts to run, the first time: the connection is cut and the watchdog file says
                               failing
  --stub-silent ID             the result of ID is not sent when it is done: only `get` gives it
  --stub-reject-part ID:INDEX  the first time, that input part is refused as bad_part
  --stub-enforce-pictures N    refuse more than N pictures, while `welcome` states --max-pictures
  --stub-state-delay-ms N      the reply to `picture` is this late
  --stub-log FILE              what was received, and when the replies to `picture` left

    SRUP_WORKER=src/worker/testclient/stub_worker.py python3 src/worker/testclient/test_protocol.py
"""
import argparse
import collections
import hashlib
import io
import json
import math
import os
import re
import socket
import struct
import sys
import threading
import time
import uuid

try:
    from PIL import Image
except ImportError:
    Image = None

MAGIC = b"SRUPWK1\n"


class Bad(Exception):
    """A protocol error."""


class Refuse(Exception):
    def __init__(self, code, picture=None):
        super().__init__(code)
        self.code, self.picture = code, picture


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def tables(low_bits):
    hi, low = bytearray(256), bytearray(256)
    for byte in range(256):
        f = min(max(f32(f32((byte + 0.25) / 255) * 255), 0.0), 255.0)
        hi[byte] = math.floor(f)
        if low_bits:
            low[byte] = min(math.floor((f - hi[byte]) * (1 << low_bits)), (1 << low_bits) - 1)
    return bytes(hi), bytes(low)


def rects(width, height):
    return [(x, y, min(2048, width - x), min(2048, height - y))
            for y in range(0, height, 2048) for x in range(0, width, 2048)]


def crop(rgb, width, rect):
    x, y, w, h = rect
    return b"".join(rgb[(r * width + x) * 3:(r * width + x + w) * 3] for r in range(y, y + h))


def enlarge(rgb, width, height, scale):
    rows = []
    for y in range(height):
        source = rgb[y * width * 3:(y + 1) * width * 3]
        row = bytearray(width * scale * 3)
        for k in range(scale):
            for c in range(3):
                row[k * 3 + c::scale * 3] = source[c::3]
        rows.append(bytes(row) * scale)
    return b"".join(rows)


class Session:
    def __init__(self, server, conn):
        self.server, self.conn = server, conn
        self.control, self.bulk = collections.deque(), collections.deque()
        self.ready = threading.Condition()
        self.open = True

    def send(self, header, data=b"", bulk=False):
        head = json.dumps(header).encode()
        with self.ready:
            (self.bulk if bulk else self.control).append(struct.pack("<II", len(head), len(data)) + head + data)
            self.ready.notify()

    def write(self):
        try:
            self.conn.sendall(MAGIC)
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.control or self.bulk or not self.open)
                    if self.control:
                        frame = self.control.popleft()
                    elif self.bulk and self.open:
                        frame = self.bulk.popleft()
                    else:
                        break
                self.conn.sendall(frame)
        except OSError:
            pass
        self.drop()

    def finish(self):
        """Closes once the control messages are out."""
        with self.ready:
            self.open = False
            self.bulk.clear()
            self.ready.notify()

    def drop(self):
        self.open = False
        try:
            self.conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


FIELDS = {
    "hello": {"protocol": int, "app": str},
    "load": {"model": str, "vae": str, "vae_precision": str, "int8_path": str},
    "picture": {"id": str, "width": int, "height": int, "sha256": str, "scale": int, "creativity": int,
                "timestep": (int, float), "overlap": (int, float), "attention": str, "exact_input": bool, "seed": int,
                "tiling": str, "tile_pipeline": bool, "low_bits": int, "codec": str},
    "picture_part": {"id": str, "index": int, "codec": str, "sha256": str},
    "get": {"id": str, "parts": list},
    "ack": {"id": str},
    "cancel": {},
    "ping": {"n": int},
}

RANGES = {
    "scale": lambda v: v in (1, 2, 4), "creativity": lambda v: 0 <= v <= 8, "timestep": lambda v: 0 <= v <= 1_000_000,
    "overlap": lambda v: 0 < v < 1, "attention": lambda v: v in ("default", "flash2", "mea", "int8"),
    "tiling": lambda v: v in ("area", "fitted", "grid1024", "whole"), "low_bits": lambda v: v in (0, 4, 8),
    "codec": lambda v: v in ("raw", "webp"), "width": lambda v: v >= 1, "height": lambda v: v >= 1,
    "sha256": lambda v: re.fullmatch("[0-9a-f]{64}", v),
}


def checked(header):
    kind = header.get("type")
    for name, types in FIELDS.get(kind, {}).items():
        if name not in header or not isinstance(header[name], types) or (types != bool and type(header[name]) is bool):
            raise Bad("field " + name)
    if kind == "get" and not all(type(i) is int for i in header["parts"]):
        raise Bad("parts")
    if kind == "cancel" and "id" in header and not isinstance(header["id"], str):
        raise Bad("id")
    return kind


class Server:
    def __init__(self, args):
        self.args = args
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.pictures = {}
        self.queue = collections.deque()
        self.session = None
        self.load_settings = None
        self.boot = uuid.uuid4().hex
        self.restarts = 0
        self.rejected = False
        self.cut = False

    def log(self, *words):
        if self.args.stub_log:
            with open(self.args.stub_log, "a") as f:
                f.write(" ".join(str(w) for w in words) + "\n")

    def watchdog(self):
        path = self.args.watchdog_file
        try:
            if time.time() - os.stat(path).st_mtime > 60:
                return None
            with open(path, "rb") as f:
                word = f.read(64).strip().decode("ascii", "replace")
        except (OSError, TypeError):
            return None
        return word if word in ("ok", "no_key", "failing") else None

    def limits(self):
        return {"pictures": self.args.max_pictures, "pixels_in": 40_000_000, "pixels_out": 160_000_000,
                "result_bytes": self.args.max_result_bytes}

    def tell(self, header, data=b"", bulk=False):
        if self.session:
            self.session.send(header, data, bulk)

    def state(self, picture):
        out = {"type": "state", "id": picture["id"], "state": picture["state"], "tiles_done": picture["tiles_done"],
               "tiles": picture["tiles"]}
        if picture["state"] == "receiving":
            count = len(rects(picture["header"]["width"], picture["header"]["height"]))
            out["missing"] = [i for i in range(count) if i not in picture["parts"]]
        if picture["state"] == "failed":
            out.update(code=picture["code"], message=picture["code"])
        if picture["state"] == "done":
            out.update({k: v for k, v in picture["result"].items() if k not in ("type", "id")})
        return out

    def loaded(self):
        return dict(self.load_settings, type="loaded", binding={"model": "fake"}) if self.load_settings else None

    def handle(self, session, header, data):
        kind = checked(header)
        picture = self.pictures.get(header.get("id"))
        self.log("recv", kind, header.get("id", "-"), header.get("index", "-"))
        if kind == "hello":
            if header["protocol"] != 1:
                session.send({"type": "error", "code": "version", "message": "version 1 only"})
                session.finish()
                return
            held = [self.state(p) for p in self.pictures.values()]
            loaded = self.loaded()
            if loaded:
                del loaded["type"]
            session.send({"type": "welcome", "protocol": 1, "worker": "0.0.0-stub", "api": 2, "gpu": None,
                          "boot": self.boot, "watchdog": self.watchdog(),
                          "limits": self.limits(), "loaded": loaded, "pictures": held})
        elif kind == "ping":
            session.send({"type": "pong", "n": header["n"]})
        elif kind == "load":
            settings = {k: header[k] for k in FIELDS["load"]}
            allowed = {"model": ("int8", "flash-int8", "bf16"), "vae": ("vae", "taef1"),
                       "vae_precision": ("fp16", "bf16"), "int8_path": ("auto", "fused", "dequant")}
            if any(settings[k] not in allowed[k] for k in allowed):
                raise Refuse("invalid")
            busy = any(p["state"] in ("queued", "running") for p in self.pictures.values())
            if busy and settings != self.load_settings:
                raise Refuse("busy")
            self.load_settings = settings
            session.send(self.loaded())
            self.changed.notify_all()
        elif kind == "picture":
            self.new_picture(session, header, picture)
        elif kind == "picture_part":
            self.part(session, header, data, picture)
        elif kind == "get":
            if not picture:
                raise Refuse("unknown_id", header["id"])
            if picture["state"] != "done" or not all(0 <= i < len(picture["out"]) for i in header["parts"]):
                raise Refuse("invalid", header["id"])
            for i in header["parts"]:
                session.send(*picture["out"][i], bulk=True)
        elif kind in ("ack", "cancel"):  # an `ack` of an unfinished picture forgets it too
            for name in [header["id"]] if "id" in header else list(self.pictures):
                if name in self.pictures:
                    self.pictures.pop(name)["cancelled"] = True
                    if name in self.queue:
                        self.queue.remove(name)
            self.changed.notify_all()
        else:
            session.send({"type": "error", "code": "unknown_type", "message": str(kind)})

    def new_picture(self, session, header, picture):
        name = header["id"]
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", name):
            raise Refuse("invalid", name)
        fields = {k: header[k] for k in FIELDS["picture"]}
        if picture:
            if picture["header"] != fields:
                raise Refuse("id_in_use", name)
            self.reply(session, picture)
            return
        if not all(check(header[k]) for k, check in RANGES.items()):
            raise Refuse("invalid", name)
        pixels = header["width"] * header["height"]
        if max(header["width"], header["height"]) > 65536:
            raise Refuse("too_large", name)
        if pixels > self.limits()["pixels_in"] or pixels * header["scale"] ** 2 > self.limits()["pixels_out"]:
            raise Refuse("too_large", name)
        if not self.load_settings:
            raise Refuse("not_loaded", name)
        enforced = self.args.stub_enforce_pictures
        if len(self.pictures) >= (self.args.max_pictures if enforced is None else enforced):
            raise Refuse("limit", name)
        w, h = header["width"] * header["scale"], header["height"] * header["scale"]
        picture = {"id": name, "header": fields, "state": "receiving", "parts": {}, "tiles_done": 0,
                   "tiles": math.ceil(w / 1024) * math.ceil(h / 1024), "cancelled": False}
        self.pictures[name] = picture
        self.reply(session, picture)

    def reply(self, session, picture):
        """The `state` that answers `picture`."""
        message = self.state(picture)

        def send():
            self.log("sent", "state", picture["id"])
            session.send(message)

        if self.args.stub_state_delay_ms:
            threading.Timer(self.args.stub_state_delay_ms / 1000, send).start()
        else:
            send()

    def part(self, session, header, data, picture):
        name, index = header["id"], header["index"]
        if not picture:
            raise Refuse("unknown_id", name)
        if picture["state"] != "receiving" or index in picture["parts"]:
            return
        fields = picture["header"]
        all_rects = rects(fields["width"], fields["height"])
        if not 0 <= index < len(all_rects):
            raise Refuse("invalid", name)
        _, _, w, h = all_rects[index]
        if self.args.stub_reject_part == "%s:%d" % (name, index) and not self.rejected:
            self.rejected = True
            raise Refuse("bad_part", name)
        if hashlib.sha256(data).hexdigest() != header["sha256"]:
            raise Refuse("bad_part", name)
        if header["codec"] == "webp":
            try:
                with Image.open(io.BytesIO(data), formats=["WEBP"]) as image:
                    if image.size != (w, h):
                        raise Refuse("bad_part", name)
                    data = image.convert("RGB").tobytes()
            except (OSError, SyntaxError, ValueError, AttributeError):
                raise Refuse("bad_part", name) from None
        elif header["codec"] != "raw":
            raise Refuse("bad_part", name)
        if len(data) != w * h * 3:
            raise Refuse("bad_part", name)
        picture["parts"][index] = data
        if len(picture["parts"]) < len(all_rects):
            return
        rgb = bytearray(fields["width"] * fields["height"] * 3)
        for i, (x, y, w, h) in enumerate(all_rects):
            for row in range(h):
                at = ((y + row) * fields["width"] + x) * 3
                rgb[at:at + w * 3] = picture["parts"][i][row * w * 3:(row + 1) * w * 3]
        if hashlib.sha256(rgb).hexdigest() != fields["sha256"]:
            picture["parts"] = {}
            session.send({"type": "error", "code": "bad_picture", "message": "hash", "id": name})
        else:
            picture["parts"], picture["rgb"], picture["state"] = {}, bytes(rgb), "queued"
            self.queue.append(name)
            self.changed.notify_all()
        session.send(self.state(picture))

    def held_bytes(self):
        return sum(p.get("bytes", 0) for p in self.pictures.values() if p["state"] == "done")

    def compute(self):
        while True:
            with self.lock:
                self.changed.wait_for(lambda: self.queue and self.held_bytes() < self.args.max_result_bytes)
                picture = self.pictures[self.queue.popleft()]
                picture["state"] = "running"
                self.tell(self.state(picture))
                if self.fault(picture):
                    continue
            if picture["id"] == self.args.stub_hang_on:
                while not picture["cancelled"]:
                    time.sleep(0.02)
                continue
            started = time.monotonic()
            for tile in range(picture["tiles"]):
                end = time.monotonic() + self.args.fake_tile_ms / 1000
                while time.monotonic() < end and not picture["cancelled"]:
                    time.sleep(0.02)
                with self.lock:
                    if picture["cancelled"]:
                        break
                    picture["tiles_done"] = tile + 1
                    self.tell(self.state(picture))
            if not picture["cancelled"]:
                self.encode(picture, time.monotonic() - started)

    def fault(self, picture):
        """The faults that happen when a picture starts to run; True when it is not to be computed."""
        name, args = picture["id"], self.args
        restart, _, times = (args.stub_restart_on or "").partition(":")
        if name == restart and (not times or self.restarts < int(times)):
            self.restarts += 1
            time.sleep(0.2)  # let the `state` out
            for other in self.pictures.values():
                other["cancelled"] = True
            self.pictures, self.queue, self.load_settings = {}, collections.deque(), None
            self.boot = uuid.uuid4().hex
            self.session.drop()
            return True
        if name == args.stub_device_lost_on:
            for other in self.pictures.values():
                if other["state"] != "done":
                    other["state"] = "failed"
                    other["code"] = "device_lost"
                    self.tell(self.state(other))
            self.queue.clear()
            self.load_settings = None
            return True
        if name == args.stub_cut_on and not self.cut:
            self.cut = True
            with open(args.watchdog_file, "w") as f:
                f.write("failing\n")
            time.sleep(0.2)
            self.session.drop()
        return False

    def encode(self, picture, seconds):
        fields = picture["header"]
        scale, low_bits = fields["scale"], fields["low_bits"]
        width, height = fields["width"] * scale, fields["height"] * scale
        big = enlarge(picture.pop("rgb"), fields["width"], fields["height"], scale)
        hi_table, low_table = tables(low_bits)
        out = []
        for index, rect in enumerate(rects(width, height)):
            raw = crop(big, width, rect)
            hi = raw.translate(hi_table)
            if fields["codec"] == "webp":
                stream = io.BytesIO()
                Image.frombytes("RGB", rect[2:], hi).save(stream, "WEBP", lossless=True, quality=0, method=0)
                hi = stream.getvalue()
            low = raw.translate(low_table) if low_bits else b""
            if low_bits == 4:
                padded = low + b"\0" * (len(low) % 2)
                low = bytes(a | b << 4 for a, b in zip(padded[0::2], padded[1::2]))
            data = hi + low
            out.append(({"type": "result_part", "id": picture["id"], "index": index, "codec": fields["codec"],
                         "hi_bytes": len(hi), "sha256": hashlib.sha256(data).hexdigest()}, data))
        with self.lock:
            if picture["cancelled"]:
                return
            picture["out"] = out
            picture["bytes"] = sum(len(data) for _, data in out)
            picture["state"] = "done"
            picture["result"] = {"type": "result", "id": picture["id"], "width": width, "height": height,
                                 "parts": len(out), "low_bits": low_bits, "seconds": seconds,
                                 "binding": {"model": "fake"}}
            if self.session and picture["id"] != self.args.stub_silent:
                self.session.send(picture["result"], bulk=True)
                for header, data in out:
                    self.session.send(header, data, bulk=True)
                self.tell(self.state(picture))

    def read(self, session):
        stream = session.conn.makefile("rb")

        def exactly(n):
            data = stream.read(n)
            if len(data) != n:
                raise OSError("end")
            return data

        try:
            if exactly(8) != MAGIC:
                raise Bad("magic")
            while True:
                head_length, data_length = struct.unpack("<II", exactly(8))
                if not 2 <= head_length <= 1 << 20 or data_length > 32 << 20:
                    raise Bad("length")
                head, data = exactly(head_length), exactly(data_length)
                try:
                    header = json.loads(head.decode("utf-8"))
                except (ValueError, RecursionError):
                    raise Bad("json") from None
                if not isinstance(header, dict) or not isinstance(header.get("type"), str):
                    raise Bad("type")
                checked(header)
                if self.args.contact_file:
                    with open(self.args.contact_file, "a"):
                        pass
                    os.utime(self.args.contact_file)
                with self.lock:
                    try:
                        self.handle(session, header, data)
                    except Refuse as error:
                        message = {"type": "error", "code": error.code, "message": error.code}
                        if error.picture is not None:
                            message["id"] = error.picture
                        if error.code == "bad_part":
                            message["index"] = header["index"]
                        session.send(message)
        except Bad as error:
            session.send({"type": "error", "code": "protocol", "message": str(error)})
            session.finish()
        except (OSError, ValueError):
            session.drop()

    def serve(self):
        if os.path.exists(self.args.socket):
            os.unlink(self.args.socket)
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(self.args.socket)
        listener.listen()
        threading.Thread(target=self.compute, daemon=True).start()
        while True:
            conn, _ = listener.accept()
            session = Session(self, conn)
            with self.lock:
                if self.session:
                    self.session.drop()
                self.session = session
            threading.Thread(target=session.write, daemon=True).start()
            threading.Thread(target=self.read, args=(session,), daemon=True).start()


def connect(path):
    conn = socket.socket(socket.AF_UNIX)
    conn.connect(path)

    def up():
        try:
            while True:
                data = os.read(0, 1 << 16)
                if not data:
                    break
                conn.sendall(data)
            conn.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    threading.Thread(target=up, daemon=True).start()
    try:
        while True:
            data = conn.recv(1 << 16)
            if not data:
                break
            while data:
                data = data[os.write(1, data):]
    except OSError:
        pass
    os._exit(0)


def main():
    if sys.argv[1:] == ["--version"]:
        print("srup-worker 0.0.0-stub")
        return
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["serve", "connect"])
    p.add_argument("--socket", required=True)
    p.add_argument("--models")
    p.add_argument("--contact-file")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--fake", action="store_true")
    p.add_argument("--fake-tile-ms", type=int, default=0)
    p.add_argument("--max-pictures", type=int, default=32)
    p.add_argument("--max-result-bytes", type=int, default=1 << 30)
    p.add_argument("--watchdog-file")
    for name in ("restart-on", "hang-on", "device-lost-on", "cut-on", "silent", "reject-part", "log"):
        p.add_argument("--stub-" + name)
    p.add_argument("--stub-enforce-pictures", type=int)
    p.add_argument("--stub-state-delay-ms", type=int, default=0)
    args = p.parse_args()
    if args.command == "connect":
        connect(args.socket)
    else:
        Server(args).serve()


if __name__ == "__main__":
    main()
