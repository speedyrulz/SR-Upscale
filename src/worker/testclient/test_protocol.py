#!/usr/bin/env python3
"""Tests of srup-worker from outside, against src/worker/PROTOCOL.md: "serve --fake" and "connect".

    SRUP_WORKER=path/to/srup-worker python3 src/worker/testclient/test_protocol.py

The fake engine's result is the nearest-neighbour enlargement of the input by `scale`, blended as v = (byte + 0.25) / 255
in float32; the expected bytes are computed here, not by the client. Pillow is needed (WebP).
"""
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srup_client as c  # noqa: E402
from PIL import Image  # noqa: E402

WORKER = os.environ.get("SRUP_WORKER", "")
CLIENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "srup_client.py")
LOAD = {"model": "int8", "vae": "vae", "vae_precision": "fp16", "int8_path": "auto"}
SANITIZER = re.compile(r"(Address|Leak|Thread|UndefinedBehavior)Sanitizer|runtime error:")


def setUpModule():
    if not WORKER or not os.access(WORKER, os.X_OK):
        raise RuntimeError("set SRUP_WORKER to the srup-worker program (got %r)" % WORKER)
    global WORKER_PATH
    WORKER_PATH = os.path.abspath(WORKER)


# ---- what the fake engine must give ----

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def tables(low_bits):
    hi_table, low_table = bytearray(256), bytearray(256)
    for byte in range(256):
        v = f32((byte + 0.25) / 255.0)
        f = min(max(f32(v * 255.0), 0.0), 255.0)
        hi = math.floor(f)
        hi_table[byte] = hi
        if low_bits:
            low_table[byte] = min(math.floor(f32(f32(f - hi) * (1 << low_bits))), (1 << low_bits) - 1)
    return bytes(hi_table), bytes(low_table)


def pack_low(low, low_bits):
    if low_bits == 0:
        return b""
    if low_bits == 8:
        return low
    out = bytearray((len(low) + 1) // 2)
    for i, value in enumerate(low):
        out[i // 2] |= value << (4 * (i % 2))
    return bytes(out)


def boxes(width, height):
    """Parts, in index order: (left, top, right, bottom)."""
    columns, rows = math.ceil(width / 2048), math.ceil(height / 2048)
    return [(col * 2048, row * 2048, min(width, (col + 1) * 2048), min(height, (row + 1) * 2048))
            for row in range(rows) for col in range(columns)]


def cut(rgb, width, box):
    left, top, right, bottom = box
    return b"".join(rgb[(y * width + left) * 3:(y * width + right) * 3] for y in range(top, bottom))


class Pic:
    """A test picture with every byte value in it, and what its result must be."""

    def __init__(self, width, height, picture_id="p1", seed=None, **settings):
        self.id, self.width, self.height = picture_id, width, height
        noise = random.Random(seed if seed is not None else "%s %dx%d" % (picture_id, width, height))
        size = width * height * 3
        rgb = bytearray(noise.getrandbits(8 * size).to_bytes(size, "little"))
        rgb[:3] = (b"\x00\xff\x7f" + bytes(rgb[:3]))[:3]
        self.rgb = bytes(rgb)
        self.fields = {"scale": 1, "creativity": 4, "timestep": 0, "overlap": 0.25, "attention": "default",
                       "exact_input": False, "seed": 0, "tiling": "fitted", "tile_pipeline": False, "low_bits": 4,
                       "codec": "raw"}
        self.fields.update(settings)
        self.out_width, self.out_height = width * self.fields["scale"], height * self.fields["scale"]

    def header(self, **changes):
        h = dict(self.fields, type="picture", id=self.id, width=self.width, height=self.height,
                 sha256=hashlib.sha256(self.rgb).hexdigest())
        h.update(changes)
        return h

    def part(self, index, codec="raw", rgb=None):
        box = boxes(self.width, self.height)[index]
        data = cut(rgb or self.rgb, self.width, box)
        if codec == "webp":
            out = io.BytesIO()
            Image.frombytes("RGB", (box[2] - box[0], box[3] - box[1]), data).save(out, "WEBP", lossless=True)
            data = out.getvalue()
        return ({"type": "picture_part", "id": self.id, "index": index, "codec": codec,
                 "sha256": hashlib.sha256(data).hexdigest()}, data)

    @property
    def parts(self):
        return range(len(boxes(self.width, self.height)))

    def expected(self):
        """[(hi, packed low)] per result part."""
        scale, width, out_width = self.fields["scale"], self.width, self.out_width
        rows = []
        for y in range(self.height):
            source = self.rgb[y * width * 3:(y + 1) * width * 3]
            row = bytearray(out_width * 3)
            for k in range(scale):
                for channel in range(3):
                    row[k * 3 + channel::scale * 3] = source[channel::3]
            rows.extend([bytes(row)] * scale)
        big = b"".join(rows)
        hi_table, low_table = tables(self.fields["low_bits"])
        out = []
        for box in boxes(out_width, self.out_height):
            raw = cut(big, out_width, box)
            out.append((raw.translate(hi_table), pack_low(raw.translate(low_table), self.fields["low_bits"])))
        return out


# ---- the worker and a connection to it ----

class Conn:
    def __init__(self, test, command, reading=True, magic=True):
        self.test = test
        self.errors = open(os.path.join(test.dir, "connect.err"), "ab")
        self.link = c.Link(command, stderr=self.errors, reading=reading, magic=magic)
        self.welcome = None
        self.n = 0
        self.seen = []  # every message read

    def send(self, header, data=b""):
        self.link.send(header, data)

    def next(self, timeout=20):
        try:
            message = self.link.recv(timeout)
        except TimeoutError:
            self.test.fail("nothing for %s s; before that: %s" % (timeout, self.summary()))
        except c.LinkLost as error:
            self.test.fail("the connection ended (%s); before that: %s" % (error, self.summary()))
        self.seen.append(message)
        return message

    def summary(self):
        return [{k: v for k, v in h.items() if k in ("type", "id", "state", "code", "index", "message", "n")}
                for h, _ in self.seen[-12:]]

    def until(self, kind, timeout=20, allow_errors=False, **fields):
        end = time.monotonic() + timeout
        while True:
            header, data = self.next(max(0.1, end - time.monotonic()))
            if header["type"] == kind and all(header.get(k) == v for k, v in fields.items()):
                return header, data
            if header["type"] == "error" and not allow_errors:
                self.test.fail("error from the worker: %r" % header)

    def receiving(self, picture, missing):
        """Reads up to the `state` of `picture` that lists exactly these parts as missing."""
        while True:
            header, _ = self.until("state", id=picture)
            if header["state"] == "receiving" and sorted(header["missing"]) == missing:
                return

    def error(self, code, picture=None):
        """Reads up to the next error and checks it."""
        header, _ = self.until("error", allow_errors=True)
        codes = (code,) if isinstance(code, str) else code
        self.test.assertIn(header.get("code"), codes, header)
        self.test.assertIsInstance(header.get("message"), str, header)
        if picture is not None:
            self.test.assertEqual(header.get("id"), picture, header)
        return header

    def sync(self):
        """Pings; returns what came before the pong. The worker has then read all that was sent."""
        self.n += 1
        self.send({"type": "ping", "n": self.n})
        before = []
        while True:
            header, data = self.next()
            if header["type"] == "pong":
                self.test.assertEqual(header.get("n"), self.n)
                return before
            before.append((header, data))

    def hello(self):
        self.send({"type": "hello", "protocol": 1, "app": "test"})
        self.welcome, _ = self.next()
        self.test.assertEqual(self.welcome["type"], "welcome", self.welcome)
        return self.welcome

    def load(self, **changes):
        self.send(dict(LOAD, type="load", **changes))

    def upload(self, pic, codec="raw"):
        self.send(pic.header())
        for index in pic.parts:
            self.send(*pic.part(index, codec))

    def states(self):
        """The last `state` read on this connection, per id."""
        return {h["id"]: h for h, _ in self.seen if h["type"] == "state"}

    def result_part(self, pic, header, data, expected):
        """Checks one result part, all of it."""
        t = self.test
        index, low_bits = header["index"], pic.fields["low_bits"]
        box = boxes(pic.out_width, pic.out_height)[index]
        size = (box[2] - box[0], box[3] - box[1])
        t.assertEqual(header["codec"], pic.fields["codec"])
        t.assertEqual(header["sha256"], hashlib.sha256(data).hexdigest())
        hi_bytes = header["hi_bytes"]
        hi, low = data[:hi_bytes], data[hi_bytes:]
        if header["codec"] == "raw":
            t.assertEqual(hi_bytes, size[0] * size[1] * 3)
        else:
            t.assertEqual((hi[:4], hi[8:12]), (b"RIFF", b"WEBP"))
            t.assertIn(b"VP8L", hi[12:64], "not lossless WebP")
            with Image.open(io.BytesIO(hi)) as image:
                t.assertEqual(image.size, size)
                hi = image.convert("RGB").tobytes()
        t.assertTrue(hi == expected[index][0], "the high bytes of part %d are wrong" % index)
        t.assertEqual(len(low), (size[0] * size[1] * 3 * low_bits + 7) // 8)
        t.assertTrue(low == expected[index][1], "the low bits of part %d are wrong" % index)

    def check_result_header(self, header, pic):
        t = self.test
        t.assertEqual((header.get("width"), header.get("height")), (pic.out_width, pic.out_height), header)
        t.assertEqual(header.get("parts"), len(boxes(pic.out_width, pic.out_height)), header)
        t.assertEqual(header.get("low_bits"), pic.fields["low_bits"], header)
        t.assertIsInstance(header.get("seconds"), (int, float), header)
        t.assertIn("binding", header)

    def result(self, pic, timeout=60):
        """Reads until the `result` of `pic` and all its parts are here, and checks them."""
        expected = pic.expected()
        got, announced = set(), False
        while not announced or len(got) < len(expected):
            header, data = self.next(timeout)
            if header["type"] == "error":
                self.test.fail("error from the worker: %r" % header)
            if header.get("id") != pic.id:
                continue
            if header["type"] == "result":
                self.check_result_header(header, pic)
                announced = True
            elif header["type"] == "result_part":
                self.test.assertTrue(announced, "a result part before its result")
                self.test.assertNotIn(header["index"], got)
                self.result_part(pic, header, data, expected)
                got.add(header["index"])

    def get(self, pic, indices=None):
        """Asks for parts again and checks them."""
        expected = pic.expected()
        indices = list(range(len(expected))) if indices is None else indices
        self.send({"type": "get", "id": pic.id, "parts": indices})
        got = []
        while len(got) < len(indices):
            header, data = self.next(60)
            if header["type"] == "error":
                self.test.fail("error from the worker: %r" % header)
            if header["type"] == "result_part" and header["id"] == pic.id:
                self.result_part(pic, header, data, expected)
                got.append(header["index"])
        self.test.assertEqual(sorted(got), sorted(indices))

    def closed(self, timeout=10):
        """Reads until the connection ends; returns the messages before that."""
        end, before = time.monotonic() + timeout, []
        while True:
            try:
                before.append(self.link.recv(max(0.1, end - time.monotonic())))
            except c.LinkLost:
                return [h for h, _ in before]
            except TimeoutError:
                self.test.fail("the connection was not closed")

    def close(self):
        self.link.close()
        self.errors.close()


class Base(unittest.TestCase):
    ARGS = ()

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="srup-t-")
        self.socket = os.path.join(self.dir, "s")
        self.contact = os.path.join(self.dir, "contact")
        self.conns = []
        self.server = None
        self.addCleanup(self.cleanup)
        self.start(*self.ARGS)

    def start(self, *extra):
        self.log = os.path.join(self.dir, "serve.err")
        with open(self.log, "ab") as log:
            self.server = subprocess.Popen(
                [WORKER_PATH, "serve", "--socket", self.socket, "--models", os.path.join(self.dir, "models"),
                 "--contact-file", self.contact, "--fake", *extra], stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        end = time.monotonic() + 15
        while True:
            self.assertIsNone(self.server.poll(), "serve ended at once:\n" + self.server_log())
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.connect(self.socket)
                    return
                except OSError:
                    pass
            self.assertLess(time.monotonic(), end, "serve does not listen")
            time.sleep(0.02)

    def restart(self, *extra):
        self.stop()
        if os.path.exists(self.socket):
            os.unlink(self.socket)
        self.start(*extra)

    def stop(self):
        if self.server:
            self.server.kill()
            self.server.wait()

    def server_log(self):
        with open(self.log, errors="replace") as f:
            return f.read()[-6000:]

    def cleanup(self):
        for conn in self.conns:
            conn.close()
        died = self.server.poll() if self.server else None
        self.stop()
        log = self.server_log() if self.server else ""
        errors = os.path.join(self.dir, "connect.err")
        if os.path.exists(errors):
            with open(errors, errors="replace") as f:
                connect_log = f.read()[-6000:]
        else:
            connect_log = ""
        shutil.rmtree(self.dir, ignore_errors=True)
        self.assertIsNone(died, "the worker ended on its own:\n" + log)
        self.assertIsNone(SANITIZER.search(log), log)
        self.assertIsNone(SANITIZER.search(connect_log), connect_log)

    def command(self):
        return [WORKER_PATH, "connect", "--socket", self.socket]

    def open(self, command=None, **kwargs):
        conn = Conn(self, command or self.command(), **kwargs)
        self.conns.append(conn)
        return conn

    def hello(self, load=True, **kwargs):
        conn = self.open(**kwargs)
        conn.hello()
        if load:
            conn.load()
            conn.until("loaded")
        return conn

    def held(self):
        """A new connection's welcome.pictures, by id."""
        conn = self.open()
        return conn, {s["id"]: s for s in conn.hello()["pictures"]}

    def wait_done(self, *pics):
        """On a new connection each time, until the worker lists them all as done."""
        end = time.monotonic() + 30
        while True:
            conn, held = self.held()
            if all(held.get(p.id, {}).get("state") == "done" for p in pics):
                return conn, held
            conn.close()
            self.conns.remove(conn)
            self.assertLess(time.monotonic(), end, "not done: %r" % held)
            time.sleep(0.1)


class Session(Base):
    def test_version_command(self):
        out = subprocess.run([WORKER_PATH, "--version"], capture_output=True, text=True, timeout=10, check=True)
        self.assertRegex(out.stdout, r"\d+\.\d+\.\d+")

    def test_magic_then_welcome(self):
        p = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(lambda: (p.kill(), p.wait(), p.stdin.close(), p.stdout.close()))
        p.stdin.write(c.MAGIC)
        p.stdin.flush()
        self.assertEqual(p.stdout.read(8), b"SRUPWK1\n")
        welcome = self.open().hello()
        self.assertEqual(welcome["protocol"], 1)
        self.assertIsInstance(welcome["worker"], str)
        self.assertIsInstance(welcome["api"], int)
        self.assertIsNone(welcome["gpu"])
        for key in ("pictures", "pixels_in", "pixels_out", "result_bytes"):
            self.assertIsInstance(welcome["limits"][key], int, key)
            self.assertGreater(welcome["limits"][key], 0, key)
        self.assertEqual(welcome["codecs"], ["raw", "webp", "jpeg"])
        self.assertIsNone(welcome["loaded"])
        self.assertEqual(welcome["pictures"], [])

    def test_boot_is_new_each_time_the_worker_starts(self):
        first = self.open().hello()
        self.assertIsInstance(first.get("boot"), str)
        self.assertTrue(first["boot"])
        self.assertEqual(self.open().hello()["boot"], first["boot"])
        self.assertIsNone(first["watchdog"])  # no --watchdog-file
        self.restart()
        self.assertNotEqual(self.open().hello()["boot"], first["boot"])

    def test_the_watchdog_file_is_passed_on(self):
        path = os.path.join(self.dir, "watchdog")
        self.restart("--watchdog-file", path)

        def told(text, age=0):
            if text is not None:
                with open(path, "w") as f:
                    f.write(text)
                then = time.time() - age
                os.utime(path, (then, then))
            return self.open().hello()["watchdog"]

        self.assertIsNone(told(None))  # no such file
        for word in ("ok", "no_key", "failing"):
            self.assertEqual(told(word + "\n"), word)
        self.assertIsNone(told("ok\n", age=90))
        for junk in ("", "fine\n", "ok failing\n", "x" * 100000):
            self.assertIsNone(told(junk), junk[:20])

    def test_another_protocol_version(self):
        conn = self.open()
        conn.send({"type": "hello", "protocol": 2, "app": "test"})
        conn.error("version")
        conn.closed()
        self.hello()

    def test_unknown_type_and_unknown_fields(self):
        conn = self.open()
        conn.send({"type": "hello", "protocol": 1, "app": "test", "extra": [1]})
        self.assertEqual(conn.next()[0]["type"], "welcome")
        conn.send({"type": "no_such_thing", "id": "x"})
        conn.error("unknown_type")
        conn.send({"type": "ping", "n": 77, "more": {"a": None}})
        self.assertEqual(conn.until("pong")[0]["n"], 77)
        conn.load(colour="blue")
        conn.until("loaded")

    def test_load(self):
        conn = self.hello(load=False)
        for _ in range(2):  # the same settings again: loaded at once
            conn.load()
            loaded, _ = conn.until("loaded")
            self.assertEqual({k: loaded.get(k) for k in LOAD}, LOAD)
            self.assertIn("binding", loaded)
        _, held = self.held()
        other = self.open()
        welcome = other.hello()
        self.assertEqual({k: welcome["loaded"].get(k) for k in LOAD}, LOAD)
        other.load(model="bf16", vae="taef1")  # nothing queued or running
        self.assertEqual(other.until("loaded")[0]["model"], "bf16")

    def test_frames_that_are_protocol_errors(self):
        pic = Pic(3, 3, "kept")
        conn = self.hello()
        conn.send(pic.header())
        conn.sync()
        conn.close()

        def lengths(head, data):
            return struct.pack("<II", head, data)

        def frame(head, data=b""):
            return lengths(len(head), len(data)) + head + data

        def message(**fields):
            return c.encode_frame(fields)

        good = pic.header(id="other")
        cases = {
            "header length 0": lengths(0, 0),
            "header length 1": lengths(1, 0) + b"{",
            "header too long": lengths((1 << 20) + 1, 0),
            "header length 4 GiB": lengths(0xFFFFFFFF, 0),
            "data too long": lengths(20, (32 << 20) + 1),
            "data length 4 GiB": lengths(20, 0xFFFFFFFF),
            "bad JSON": frame(b'{"type":"ping","n":1'),
            "text after the JSON": frame(b'{"type":"ping","n":1}x'),
            "not an object": frame(b'["ping"]'),
            "not UTF-8": frame(b'{"type":"ping","n":1,"x":"\xff\xfe"}'),
            "deeply nested": frame(b'{"type":"ping","n":1,"x":' + b"[" * 100000 + b"]" * 100000 + b"}"),
            "no type": message(n=1),
            "type not text": message(type=5),
            "ping without n": message(type="ping"),
            "hello without protocol": message(type="hello", app="t"),
            "picture without id": message(**{k: v for k, v in good.items() if k != "id"}),
            "width as text": message(**dict(good, width="3")),
            "exact_input as number": message(**dict(good, exact_input=0)),
            "get with parts not a list": message(type="get", id="kept", parts=0),
            "ack with a number": message(type="ack", id=5),
        }
        for name, raw in cases.items():
            with self.subTest(name):
                conn = self.open()
                conn.hello()
                conn.link.send_raw(raw)
                if name == "deeply nested":
                    # valid JSON: ignoring the unknown field and answering is as good as refusing it
                    header = conn.next()[0]
                    self.assertIn((header["type"], header.get("code")), (("pong", None), ("error", "protocol")))
                    continue
                conn.error("protocol")
                conn.closed()
        conn, held = self.held()
        self.assertEqual(list(held), ["kept"])
        conn.sync()

    def test_bad_starts_and_cut_frames_leave_the_worker_usable(self):
        noise = random.Random(5)
        for raw in (b"", b"GET / HTTP/1.1\r\nHost: x\r\n\r\n", b"SRUPWK2\n" + bytes(64), b"SRUP",
                    c.MAGIC + struct.pack("<II", 100, 100) + b'{"type":', c.MAGIC + b"\x01\x02",
                    c.MAGIC + noise.getrandbits(8 * 5000).to_bytes(5000, "little")):
            conn = self.open(magic=False)
            conn.link.send_raw(raw)
            conn.link.flush(5)
            time.sleep(0.05)
            conn.close()
        self.hello().sync()

    def test_login_text_before_the_magic_is_skipped_by_the_client(self):
        script = 'printf "%s" "$1"; shift; exec "$@"'
        for text in ("Welcome to the machine\r\nHave a nice day\n", "SRUPWK SRUPWK1 SRUP", "x" * 65536):
            conn = self.open(["sh", "-c", script, "sh", text, *self.command()])
            conn.hello()
            conn.sync()
        conn = self.open(["sh", "-c", 'head -c 70000 /dev/zero; exec "$@"', "sh", *self.command()])
        with self.assertRaises(c.ProtocolError):
            conn.link.recv(10)

    def test_a_new_connection_replaces_the_old(self):
        pic = Pic(5, 4)
        first = self.hello()
        first.send(pic.header())
        first.sync()
        second = self.open()
        self.assertEqual([s["id"] for s in second.hello()["pictures"]], [pic.id])
        first.closed()
        for index in pic.parts:
            second.send(*pic.part(index))
        second.result(pic)


class Contact(Base):
    def age(self):
        os.utime(self.contact, (1000, 1000))

    def test_not_made_before_a_frame_arrived(self):
        """The watchdog takes the file's existence as "a client has been here" (its first-contact limit)."""
        time.sleep(0.3)
        self.assertFalse(os.path.exists(self.contact))

    def test_touched_by_frames_and_by_nothing_else(self):
        conn = self.hello()
        conn.sync()
        self.assertTrue(os.path.exists(self.contact))
        for send in (lambda: conn.sync(), lambda: (conn.send({"type": "ack", "id": "none"}), conn.sync())):
            self.age()
            send()
            self.assertGreater(os.stat(self.contact).st_mtime, time.time() - 60)
        conn.close()
        self.age()
        junk = self.open(magic=False)
        junk.link.send_raw(b"not a client" * 100)
        time.sleep(0.5)
        junk.close()
        self.assertEqual(os.stat(self.contact).st_mtime, 1000)
        self.restart()  # a restart is not a contact
        time.sleep(0.3)
        self.assertEqual(os.stat(self.contact).st_mtime, 1000)


class Pictures(Base):
    def roundtrip(self, conn, pic, input_codec="raw"):
        conn.upload(pic, input_codec)
        conn.result(pic)
        conn.send({"type": "ack", "id": pic.id})

    def test_results_exactly(self):
        conn = self.hello()
        n = 0
        for codec in ("raw", "webp"):
            for low_bits in (0, 4, 8):
                for width, height, scale in ((1, 1, 1), (1, 1, 4), (3, 5, 1), (7, 1, 2), (31, 17, 4), (257, 63, 2)):
                    n += 1
                    with self.subTest(codec=codec, low_bits=low_bits, size=(width, height), scale=scale):
                        pic = Pic(width, height, "p%d" % n, scale=scale, low_bits=low_bits, codec=codec)
                        self.roundtrip(conn, pic, "webp" if n % 2 else "raw")
        conn.sync()
        self.assertEqual(self.held()[1], {})

    def test_larger_than_a_part(self):
        conn = self.hello()
        for n, (width, height, scale, low_bits, codec) in enumerate((
                (2049, 3, 1, 4, "raw"),  # two parts in and out
                (3, 2051, 1, 8, "webp"),  # two rows
                (1025, 3, 2, 4, "webp"),  # one part in, two out
                (2049, 2049, 1, 4, "raw"),  # four parts, the last one pixel
                (1100, 1027, 2, 0, "webp"),
                (4097, 2, 1, 8, "raw"))):
            with self.subTest(size=(width, height), scale=scale):
                pic = Pic(width, height, "large%d" % n, scale=scale, low_bits=low_bits, codec=codec)
                self.roundtrip(conn, pic, "webp" if n % 2 else "raw")

    def test_a_result_as_jpeg(self):
        conn = self.hello()
        pic = Pic(1100, 40, "jpeg", scale=2, low_bits=0, codec="jpeg", quality=95)
        pic.rgb = bytes(v for y in range(40) for x in range(1100) for v in (x // 8, 255 - y * 4, 30 + (x + y) // 12))
        conn.upload(pic)
        header, _ = conn.until("result", id=pic.id)
        conn.check_result_header(header, pic)
        for index, (box, (expected, _)) in enumerate(zip(boxes(2200, 80), pic.expected())):
            header, data = conn.until("result_part", id=pic.id, index=index)
            self.assertEqual((header["codec"], header["hi_bytes"]), ("jpeg", len(data)))
            self.assertEqual(header["sha256"], hashlib.sha256(data).hexdigest())
            self.assertLess(len(data), len(expected) // 8)
            with Image.open(io.BytesIO(data)) as image:  # a decoder that is not ours
                self.assertEqual((image.format, image.mode), ("JPEG", "RGB"))
                self.assertEqual(image.size, (box[2] - box[0], box[3] - box[1]))
                self.assertEqual([layer[1:3] for layer in image.layer], [(1, 1)] * 3)  # 4:4:4
                self.assertNotIn("progressive", image.info)
                got = image.tobytes()
            worst = max(abs(a - b) for a, b in zip(got, expected))
            self.assertLessEqual(worst, 6, "part %d" % index)
        conn.send({"type": "ack", "id": pic.id})
        for change in ({"low_bits": 8}, {"quality": 0}, {"quality": 101}):
            with self.subTest(change):
                conn.send(pic.header(**change))
                conn.error("invalid")
        without = pic.header()
        del without["quality"]
        conn.send(without)
        self.assertEqual([h["code"] for h in conn.closed()], ["protocol"])

    def test_states(self):
        pic = Pic(2049, 1)
        conn = self.hello()
        conn.send(pic.header())
        state, _ = conn.until("state", id=pic.id)
        self.assertEqual((state["state"], sorted(state["missing"])), ("receiving", [0, 1]))
        conn.send(*pic.part(1))
        conn.send(pic.header())  # the same again changes nothing and is answered with `state`
        conn.receiving(pic.id, [0])
        conn.send(*pic.part(0))
        conn.result(pic)
        done = [h for h, _ in conn.seen if h["type"] == "state" and h["state"] == "done"]
        done = done[-1] if done else conn.until("state", id=pic.id, state="done")[0]
        conn.check_result_header(done, pic)
        self.assertGreater(done["tiles"], 0)
        self.assertEqual(done["tiles_done"], done["tiles"])
        conn.send(pic.header())
        again, _ = conn.until("state", id=pic.id)
        self.assertEqual(again["state"], "done")
        conn.check_result_header(again, pic)

    def test_picture_right_after_load(self):
        pic = Pic(8, 8)
        conn = self.hello(load=False)
        conn.load()
        conn.upload(pic)
        conn.result(pic)

    def test_not_loaded(self):
        conn = self.hello(load=False)
        conn.send(Pic(4, 4).header())
        conn.error("not_loaded", "p1")
        conn.sync()

    def test_the_same_id_with_other_fields(self):
        pic = Pic(6, 5)
        conn = self.hello()
        conn.send(pic.header())
        for change in ({"seed": 1}, {"width": 5, "height": 6}, {"low_bits": 8}, {"sha256": "0" * 64}):
            conn.send(pic.header(**change))
            conn.error("id_in_use", pic.id)
        for index in pic.parts:
            conn.send(*pic.part(index))
        conn.result(pic)
        conn.send(pic.header(scale=2))
        conn.error("id_in_use", pic.id)
        conn.get(pic)

    def test_values_out_of_range(self):
        pic = Pic(4, 4)
        conn = self.hello()
        for change in ({"low_bits": 5}, {"low_bits": 16}, {"scale": 0}, {"scale": -1}, {"width": 0}, {"height": -4},
                       {"codec": "png"}, {"tiling": "none"}, {"attention": "x"}, {"overlap": 1.5}, {"creativity": 99},
                       {"id": ""}, {"id": "a" * 65}, {"id": "a/b"}, {"id": "../x"}, {"id": "a b"}, {"id": "é"}):
            with self.subTest(change):
                conn.send(pic.header(**change))
                conn.error("invalid")
        conn.load(model="huge")
        conn.error("invalid")
        conn.sync()
        self.assertEqual(self.held()[1], {})
        conn = self.hello()
        for tiling in ("area", "fitted", "grid1024"):
            with self.subTest(tiling):
                pic = Pic(4, 4, tiling, tiling=tiling, overlap=0.1)
                conn.upload(pic)
                conn.result(pic)
        long_id = Pic(4, 4, "Az09_-" + "a" * 58)
        conn.upload(long_id)
        conn.result(long_id)

    def test_too_large(self):
        conn = self.hello()
        limits = conn.welcome["limits"]
        side = math.isqrt(limits["pixels_in"]) + 1
        conn.send(Pic(1, 1).header(width=side, height=side))
        conn.error("too_large", "p1")
        side = math.isqrt(min(limits["pixels_in"], limits["pixels_out"] // 16)) + 1
        conn.send(Pic(1, 1).header(id="p2", width=side, height=side, scale=4))
        conn.error("too_large", "p2")
        conn.send(Pic(1, 1).header(id="p3", width=2**31 - 1, height=2**31 - 1))
        conn.error(("too_large", "invalid"), "p3")
        conn.sync()

    def test_bad_part(self):
        pic = Pic(2049, 2)
        conn = self.hello()
        conn.send(pic.header())
        header, data = pic.part(0)
        webp = pic.part(0, "webp")[1]
        small = io.BytesIO()
        Image.new("RGB", (5, 5)).save(small, "WEBP", lossless=True)

        def sealed(payload, codec):
            return dict(header, codec=codec, sha256=hashlib.sha256(payload).hexdigest()), payload

        for name, bad in {
            "hash": (dict(header, sha256="0" * 64), data),
            "cut short": sealed(data[:-1], "raw"),
            "too long": sealed(data + b"\0", "raw"),
            "no data": sealed(b"", "raw"),
            "not a codec": sealed(data, "zip"),
            "raw called webp": sealed(data, "webp"),
            "damaged webp": sealed(webp[:len(webp) // 2], "webp"),
            "webp of another size": sealed(small.getvalue(), "webp"),
        }.items():
            with self.subTest(name):
                conn.send(*bad)
                self.assertEqual(conn.error("bad_part", pic.id).get("index"), 0)
        conn.send(dict(header, index=2), data)
        conn.error(("bad_part", "invalid"), pic.id)
        conn.send(dict(header, index=-1), data)
        conn.error(("bad_part", "invalid"), pic.id)
        conn.send(pic.header())
        conn.receiving(pic.id, [0, 1])
        conn.send(header, data)
        conn.send(header, data)  # a part sent twice must not spoil the picture, whatever the answer
        conn.send(*pic.part(1))
        conn.until("result", id=pic.id, allow_errors=True)
        conn.get(pic)

    def test_bad_picture(self):
        pic = Pic(2049, 2)
        wrong = bytes(reversed(pic.rgb))
        conn = self.hello()
        conn.send(pic.header())
        for index in pic.parts:
            conn.send(*pic.part(index, rgb=wrong))
        conn.error("bad_picture", pic.id)
        conn.send(pic.header())
        conn.receiving(pic.id, [0, 1])
        for index in pic.parts:
            conn.send(*pic.part(index))
        conn.result(pic)

    def test_unknown_id(self):
        conn = self.hello()
        conn.send(*Pic(2, 2, "nobody").part(0))
        conn.error("unknown_id", "nobody")
        conn.send({"type": "get", "id": "nobody", "parts": [0]})
        conn.error("unknown_id", "nobody")
        conn.send({"type": "ack", "id": "nobody"})
        conn.send({"type": "cancel", "id": "nobody"})
        self.assertEqual(conn.sync(), [])

    def test_get_and_ack(self):
        pic = Pic(2049, 3, codec="webp")
        conn = self.hello()
        conn.upload(pic)
        conn.result(pic)
        conn.get(pic, [1])
        conn.get(pic, [1, 0])
        conn.get(pic)
        conn.send({"type": "get", "id": pic.id, "parts": [9]})
        conn.error(("invalid", "bad_part"), pic.id)
        conn.send({"type": "ack", "id": pic.id})
        conn.send({"type": "ack", "id": pic.id})
        self.assertEqual([h for h, _ in conn.sync() if h["type"] != "state"], [])
        conn.send({"type": "get", "id": pic.id, "parts": [0]})
        conn.error("unknown_id", pic.id)
        self.assertEqual(self.held()[1], {})
        again = Pic(5, 5, pic.id, scale=2)  # a forgotten id is free
        conn = self.hello()
        conn.upload(again)
        conn.result(again)


class Running(Base):
    ARGS = ("--fake-tile-ms", "700")

    def test_completion_order_is_run_order(self):
        pics = {name: Pic(8, 8, name) for name in "ABC"}
        conn = self.hello()
        for pic in pics.values():
            conn.send(pic.header())
        for name in "BCA":
            conn.send(*pics[name].part(0))
        order = []
        while len(order) < 3:
            header, _ = conn.next()
            if header["type"] == "result":
                order.append(header["id"])
        self.assertEqual(order, ["B", "C", "A"])

    def test_pictures_interleaved(self):
        pics = [Pic(2049, 2, "i%d" % i, low_bits=low) for i, low in enumerate((0, 4, 8))]
        conn = self.hello()
        for pic in pics:
            conn.send(pic.header())
        for index in (1, 0):
            for pic in pics:
                conn.send(*pic.part(index, "webp" if index else "raw"))
        expected = {p.id: p.expected() for p in pics}
        got = set()
        while len(got) < 6:
            header, data = conn.next()
            if header["type"] == "result_part":
                pic = next(p for p in pics if p.id == header["id"])
                conn.result_part(pic, header, data, expected[pic.id])
                got.add((pic.id, header["index"]))

    def test_ping_is_answered_while_a_picture_runs(self):
        pic = Pic(8, 8)
        conn = self.hello()
        conn.upload(pic)
        conn.until("state", id=pic.id, state="running")
        for _ in range(3):
            asked = time.monotonic()
            conn.sync()
            self.assertLess(time.monotonic() - asked, 1.0)

    def test_busy(self):
        pic, other = Pic(8, 8), Pic(8, 8, "p2")
        conn = self.hello()
        conn.upload(pic)
        conn.until("state", id=pic.id, state="running")
        conn.load(model="bf16")
        conn.error("busy")
        conn.load()  # the same settings are not a change
        conn.until("loaded")
        conn.upload(other)
        conn.load(vae="taef1")
        conn.error("busy")
        conn.result(pic)
        conn.result(other)
        conn.load(model="bf16")  # finished pictures do not block, acknowledged or not
        conn.until("loaded")
        conn.get(pic)

    def test_cancel(self):
        running, queued, receiving, kept = (Pic(8, 8, n) for n in ("running", "queued", "receiving", "kept"))
        conn = self.hello()
        conn.upload(running)
        conn.upload(queued)
        conn.upload(kept)
        conn.send(receiving.header())
        conn.send({"type": "cancel", "id": "queued"})
        conn.send({"type": "cancel", "id": "running"})
        conn.send({"type": "cancel", "id": "receiving"})
        conn.result(kept)
        self.assertEqual({h["id"] for h, _ in conn.seen if h["type"] in ("result", "result_part")}, {"kept"})
        _, held = self.held()
        self.assertEqual(list(held), ["kept"])

    def test_cancel_all(self):
        done, running, receiving = (Pic(8, 8, n) for n in ("done", "running", "receiving"))
        conn = self.hello()
        conn.upload(done)
        conn.result(done)
        conn.upload(running)
        conn.send(receiving.header())
        conn.send({"type": "cancel"})
        conn.sync()
        conn.send({"type": "get", "id": "done", "parts": [0]})
        conn.error("unknown_id", "done")
        time.sleep(1.5)  # longer than the cancelled picture would have run
        self.assertNotIn("result", [h["type"] for h, _ in conn.sync()])
        conn, held = self.held()
        self.assertEqual(held, {})
        again = Pic(9, 9, "running")
        conn.upload(again)
        conn.result(again)


class Reconnect(Base):
    ARGS = ("--fake-tile-ms", "800")

    def drop(self, conn):
        conn.sync()  # `connect` is killed: what it has not passed on yet would be lost
        conn.close()

    def test_after_picture_and_after_some_parts(self):
        pic = Pic(2049, 2049)
        conn = self.hello()
        conn.send(pic.header())
        conn.sync()
        self.drop(conn)
        conn, held = self.held()
        self.assertEqual((held[pic.id]["state"], sorted(held[pic.id]["missing"])), ("receiving", [0, 1, 2, 3]))
        conn.send(*pic.part(2))
        conn.send(*pic.part(0, "webp"))
        conn.sync()
        self.drop(conn)
        conn, held = self.held()
        self.assertEqual(sorted(held[pic.id]["missing"]), [1, 3])
        # cut in the middle of a part
        conn.sync()
        frame = c.encode_frame(*pic.part(1))
        conn.link.send_raw(frame[:len(frame) // 2])
        conn.link.flush(20)
        conn.close()
        conn, held = self.held()
        self.assertEqual(sorted(held[pic.id]["missing"]), [1, 3])
        conn.load()
        conn.send(*pic.part(1))
        conn.send(*pic.part(3))
        conn.result(pic)

    def test_while_running_the_result_comes_unasked(self):
        pic = Pic(16, 16)
        conn = self.hello()
        conn.upload(pic)
        conn.until("state", id=pic.id, state="running")
        self.drop(conn)
        conn, held = self.held()
        self.assertIn(held[pic.id]["state"], ("queued", "running"))
        conn.result(pic)

    def test_done_while_away_is_sent_only_on_get(self):
        pic = Pic(2049, 5, codec="webp")
        conn = self.hello()
        conn.upload(pic)
        self.drop(conn)
        conn, held = self.wait_done(pic)
        conn.check_result_header(held[pic.id], pic)
        time.sleep(0.5)
        self.assertEqual([h["type"] for h, _ in conn.sync() if h["type"].startswith("result")], [])
        conn.get(pic)
        self.drop(conn)  # received but not acknowledged: still there
        conn, held = self.held()
        self.assertEqual(held[pic.id]["state"], "done")
        conn.get(pic, [1])
        conn.send({"type": "ack", "id": pic.id})
        conn.sync()
        self.assertEqual(self.held()[1], {})

    def test_cut_while_the_result_is_sent(self):
        pic = Pic(1100, 1100, scale=2, low_bits=8)  # about 29 MB of result
        conn = self.hello()
        conn.upload(pic)
        conn.until("result", id=pic.id)
        conn.until("result_part", id=pic.id)
        conn.close()
        conn, held = self.wait_done(pic)
        conn.get(pic)

    def test_the_client_finishes_through_many_cuts(self):
        proxy = os.path.join(self.dir, "proxy.py")
        with open(proxy, "w") as f:
            f.write(FLAKY_PROXY)
        rng = random.Random(3)
        sizes = [(2049, 40, 1), (30, 20, 4), (700, 500, 2), (1, 2049, 1), (64, 64, 2)]
        pictures, expected = [], {}
        for n, (width, height, scale) in enumerate(sizes):
            rgb = rng.getrandbits(24 * width * height).to_bytes(3 * width * height, "little")
            t = Pic(width, height, "c%d" % n, scale=scale)
            t.rgb = rgb
            expected[t.id] = t
            pictures.append(c.Picture(rgb, width, height, {"scale": scale, "low_bits": 4, "codec": "raw"}, t.id))
        results = {}

        def store(picture, result):
            self.assertNotIn(picture.id, results, "a result was delivered twice")
            results[picture.id] = result

        counter = os.path.join(self.dir, "count")
        with open(os.path.join(self.dir, "client.err"), "ab") as errors:
            client = c.Client([sys.executable, proxy, counter, *self.command()], reconnect_seconds=30, stderr=errors,
                              require_watchdog=False)
            try:
                failed = client.process(pictures, store)
            finally:
                client.close()
        self.assertEqual(failed, {})
        self.assertGreater(client.connections, 4, "the proxy did not cut often enough to test anything")
        self.assertEqual(sorted(results), sorted(expected))
        for name, result in results.items():
            pic = expected[name]
            _, low_table = tables(4)
            hi = bytearray(pic.out_width * pic.out_height * 3)
            low = bytearray(len(hi))
            for box, (part_hi, part_low) in zip(boxes(pic.out_width, pic.out_height), pic.expected()):
                width = box[2] - box[0]
                unpacked = bytearray()
                for byte in part_low:
                    unpacked += bytes((byte & 15, byte >> 4))
                for row in range(box[3] - box[1]):
                    at = ((box[1] + row) * pic.out_width + box[0]) * 3
                    hi[at:at + width * 3] = part_hi[row * width * 3:(row + 1) * width * 3]
                    low[at:at + width * 3] = unpacked[row * width * 3:(row + 1) * width * 3]
            self.assertTrue(result.hi == hi, name)
            self.assertTrue(result.low == low, name)
        self.assertEqual(self.held()[1], {})


# Passes bytes both ways and dies after a budget that grows with every run: cuts at every stage of a transfer.
FLAKY_PROXY = r"""
import os, subprocess, sys, threading
counter, command = sys.argv[1], sys.argv[2:]
try:
    run = int(open(counter).read())
except OSError:
    run = 0
open(counter, "w").write(str(run + 1))
budget = [int(300 * 2.2 ** run)]
lock = threading.Lock()
child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

def pump(source, target):
    while True:
        data = os.read(source, 4096 if budget[0] < 100000 else 65536)
        if not data:
            break
        with lock:
            data = data[:max(budget[0], 0)]
            budget[0] -= len(data)
            last = budget[0] <= 0
        while data:
            data = data[os.write(target, data):]
        if last:
            break
    child.kill()
    os._exit(0)

threading.Thread(target=pump, args=(0, child.stdin.fileno()), daemon=True).start()
pump(child.stdout.fileno(), 1)
"""


class Limits(Base):
    ARGS = ("--max-pictures", "2")

    def test_limit(self):
        a, b, third = Pic(4, 4, "a"), Pic(4, 4, "b"), Pic(4, 4, "c")
        conn = self.hello()
        self.assertEqual(conn.welcome["limits"]["pictures"], 2)
        conn.upload(a)
        conn.result(a)  # done, not acknowledged: still held
        conn.send(b.header())  # receiving: held
        conn.send(third.header())
        conn.error("limit", "c")
        conn.send(b.header())  # one it holds already is not one too many
        conn.until("state", id="b")
        conn.send({"type": "ack", "id": "a"})
        conn.upload(third)
        conn.result(third)
        conn.send(a.header())
        conn.error("limit", "a")
        conn.send({"type": "cancel", "id": "b"})
        conn.upload(a)
        conn.result(a)

    def test_the_client_sends_more_pictures_than_the_limit(self):
        pictures = [c.Picture(bytes([i]) * 12, 2, 2, {"scale": 1, "codec": "raw"}, "n%d" % i) for i in range(7)]
        results = {}
        client = c.Client(self.command(), require_watchdog=False)
        try:
            self.assertEqual(client.process(pictures, lambda p, r: results.__setitem__(p.id, r.hi)), {})
        finally:
            client.close()
        self.assertEqual(results, {"n%d" % i: bytes([i]) * 12 for i in range(7)})
        self.assertEqual(self.held()[1], {})


class ResultBytes(Base):
    ARGS = ("--max-result-bytes", "1", "--fake-tile-ms", "50")

    def test_the_next_picture_waits_for_an_ack(self):
        a, b = Pic(8, 8, "a"), Pic(8, 8, "b")
        conn = self.hello()
        self.assertEqual(conn.welcome["limits"]["result_bytes"], 1)
        conn.upload(a)
        conn.upload(b)
        conn.result(a)
        time.sleep(1)
        conn.sync()
        self.assertEqual(conn.states()["b"]["state"], "queued")
        self.assertNotIn(("result", "b"), [(h["type"], h.get("id")) for h, _ in conn.seen])
        conn.send({"type": "ack", "id": "a"})
        conn.result(b)


class Flow(Base):
    def test_keeps_reading_while_writing(self):
        """A large result is waiting for a client that sends and does not read."""
        big, more = Pic(1100, 1100, "big", scale=4, low_bits=8), Pic(2000, 2000, "more")
        conn = self.hello()
        conn.upload(big)
        conn.sync()
        conn.close()
        self.wait_done(big)[0].close()
        lazy = self.open(reading=False)
        lazy.send({"type": "hello", "protocol": 1, "app": "test"})
        lazy.send({"type": "get", "id": "big", "parts": [0, 1, 2, 3, 4, 5, 6, 7, 8]})
        lazy.send(more.header())
        lazy.send(*more.part(0))  # 12 MB
        self.assertTrue(lazy.link.flush(30), "the worker stopped reading")
        lazy.link.start_reading()
        expected = {"big": big.expected(), "more": more.expected()}
        got = set()
        while len(got) < 10:
            header, data = lazy.next(60)
            self.assertNotEqual(header["type"], "error", header)
            if header["type"] == "result_part":
                pic = big if header["id"] == "big" else more
                lazy.result_part(pic, header, data, expected[pic.id])
                got.add((pic.id, header["index"]))
                if len([name for name, _ in got if name == "big"]) == 9 and pic is big:
                    lazy.send({"type": "ack", "id": "big"})  # whatever result_bytes is, `more` may run now

    def test_a_pong_passes_result_parts_that_wait(self):
        pic = Pic(1500, 1500, scale=2, low_bits=8)  # four parts, up to 24 MB each
        conn = self.hello()
        conn.upload(pic)
        conn.sync()
        conn.close()
        self.wait_done(pic)[0].close()
        lazy = self.open(reading=False)
        lazy.send({"type": "hello", "protocol": 1, "app": "test"})
        lazy.send({"type": "get", "id": pic.id, "parts": [0, 1, 2, 3]})
        time.sleep(1)
        lazy.send({"type": "ping", "n": 9})
        time.sleep(0.5)
        lazy.link.start_reading()
        order = []
        while order.count("result_part") < 4 or "pong" not in order:
            order.append(lazy.next(60)[0]["type"])
        self.assertLessEqual(order[:order.index("pong")].count("result_part"), 2, order)


class CommandLine(Base):
    def test_a_picture_file_to_png(self):
        source = os.path.join(self.dir, "in.png")
        rgb = bytes(range(256)) * 3
        Image.frombytes("RGB", (16, 16), rgb).save(source)
        out = os.path.join(self.dir, "out")
        for low_bits, codec in ((0, "webp"), (4, "raw")):
            result = subprocess.run(
                [sys.executable, CLIENT, "--no-watchdog-needed", "--scale", "2", "--low-bits", str(low_bits), "--codec", codec, "-o", out,
                 source, "--", *self.command()], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("MB/s", result.stderr)
        t = Pic(16, 16, scale=2, low_bits=0)
        t.rgb = rgb
        with Image.open(os.path.join(out, "in.x2.png")) as image:
            self.assertEqual(image.size, (32, 32))
            self.assertEqual(image.convert("RGB").tobytes(), t.expected()[0][0])
        with open(os.path.join(out, "in.x2.2.png"), "rb") as f:
            png = f.read()
        self.assertEqual(struct.unpack(">IIBB", png[16:26]), (32, 32, 16, 2))
        size = struct.unpack(">I", png[33:37])[0]
        rows = zlib.decompress(png[41:41 + size])
        first = struct.unpack(">6H", rows[1:13])  # the first pixel, twice: bytes 0, 1, 2 -> (b + 4.5 / 16) / 255
        self.assertEqual(first[:3], first[3:])
        self.assertEqual(first[:3], tuple(int((b + 4.5 / 16) / 255 * 65535 + 0.5) for b in (0, 1, 2)))
        self.assertEqual(self.held()[1], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
