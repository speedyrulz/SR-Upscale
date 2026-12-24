#!/usr/bin/env python3
"""Tests of the client's rules for not wasting money (PROTOCOL.md), against stub_worker.py and its faults.

    python3 src/worker/testclient/test_client.py

These test srup_client.py, not the worker, so they need no srup-worker.
"""
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import srup_client as c  # noqa: E402

STUB = os.path.join(HERE, "stub_worker.py")


class Stuck(AssertionError):
    pass


def stuck(*_):
    raise Stuck("the client neither finished nor gave up")


def picture(name, width=4, height=4):
    return c.Picture(bytes([ord(name[0]) % 256]) * (width * height * 3), width, height,
                     {"scale": 1, "low_bits": 0, "codec": "raw"}, name)


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="srup-c-")
        self.socket = os.path.join(self.dir, "s")
        self.log = os.path.join(self.dir, "log")
        self.watchdog = os.path.join(self.dir, "watchdog")
        self.server = None
        self.results = {}
        self.messages = []
        self.addCleanup(self.cleanup)
        signal.signal(signal.SIGALRM, stuck)  # a client that waits for ever must fail the test, not hang it
        signal.alarm(30)

    def cleanup(self):
        signal.alarm(0)
        self.stop_server()
        shutil.rmtree(self.dir, ignore_errors=True)

    def stop_server(self):
        if self.server:
            self.server.kill()
            self.server.wait()
            self.server = None

    def serve(self, *extra, word="ok"):
        self.stop_server()
        if os.path.exists(self.watchdog):
            os.remove(self.watchdog)
        if word is not None:
            with open(self.watchdog, "w") as f:
                f.write(word + "\n")
        self.server = subprocess.Popen([sys.executable, STUB, "serve", "--socket", self.socket, "--fake",
                                        "--watchdog-file", self.watchdog, "--stub-log", self.log, *extra])
        end = time.monotonic() + 10
        while True:
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.connect(self.socket)
                    return
                except OSError:
                    self.assertLess(time.monotonic(), end, "the stub does not listen")
                    time.sleep(0.02)

    def command(self):
        return [sys.executable, STUB, "connect", "--socket", self.socket]

    def client(self, **kwargs):
        client = c.Client(self.command(), log=self.messages.append,
                          **dict({"ping_seconds": 0.2, "reconnect_seconds": 20}, **kwargs))
        self.addCleanup(client.close)
        return client

    def store(self, pic, result):
        self.assertNotIn(pic.id, self.results, "a result was delivered twice")
        self.assertEqual(result.hi, pic.rgb)
        self.results[pic.id] = result

    def run_pictures(self, names, **kwargs):
        return self.client(**kwargs).process([picture(n) for n in names], self.store)

    def gives_up(self, code, names, **kwargs):
        with self.assertRaises(c.GiveUp) as caught:
            self.run_pictures(names, **kwargs)
        self.assertEqual(caught.exception.code, code, self.messages)

    def events(self):
        with open(self.log) as f:
            return [line.split() for line in f]

    def received(self, kind, name=None):
        return [e for e in self.events() if e[0] == "recv" and e[1] == kind and name in (None, e[2])]

    def held(self):
        """The ids the worker holds, asked on a connection of its own."""
        client = self.client()
        try:
            return sorted(s["id"] for s in client.connect()["pictures"])
        finally:
            client.close()


class Leftovers(Base):
    def test_cancelled_before_load(self):
        self.serve("--max-pictures", "3")
        other = c.Link(self.command())
        try:
            other.send({"type": "hello", "protocol": 1, "app": "earlier run"})
            other.send(dict(c.LOAD_DEFAULTS, type="load"))
            for name in ("left1", "left2", "left3"):
                other.send(picture(name).header())
            other.send({"type": "ping", "n": 1})
            while other.recv(10)[0]["type"] != "pong":
                pass
        finally:
            other.close()
        before = len(self.events())
        self.assertEqual(self.run_pictures(["mine"]), {})
        ours = [(e[1], e[2]) for e in self.events()[before:] if e[0] == "recv" and e[1] != "ping"]
        self.assertEqual(ours[0][0], "hello")
        self.assertEqual(sorted(ours[1:4]), [("cancel", "left1"), ("cancel", "left2"), ("cancel", "left3")])
        self.assertEqual(ours[4][0], "load")
        self.assertEqual(list(self.results), ["mine"])
        self.assertEqual(self.held(), [])


class Limit(Base):
    def test_refused_with_nothing_of_our_own_is_a_failure(self):
        self.serve("--stub-enforce-pictures", "0")
        started = time.monotonic()
        self.gives_up("limit", ["a", "b", "c"])
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(self.received("picture_part"), [])

    def test_refused_with_pictures_of_our_own_waits_for_one_to_end(self):
        self.serve("--stub-enforce-pictures", "1")
        self.assertEqual(self.run_pictures(["a", "b", "c", "d"]), {})
        self.assertEqual(sorted(self.results), ["a", "b", "c", "d"])
        for name in "abcd":  # refused ones sent no part until accepted
            self.assertEqual(len(self.received("picture_part", name)), 1, name)


class PartsAfterState(Base):
    def test_no_part_leaves_before_the_reply(self):
        self.serve("--stub-state-delay-ms", "300")
        self.assertEqual(self.run_pictures(["a", "b"]), {})
        events = self.events()
        for name in "ab":
            replied = events.index(["sent", "state", name])
            parts = [i for i, e in enumerate(events) if e[:3] == ["recv", "picture_part", name]]
            self.assertTrue(parts)
            self.assertGreater(min(parts), replied, name)

    def test_a_refused_part_is_sent_again_by_its_index(self):
        self.serve("--stub-reject-part", "a:1")
        pic = c.Picture(bytes(2049 * 2 * 3), 2049, 2, {"scale": 1, "low_bits": 0, "codec": "raw"}, "a")
        self.assertEqual(self.client().process([pic], self.store), {})
        self.assertEqual(sorted(e[3] for e in self.received("picture_part", "a")), ["0", "1", "1"])
        self.assertEqual(len(self.received("picture", "a")), 1)


class NoProgress(Base):
    def test_pongs_are_not_progress(self):
        self.serve("--stub-hang-on", "b")
        client = self.client(no_progress_seconds=2)
        started = time.monotonic()
        with self.assertRaises(c.GiveUp) as caught:
            client.process([picture(n) for n in "abc"], self.store)
        self.assertEqual(caught.exception.code, "no_progress")
        took = time.monotonic() - started
        self.assertGreater(took, 1.9)
        self.assertLess(took, 8)
        self.assertGreater(len(self.received("ping")), 3)
        self.assertEqual((list(self.results), client.stored), (["a"], {"a"}))

    def test_what_advances_keeps_it_going(self):
        self.serve("--fake-tile-ms", "900")
        started = time.monotonic()
        self.assertEqual(self.run_pictures("abcd", no_progress_seconds=2), {})
        self.assertGreater(time.monotonic() - started, 3)  # longer than the limit, one step at a time
        self.assertEqual(len(self.results), 4)

    def test_done_results_are_fetched_before_giving_up(self):
        self.serve("--stub-silent", "a", "--stub-hang-on", "b")
        self.gives_up("no_progress", ["a", "b"], no_progress_seconds=1.5)
        self.assertEqual(list(self.results), ["a"])
        self.assertTrue(self.received("get", "a"))
        self.assertTrue(self.received("ack", "a"))


class Failures(Base):
    def test_device_lost_fetches_what_is_done_first(self):
        self.serve("--stub-silent", "a", "--stub-device-lost-on", "b")
        self.gives_up("device_lost", ["a", "b", "c"])
        self.assertEqual(list(self.results), ["a"])
        self.assertTrue(self.received("get", "a"))
        self.assertEqual(self.received("get", "b") + self.received("get", "c"), [])

    def test_one_restart_is_survived(self):
        self.serve("--stub-restart-on", "b:1")
        self.assertEqual(self.run_pictures("abc"), {})
        self.assertEqual(sorted(self.results), ["a", "b", "c"])

    def test_a_picture_that_ends_the_worker_gets_two_attempts(self):
        self.serve("--stub-restart-on", "b")
        failed = self.run_pictures("abc")
        self.assertEqual({k: v[0] for k, v in failed.items()}, {"b": "worker_restarted"}, self.messages)
        self.assertEqual(sorted(self.results), ["a", "c"])
        self.assertEqual(len(self.received("picture_part", "b")), 2)


class Watchdog(Base):
    def test_anything_but_ok_is_not_used(self):
        for word in ("no_key", "failing", None):
            with self.subTest(word=word):
                self.serve(word=word)
                before = len(self.events()) if os.path.exists(self.log) else 0
                self.gives_up("watchdog", ["a"])
                kinds = {e[1] for e in self.events()[before:]}
                self.assertFalse(kinds & {"load", "picture", "picture_part"}, kinds)

    def test_it_can_be_waived_for_a_local_worker(self):
        self.serve(word=None)
        self.assertEqual(self.run_pictures(["a"], require_watchdog=False), {})

    def test_turning_bad_during_a_run_fetches_what_is_done_first(self):
        self.serve("--stub-silent", "a", "--stub-cut-on", "b", "--fake-tile-ms", "3000")  # b is far from done at the cut
        self.gives_up("watchdog", ["a", "b"])
        self.assertEqual(list(self.results), ["a"])


class CommandLine(Base):
    def run_client(self, *options):
        source = os.path.join(self.dir, "in.ppm")
        with open(source, "wb") as f:
            f.write(b"P6 2 2 255\n" + bytes(12))
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "srup_client.py"), "--low-bits", "0", "--codec", "raw",
             "--input-codec", "raw", "--scale", "1", "-o", os.path.join(self.dir, "out"), *options, source, "--",
             *self.command()], capture_output=True, text=True, timeout=30)

    def test_no_watchdog_and_no_progress_say_to_destroy_the_machine(self):
        self.serve("--fake-tile-ms", "60000", word=None)
        for options, code in (([], "watchdog"),
                              (["--no-watchdog-needed", "--no-progress-seconds", "1"], "no_progress")):
            result = self.run_client(*options)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("stopped: %s:" % code, result.stderr)
            self.assertIn("DESTROY THE MACHINE", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
