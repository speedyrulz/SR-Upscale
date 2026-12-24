#!/usr/bin/env python3
"""Tests of srup-watchdog and srup-start: a fake vast.ai API on localhost, limits of a few seconds instead of minutes.

    python3 src/worker/container/test_watchdog.py

Needs Linux with bash, curl and flock. Nothing outside temporary folders is touched and no real API is called.
"""
import http.server
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
WATCHDOG = os.path.join(HERE, "srup-watchdog")
KEY = "secretkey-0123456789abcdef0123456789abcdef"
ID = "4242"

# Every bash script a test starts gets this "kill": a mistake in a test or in a script must not signal PID 1 here.
NO_KILL_1 = r"""
kill() {
    local a
    for a in "$@"; do
        if [ "$a" = 1 ]; then echo "blocked: kill $*" >>"$SRUP_TEST_BLOCKED"; return 0; fi
    done
    builtin kill "$@"
}
"""


class FakeApi:
    """Records DELETE requests in `requests` and PUT requests in `puts`. `replies` answer the DELETEs in turn as
    (status, body); after them, a success."""

    def __init__(self, port=0, replies=(), delay=0.0):
        self.requests = []
        self.puts = []
        self.bodies = []  # (Content-Type, body) of every request
        self.replies = list(replies)
        self.delay = delay
        api = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_DELETE(self):
                self.answer(api.requests)

            def do_PUT(self):
                self.answer(api.puts)

            def answer(self, record):
                sent = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                api.bodies.append((self.headers.get("Content-Type"), sent))
                record.append((time.monotonic(), self.command, self.path, self.headers.get("Authorization")))
                time.sleep(api.delay)
                reply = api.replies.pop(0) if api.replies and record is api.requests else (200, '{"success": true}')
                status, body = reply
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.server.handle_error = lambda *args: None  # a watchdog killed by its test leaves a broken pipe
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(condition, timeout, what):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out after %s s waiting for %s" % (timeout, what))


def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def processes(marker):
    """(pid, command line) of every live process whose environment holds `marker`."""
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/environ" % name, "rb") as f:
                if marker.encode() not in f.read():
                    continue
            with open("/proc/%s/cmdline" % name, "rb") as f:
                cmdline = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        if cmdline:
            found.append((int(name), cmdline))
    return found


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="srup-wd-")
        self.state = os.path.join(self.dir, "state")
        self.run_dir = os.path.join(self.dir, "run")
        os.mkdir(self.state)
        os.mkdir(self.run_dir)
        self.contact = os.path.join(self.run_dir, "contact")
        self.output = os.path.join(self.dir, "watchdog.out")
        self.blocked = os.path.join(self.dir, "blocked")
        with open(os.path.join(self.dir, "bashenv"), "w") as f:
            f.write(NO_KILL_1)
        self.marker = "SRUP_TEST_ID=" + uuid.uuid4().hex
        self.children = []
        self.apis = []
        self.expect_blocked = False

    def tearDown(self):
        for child in self.children:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except OSError:
                pass
            child.wait()
        for pid, _ in processes(self.marker):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        for api in self.apis:
            api.close()
        blocked = read(self.blocked)
        shutil.rmtree(self.dir, ignore_errors=True)
        if not self.expect_blocked:
            self.assertEqual(blocked, "", "a script tried to signal PID 1")

    def api(self, **kwargs):
        api = FakeApi(**kwargs)
        self.apis.append(api)
        return api

    def env(self, url, **extra):
        env = {
            "PATH": os.environ["PATH"],
            "BASH_ENV": os.path.join(self.dir, "bashenv"),
            "SRUP_TEST_BLOCKED": self.blocked,
            self.marker.split("=")[0]: self.marker.split("=")[1],
            "CONTAINER_ID": ID,
            "CONTAINER_API_KEY": KEY,
            "SRUP_STATE_DIR": self.state,
            "SRUP_RUN_DIR": self.run_dir,
            "SRUP_WATCHDOG_API_URL": url,
            "SRUP_WATCHDOG_MINUTE_SECONDS": "1",
            "SRUP_WATCHDOG_TICK_MS": "200",
            "SRUP_WATCHDOG_BACKOFF_MS": "100",
            "SRUP_WATCHDOG_ENV_FILE": os.path.join(self.dir, "no-environment"),
            "SRUP_WATCHDOG_PROC_ENVIRON": os.path.join(self.dir, "no-environ"),
            "SRUP_MAX_MINUTES": "60",
            "SRUP_IDLE_MINUTES": "60",
            "SRUP_FIRST_CONTACT_MINUTES": "60",
        }
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def start(self, env):
        out = open(self.output, "ab")
        child = subprocess.Popen(["bash", WATCHDOG], env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                 start_new_session=True)
        out.close()
        self.children.append(child)
        return child

    def stop(self, child):
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()

    def log(self):
        return read(self.output)

    def touch(self, offset=0.0):
        with open(self.contact, "a"):
            pass
        now = time.time() + offset
        os.utime(self.contact, (now, now))

    def keep_touching(self, seconds, api):
        """Touches the contact file for `seconds`; fails if the API is called meanwhile."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.touch()
            time.sleep(0.25)
            self.assertEqual(api.requests, [], self.log())

    def preseed(self, start_ago, **state):
        with open(os.path.join(self.state, "start"), "w") as f:
            f.write("%d\n" % (time.time() - start_ago))
        if state:
            with open(os.path.join(self.state, "state"), "w") as f:
                f.writelines("%s=%s\n" % item for item in state.items())

    def first_request(self, api, timeout=10):
        wait_for(lambda: api.requests, timeout, "a DELETE request\n" + self.log())
        return api.requests[0]

    def assert_key_not_logged(self):
        self.assertNotIn(KEY, self.log())
        for root, _, files in os.walk(self.dir):
            for name in files:
                self.assertNotIn(KEY, read(os.path.join(root, name)), name)


class Triggers(Base):
    def test_hard_limit_although_contact_continues(self):
        api = self.api()
        started = time.monotonic()
        self.start(self.env(api.url, SRUP_MAX_MINUTES="4", SRUP_IDLE_MINUTES="5"))
        self.keep_touching(1.8, api)
        while not api.requests and time.monotonic() - started < 10:
            self.touch()
            time.sleep(0.25)
        when, method, path, auth = self.first_request(api)
        self.assertGreater(when - started, 1.8)  # whole seconds: at 1 s to the minute, up to 2 s early
        self.assertLess(when - started, 7)
        self.assertEqual((method, path, auth), ("DELETE", "/api/v0/instances/%s/" % ID, "Bearer " + KEY))
        wait_for(lambda: "HTTP 200" in self.log(), 3, "the status in the log")
        self.assertIn("time limit of 4 minutes reached", self.log())
        self.assert_key_not_logged()

    def test_idle(self):
        api = self.api()
        self.start(self.env(api.url, SRUP_IDLE_MINUTES="5", SRUP_FIRST_CONTACT_MINUTES="4"))
        self.keep_touching(6, api)
        last = time.monotonic()
        when = self.first_request(api)[0]
        self.assertGreater(when - last, 3.0)
        self.assertLess(when - last, 8)
        self.assertIn("no contact for 5 minutes", self.log())

    def test_no_first_contact(self):
        api = self.api()
        started = time.monotonic()
        self.start(self.env(api.url, SRUP_FIRST_CONTACT_MINUTES="3", SRUP_IDLE_MINUTES="5"))
        when = self.first_request(api)[0]
        self.assertGreater(when - started, 0.9)
        self.assertLess(when - started, 6)
        self.assertIn("no first contact within 3 minutes", self.log())

    def test_a_contact_ends_the_first_contact_limit(self):
        api = self.api()
        self.start(self.env(api.url, SRUP_FIRST_CONTACT_MINUTES="2", SRUP_IDLE_MINUTES="20"))
        time.sleep(0.5)
        self.touch()
        time.sleep(3.5)
        self.assertEqual(api.requests, [], self.log())


class Retries(Base):
    def fire_at_once(self, url, **extra):
        self.preseed(start_ago=100)
        return self.start(self.env(url, **extra))

    def test_500_and_429_then_success(self):
        api = self.api(replies=[(500, "oops"), (429, "slow down")])
        self.fire_at_once(api.url)
        wait_for(lambda: "destroy accepted (HTTP 200)" in self.log(), 8, "success")
        log = self.log()
        self.assertLess(log.index("HTTP 500"), log.index("HTTP 429"))
        self.assertGreaterEqual(len(api.requests), 3)
        self.assert_key_not_logged()

    def test_connection_refused_then_the_server_comes_back(self):
        port = free_port()
        self.fire_at_once("http://127.0.0.1:%d" % port)
        wait_for(lambda: "destroy failed (HTTP 000, curl exit 7)" in self.log(), 8, "the refusal in the log")
        api = self.api(port=port)
        self.first_request(api)
        wait_for(lambda: "destroy accepted (HTTP 200)" in self.log(), 5, "success")
        self.assert_key_not_logged()

    def test_success_false_is_retried_and_404_is_accepted(self):
        api = self.api(replies=[(200, '{"success": false}'), (404, '{"success": false}')])
        self.fire_at_once(api.url)
        wait_for(lambda: "destroy accepted (HTTP 404)" in self.log(), 8, "the 404")
        self.assertIn("destroy failed (HTTP 200, curl exit 100)", self.log())
        # it keeps asking for as long as the machine is up
        wait_for(lambda: len(api.requests) >= 3, 5, "another request after the success")

    def test_401_is_retried_for_ever(self):
        api = self.api(replies=[(401, "no")] * 4)
        self.fire_at_once(api.url)
        wait_for(lambda: len(api.requests) >= 5, 10, "five requests")


class Settings(Base):
    def config(self, env):
        out = subprocess.run(["bash", WATCHDOG, "--print-config"], env=env, capture_output=True, text=True, timeout=10,
                             check=True)
        self.assertNotIn(KEY, out.stdout + out.stderr)
        return dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line and ": " not in line)

    def test_invalid_values_give_the_defaults(self):
        for bad in ("", "abc", "0", "00", "-5", "1.5", "10081", "999999999999999999999", " 10", "10 ", "1e3", "0x10",
                    "$(id)", "a[$(id)]", "inf", "none", "unlimited"):
            with self.subTest(value=bad):
                c = self.config(self.env("http://127.0.0.1:1", SRUP_MAX_MINUTES=bad, SRUP_IDLE_MINUTES=bad,
                                         SRUP_FIRST_CONTACT_MINUTES=bad))
                self.assertEqual((c["max_minutes"], c["idle_minutes"], c["first_contact_minutes"]), ("240", "15", "30"))

    def test_missing_values_give_the_defaults_and_valid_ones_count(self):
        c = self.config(self.env("http://127.0.0.1:1", SRUP_MAX_MINUTES=None, SRUP_IDLE_MINUTES=None,
                                 SRUP_FIRST_CONTACT_MINUTES=None))
        self.assertEqual((c["max_minutes"], c["idle_minutes"], c["first_contact_minutes"]), ("240", "15", "30"))
        c = self.config(self.env("http://127.0.0.1:1", SRUP_MAX_MINUTES="08", SRUP_IDLE_MINUTES="5",
                                 SRUP_FIRST_CONTACT_MINUTES="1"))
        self.assertEqual((c["max_minutes"], c["idle_minutes"], c["first_contact_minutes"]), ("8", "5", "1"))
        for short in ("1", "4"):  # an idle limit under 5 minutes would destroy a machine in use
            self.assertEqual(self.config(self.env("http://127.0.0.1:1", SRUP_IDLE_MINUTES=short))["idle_minutes"], "15")

    def test_an_invalid_limit_still_limits(self):
        api = self.api()
        self.preseed(start_ago=237)
        self.touch()
        self.start(self.env(api.url, SRUP_MAX_MINUTES="0", SRUP_IDLE_MINUTES="600"))
        self.first_request(api)
        self.assertIn("time limit of 240 minutes reached", self.log())

    def test_environment_file_and_pid_1_environment(self):
        env_file = os.path.join(self.dir, "environment")
        with open(env_file, "w") as f:
            f.write('PATH="/usr/bin"\nCONTAINER_API_KEY="old"\nexport CONTAINER_API_KEY="%s"\r\nSRUP_MAX_MINUTES=7\n' % KEY)
        proc_env = os.path.join(self.dir, "environ")
        with open(proc_env, "wb") as f:
            f.write(b"HOME=/root\0CONTAINER_ID=%s\0SRUP_IDLE_MINUTES=9\0SRUP_MAX_MINUTES=99\0" % ID.encode())
        env = self.env("http://127.0.0.1:1", CONTAINER_ID=None, CONTAINER_API_KEY=None, SRUP_MAX_MINUTES=None,
                       SRUP_IDLE_MINUTES=None, SRUP_WATCHDOG_ENV_FILE=env_file, SRUP_WATCHDOG_PROC_ENVIRON=proc_env)
        c = self.config(env)
        self.assertEqual((c["container_id"], c["key"], c["max_minutes"], c["idle_minutes"]), (ID, "present", "7", "9"))

        api = self.api()
        self.preseed(start_ago=100)
        self.start(dict(env, SRUP_WATCHDOG_API_URL=api.url))
        self.assertEqual(self.first_request(api)[2:], ("/api/v0/instances/%s/" % ID, "Bearer " + KEY))
        self.assertNotIn(KEY, self.log())

    def test_a_container_id_that_is_not_a_number_is_not_used(self):
        c = self.config(self.env("http://127.0.0.1:1", CONTAINER_ID="1/../2"))
        self.assertEqual(c["container_id"], "missing")

    def test_a_key_with_quotes_and_backslashes_arrives_unchanged(self):
        key = 'a"b\\c d\\n'
        api = self.api()
        self.preseed(start_ago=100)
        self.start(self.env(api.url, CONTAINER_API_KEY=key))
        self.assertEqual(self.first_request(api)[3], "Bearer " + key)

    def test_the_api_override_accepts_only_localhost(self):
        for url in ("http://example.com", "https://localhost", "http://localhost.evil.example",
                    "http://127.0.0.1.evil.example", "http://127.0.0.1@evil.example",
                    "http://localhost:80@evil.example", "http://evil.example/http://localhost", "localhost:80",
                    "http://[::1]:1", "http://127.0.0.1:1\nhttp://evil.example"):
            with self.subTest(url=url):
                c = self.config(self.env(url))
                self.assertEqual(c["api"], "https://console.vast.ai")
        for url in ("http://127.0.0.1:1234", "http://localhost", "http://localhost:8/base"):
            self.assertEqual(self.config(self.env(url))["api"], url)

    def test_with_a_rejected_override_the_test_switches_are_off_and_the_real_url_is_used(self):
        # A curl that only records what it is given stands in for the real one; no request leaves the machine.
        fake = os.path.join(self.dir, "fakebin")
        os.mkdir(fake)
        record = os.path.join(self.dir, "curl-record")
        with open(os.path.join(fake, "curl"), "w") as f:
            f.write('#!/bin/sh\nprintf "ARGS %%s\\n" "$*" >>"%s"\ncat >>"%s.stdin"\nprintf 200\n' % (record, record))
        os.chmod(os.path.join(fake, "curl"), 0o755)
        env = self.env("http://example.com", PATH=fake + ":" + os.environ["PATH"], SRUP_MAX_MINUTES="240",
                       SRUP_FIRST_CONTACT_MINUTES="240", https_proxy="http://127.0.0.1:1")
        self.preseed(start_ago=300)  # past the limit only if a "minute" were one second
        child = self.start(env)
        time.sleep(1.5)
        self.assertEqual(read(record), "", self.log())
        self.stop(child)
        os.remove(os.path.join(self.state, "state"))
        self.preseed(start_ago=240 * 60 + 5)
        self.start(env)
        wait_for(lambda: "destroy accepted" in self.log(), 15, "the request")
        args = read(record)
        self.assertIn("https://console.vast.ai/api/v0/instances/%s/" % ID, args)
        self.assertNotIn(KEY, args)
        self.assertNotIn("-w @", args)
        self.assertIn('header = "Authorization: Bearer %s"' % KEY, read(record + ".stdin"))


class NoKey(Base):
    def sleeper(self, name):
        child = subprocess.Popen(["bash", "-c", 'exec -a "$0" sleep 60', name], start_new_session=True)
        self.children.append(child)
        return child

    def test_the_worker_and_the_container_are_stopped(self):
        for missing in ("CONTAINER_API_KEY", "CONTAINER_ID"):
            with self.subTest(missing=missing):
                api = self.api()
                worker = self.sleeper("srup-worker")
                init = self.sleeper("init")
                with open(os.path.join(self.run_dir, "worker.pid"), "w") as f:
                    f.write("%d\n" % worker.pid)
                child = self.start(self.env(api.url, SRUP_MAX_MINUTES="2", SRUP_WATCHDOG_INIT_PID=str(init.pid),
                                            **{missing: None}))
                wait_for(lambda: "CANNOT BE DESTROYED" in self.log(), 3, "the warning at the start")
                self.assertIsNone(worker.poll())
                wait_for(lambda: worker.poll() is not None and init.poll() is not None, 8, "both to end\n" + self.log())
                self.assertTrue(os.path.exists(os.path.join(self.run_dir, "stop")))
                self.assertIn("CANNOT DESTROY THIS MACHINE", self.log())
                self.assertEqual(api.requests, [])
                self.assertIsNone(child.poll())
                self.stop(child)
                os.remove(os.path.join(self.state, "state"))
                os.remove(os.path.join(self.state, "start"))

    def test_an_unrelated_process_in_the_pid_file_is_left_alone(self):
        other = self.sleeper("unrelated")
        with open(os.path.join(self.run_dir, "worker.pid"), "w") as f:
            f.write("%d\n" % other.pid)
        self.preseed(start_ago=100)
        self.start(self.env("http://127.0.0.1:1", CONTAINER_API_KEY=None, SRUP_WATCHDOG_INIT_PID=None))
        wait_for(lambda: os.path.exists(os.path.join(self.run_dir, "stop")), 5, "the fallback")
        time.sleep(1.5)
        self.assertIsNone(other.poll())


class Persistence(Base):
    def test_a_restart_does_not_start_the_limit_again(self):
        api = self.api()
        started = time.monotonic()
        env = self.env(api.url, SRUP_MAX_MINUTES="5")
        child = self.start(env)
        time.sleep(3)
        start_file = read(os.path.join(self.state, "start"))
        self.stop(child)
        self.assertEqual(api.requests, [])
        self.start(env)
        when = self.first_request(api)[0]
        self.assertLess(when - started, 7)  # 8 s or more if the restart had started again
        self.assertEqual(read(os.path.join(self.state, "start")), start_file)

    def test_the_time_the_watchdog_was_not_running_counts(self):
        api = self.api()
        self.preseed(start_ago=1000, elapsed=3, contacted=1, contact_at=3)
        self.start(self.env(api.url))
        self.first_request(api, timeout=3)

    def test_a_reached_limit_stays_reached(self):
        api = self.api()
        env = self.env(api.url, SRUP_IDLE_MINUTES="5")
        self.touch()
        child = self.start(env)
        self.first_request(api)
        self.stop(child)
        count = len(api.requests)
        self.touch()
        self.start(env)
        wait_for(lambda: len(api.requests) > count, 3, "a request after the restart")

    def test_a_contact_is_remembered_when_the_contact_file_is_gone(self):
        api = self.api()
        env = self.env(api.url, SRUP_IDLE_MINUTES="30", SRUP_FIRST_CONTACT_MINUTES="3")
        self.touch()
        child = self.start(env)
        time.sleep(1)
        self.stop(child)
        os.remove(self.contact)
        self.start(env)
        time.sleep(3.5)
        self.assertEqual(api.requests, [], self.log())

    def test_a_clock_set_back_gives_no_time(self):
        api = self.api()
        self.preseed(start_ago=-10000, elapsed=4)  # the start is "in the future"
        self.start(self.env(api.url, SRUP_MAX_MINUTES="6"))
        self.first_request(api, timeout=5)
        self.assertIn("time limit", self.log())

    def test_a_contact_file_dated_in_the_future_still_ages(self):
        api = self.api()
        self.touch(offset=10000)
        self.start(self.env(api.url, SRUP_IDLE_MINUTES="5"))
        self.first_request(api, timeout=9)
        self.assertIn("no contact for 5 minutes", self.log())

    def test_a_damaged_start_file_does_not_start_the_limit_again(self):
        api = self.api()
        path = os.path.join(self.state, "start")
        with open(path, "w") as f:
            f.write("garbage\n")
        old = time.time() - 1000
        os.utime(path, (old, old))
        self.start(self.env(api.url))
        self.first_request(api, timeout=3)

    def test_a_damaged_state_file_is_survived(self):
        api = self.api()
        self.preseed(start_ago=0, elapsed="x[$(id)]", last_uptime="-1", contacted="yes", contact_at="")
        self.start(self.env(api.url, SRUP_MAX_MINUTES="3"))
        self.first_request(api, timeout=7)


class Clock(Base):
    def set_clock(self, offset):
        path = os.path.join(self.dir, "clock")
        with open(path + ".tmp", "w") as f:
            f.write("%d\n" % offset)
        os.replace(path + ".tmp", path)
        return path

    def clock_env(self, url, **extra):
        return self.env(url, SRUP_WATCHDOG_CLOCK_FILE=self.set_clock(0), **extra)

    def test_a_clock_correction_while_running_trips_no_limit(self):
        api = self.api()
        env = self.clock_env(api.url, SRUP_MAX_MINUTES="30", SRUP_IDLE_MINUTES="20", SRUP_FIRST_CONTACT_MINUTES="30")
        self.touch()
        child = self.start(env)
        time.sleep(1)
        self.set_clock(100000)
        time.sleep(2)
        self.assertEqual(api.requests, [], self.log())
        self.stop(child)  # and after a restart only the time it was not running counts
        self.start(env)
        time.sleep(2)
        self.assertEqual(api.requests, [], self.log())

    def test_the_idle_time_is_not_measured_by_the_wall_clock(self):
        api = self.api()
        self.start(self.clock_env(api.url, SRUP_IDLE_MINUTES="5", SRUP_MAX_MINUTES="30"))
        self.set_clock(-100000)  # set back: the contact file's time is now far in the "future"
        time.sleep(0.5)
        self.touch()
        touched = time.monotonic()
        when = self.first_request(api, timeout=9)[0]
        self.assertGreater(when - touched, 3)
        self.assertIn("no contact for 5 minutes", self.log())

    def test_a_contact_made_while_not_running_counts_with_its_age(self):
        api = self.api()
        self.preseed(start_ago=30, elapsed=30, contacted=1, contact_at=30, saved_wall=int(time.time()))
        self.touch(offset=-100)
        self.start(self.env(api.url, SRUP_IDLE_MINUTES="20", SRUP_MAX_MINUTES="600"))
        self.first_request(api, timeout=3)
        self.assertIn("no contact for 20 minutes", self.log())


class Failing(Base):
    def status(self):
        return read(os.path.join(self.run_dir, "watchdog")).strip()

    def age_of_status(self):
        return time.time() - os.stat(os.path.join(self.run_dir, "watchdog")).st_mtime

    def test_the_state_word(self):
        self.start(self.env("http://127.0.0.1:1"))
        wait_for(lambda: self.status() == "ok", 3, "ok")
        for _ in range(8):  # rewritten all the time
            time.sleep(0.25)
            self.assertLess(self.age_of_status(), 1.5)

    def test_the_state_word_without_a_key(self):
        self.start(self.env("http://127.0.0.1:1", CONTAINER_API_KEY=None, SRUP_WATCHDOG_INIT_PID=None))
        wait_for(lambda: self.status() == "no_key", 3, "no_key")

    def test_the_state_word_while_destroying_and_delete_has_a_body(self):
        api = self.api(replies=[(403, "no")])
        self.preseed(start_ago=100)
        self.start(self.env(api.url, SRUP_WATCHDOG_BACKOFF_MS="3000"))
        self.first_request(api)
        wait_for(lambda: self.status() == "failing", 3, "failing")
        for _ in range(8):  # also during the pause before the next attempt
            time.sleep(0.25)
            self.assertLess(self.age_of_status(), 1.5)
        wait_for(lambda: self.status() == "ok", 6, "ok again after a success")
        self.assertEqual(api.bodies[0], ("application/json", "{}"))
        self.assertEqual(api.puts, [])

    def test_after_10_minutes_of_failures_the_worker_is_stopped_and_so_is_the_instance(self):
        api = self.api(replies=[(403, "no")] * 1000)
        worker = subprocess.Popen(["bash", "-c", 'exec -a srup-worker sleep 60'], start_new_session=True)
        self.children.append(worker)
        with open(os.path.join(self.run_dir, "worker.pid"), "w") as f:
            f.write("%d\n" % worker.pid)
        self.preseed(start_ago=100)
        started = time.monotonic()
        env = self.env(api.url)
        child = self.start(env)
        time.sleep(7)
        self.assertEqual(api.puts, [])
        self.assertIsNone(worker.poll())
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "stop")))
        wait_for(lambda: api.puts, 9, "the request to stop\n" + self.log())
        self.assertGreater(api.puts[0][0] - started, 8)  # 10 "minutes"
        self.assertEqual(api.puts[0][1:], ("PUT", "/api/v0/instances/%s/" % ID, "Bearer " + KEY))
        self.assertIn(("application/json", '{"state": "stopped"}'), api.bodies)
        wait_for(lambda: worker.poll() is not None, 3, "the worker to end")
        self.assertTrue(os.path.exists(os.path.join(self.run_dir, "stop")))
        self.assertEqual(self.status(), "failing")
        count = len(api.requests)
        wait_for(lambda: len(api.requests) > count and len(api.puts) >= 2, 6, "both to go on")
        self.stop(child)  # a restart does not give it another 10 minutes
        count = len(api.puts)
        self.start(env)
        wait_for(lambda: len(api.puts) > count, 4, "a request to stop after the restart")
        self.assert_key_not_logged()


class Secrets(Base):
    def test_the_key_is_on_no_command_line(self):
        api = self.api(delay=2.0)
        self.preseed(start_ago=100)
        self.start(self.env(api.url))
        self.first_request(api)
        seen = processes(self.marker)
        self.assertTrue(any(os.path.basename(cmd.split()[0]) == "curl" for _, cmd in seen), "curl was not running: %r" % seen)
        for name in os.listdir("/proc"):
            if name.isdigit():
                try:
                    with open("/proc/%s/cmdline" % name, "rb") as f:
                        self.assertNotIn(KEY.encode(), f.read())
                except OSError:
                    pass
        wait_for(lambda: "destroy accepted" in self.log(), 5, "success")
        self.assert_key_not_logged()


FAKE_WORKER = r"""#!/bin/bash
# Stands in for srup-worker: records how it was started, then waits (or ends, or prints a lot).
d=$SRUP_TEST_DIR
if flock -n "$SRUP_RUN_DIR/watchdog.lock" true; then dog=no; else dog=yes; fi
printf 'pid=%s watchdog=%s key=%s args=%s\n' $$ "$dog" "${CONTAINER_API_KEY:-none}" "$*" >>"$d/worker-starts"
[[ -e $d/exit-at-once ]] && exit 3
if [[ -e $d/print-a-lot ]]; then
    line=$(printf '%04000d' 0)
    for ((i = 0; i < 1500; i++)); do echo "$line"; done
    echo done-printing
fi
exec -a srup-worker sleep 60
"""


class Start(Base):
    def setUp(self):
        super().setUp()
        self.bin = os.path.join(self.dir, "bin")
        os.mkdir(self.bin)
        for name in ("srup-start", "srup-watchdog"):
            shutil.copy(os.path.join(HERE, name), self.bin)
            os.chmod(os.path.join(self.bin, name), 0o755)
        with open(os.path.join(self.bin, "srup-worker"), "w") as f:
            f.write(FAKE_WORKER)
        os.chmod(os.path.join(self.bin, "srup-worker"), 0o755)
        self.logs = os.path.join(self.dir, "log")
        self.models = os.path.join(self.dir, "models")

    def start_env(self, url="http://127.0.0.1:1", **extra):
        return self.env(url, SRUP_TEST_DIR=self.dir, SRUP_LOG_DIR=self.logs, SRUP_MODELS_DIR=self.models, **extra)

    def srup_start(self, env):
        # capture_output: this would hang if a background process kept the caller's output open.
        return subprocess.run([os.path.join(self.bin, "srup-start")], env=env, capture_output=True, text=True,
                              timeout=15, stdin=subprocess.DEVNULL, start_new_session=True)

    def starts(self):
        return read(os.path.join(self.dir, "worker-starts")).splitlines()

    def running(self, part):
        return [(pid, cmd) for pid, cmd in processes(self.marker) if part in cmd]

    def test_runs_twice_safely_and_starts_the_watchdog_first(self):
        env = self.start_env()
        first = self.srup_start(env)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertIn("key=present", first.stdout)
        second = self.srup_start(env)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        wait_for(lambda: self.starts(), 5, "the worker")
        time.sleep(3)
        self.assertEqual(len(self.starts()), 1, self.starts())
        line = self.starts()[0]
        self.assertIn(" watchdog=yes ", line)
        self.assertIn(" key=none ", line)
        run = self.run_dir
        self.assertIn("args=serve --socket %s/worker.sock --models %s --contact-file %s/contact --watchdog-file "
                      "%s/watchdog" % (run, self.models, run, run), line)
        self.assertEqual(read(os.path.join(run, "watchdog")).strip(), "ok")
        self.assertTrue([c for _, c in self.running("srup-watchdog") if c.endswith("srup-watchdog")])
        self.assertIn("watching: limit 60 min", read(os.path.join(self.logs, "watchdog.log")))
        self.assertEqual(os.stat(run).st_mode & 0o777, 0o700)
        self.assertNotIn(KEY, first.stdout + second.stdout + read(os.path.join(self.logs, "watchdog.log")))

    def test_one_watchdog_after_many_concurrent_starts(self):
        env = self.start_env()
        outputs = [os.path.join(self.dir, "start-%d" % i) for i in range(6)]
        procs = []
        for path in outputs:
            with open(path, "w") as out:
                procs.append(subprocess.Popen([os.path.join(self.bin, "srup-start")], env=env, stdout=out, stderr=out,
                                              stdin=subprocess.DEVNULL, start_new_session=True))
        codes = [p.wait(timeout=20) for p in procs]
        self.assertEqual(codes, [0] * 6, [read(path) for path in outputs])
        time.sleep(3)
        self.assertEqual(len(self.starts()), 1, self.starts())
        # its subshells show the same command line, so only those that are not a child of another are counted
        dogs = [pid for pid, cmd in self.running("srup-watchdog") if cmd.endswith("bin/srup-watchdog")]
        self.assertEqual(len([pid for pid in dogs if parent(pid) not in dogs]), 1, self.running("srup-"))

    def test_without_a_running_watchdog_no_worker_is_started(self):
        with open(os.path.join(self.bin, "srup-watchdog"), "w") as f:
            f.write("#!/bin/bash\nexit 1\n")
        for result in (self.srup_start_without_watchdog(), self.foreground_until_it_ends()):
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn("THE WATCHDOG DID NOT START", result.stdout)
        time.sleep(1)
        self.assertEqual(self.starts(), [])

    def srup_start_without_watchdog(self):
        # its watchdog loop goes on trying, and in this test keeps nothing of the caller's open
        return subprocess.run([os.path.join(self.bin, "srup-start")], env=self.start_env(), capture_output=True,
                              text=True, timeout=30, stdin=subprocess.DEVNULL, start_new_session=True)

    def foreground_until_it_ends(self):
        # its watchdog loop keeps the caller's output open: in a container it ends with PID 1
        path = os.path.join(self.dir, "foreground.out")
        with open(path, "w") as out:
            child = subprocess.Popen([os.path.join(self.bin, "srup-start"), "--foreground"], env=self.start_env(),
                                     stdout=out, stderr=out, stdin=subprocess.DEVNULL, start_new_session=True)
        self.children.append(child)
        child.wait(timeout=30)
        return subprocess.CompletedProcess(child.args, child.returncode, read(path), "")

    def ssh_env(self, **extra):
        """A fake ssh-keygen and sshd; `events` records what they saw."""
        keys, tools = os.path.join(self.dir, "ssh"), os.path.join(self.dir, "tools")
        os.makedirs(keys, exist_ok=True)
        os.makedirs(tools, exist_ok=True)
        events = os.path.join(self.dir, "events")
        sshd = os.path.join(tools, "sshd-%s" % uuid.uuid4().hex[:8])  # its own name, at most 15 characters
        for path, text in (
                (os.path.join(tools, "ssh-keygen"),
                 'if flock -n "$SRUP_RUN_DIR/watchdog.lock" true; then dog=no; else dog=yes; fi\n'
                 'echo "keygen $* watchdog=$dog" >>"%s"\n: >"%s/ssh_host_ed25519_key"\n' % (events, keys)),
                # like the real one, it puts itself in the background
                (sshd, 'if [[ ${1:-} != -D ]]; then "$0" -D </dev/null >/dev/null 2>&1 & exit 0; fi\n'
                       'echo sshd >>"%s"\nsleep 30\n' % events)):
            with open(path, "w") as f:
                f.write("#!/bin/bash\n" + text)
            os.chmod(path, 0o755)
        env = self.start_env(PATH=tools + ":" + os.environ["PATH"], SRUP_SSH_KEY_DIR=keys, SRUP_SSHD=sshd, **extra)
        return env, keys, events, sshd

    def test_host_keys_are_made_after_the_watchdog_and_sshd_started_once(self):
        env, keys, events, sshd = self.ssh_env()
        self.assertEqual(self.srup_start(env).returncode, 0)
        wait_for(lambda: "sshd\n" in read(events), 5, "sshd")
        self.assertEqual(read(events).splitlines(), ["keygen -A watchdog=yes", "sshd"])
        os.remove(os.path.join(keys, "ssh_host_ed25519_key"))  # sshd runs: keys again, no second sshd
        self.assertEqual(self.srup_start(env).returncode, 0)
        time.sleep(0.5)
        self.assertEqual(read(events).splitlines(), ["keygen -A watchdog=yes", "sshd", "keygen -A watchdog=yes"])

    def test_with_host_keys_already_there_ssh_is_left_alone(self):
        env, keys, events, sshd = self.ssh_env()
        open(os.path.join(keys, "ssh_host_rsa_key"), "w").close()
        self.assertEqual(self.srup_start(env).returncode, 0)
        time.sleep(0.5)
        self.assertEqual(read(events), "")

    def test_a_dead_worker_is_started_again(self):
        self.srup_start(self.start_env())
        wait_for(lambda: self.starts(), 5, "the worker")
        first = int(self.starts()[0].split()[0].split("=")[1])
        killed = time.monotonic()
        os.kill(first, signal.SIGKILL)
        wait_for(lambda: len(self.starts()) == 2, 8, "a second start")
        self.assertGreater(time.monotonic() - killed, 1.5)

    def test_restarts_are_rate_limited(self):
        open(os.path.join(self.dir, "exit-at-once"), "w").close()
        self.srup_start(self.start_env())
        time.sleep(9)  # starts at about 0, 2 and 6 s
        self.assertIn(len(self.starts()), (2, 3))
        self.assertIn("starting it again in 4 s", read(os.path.join(self.logs, "worker.log")))

    def test_a_dead_watchdog_is_started_again(self):
        self.srup_start(self.start_env())

        def dogs():
            return [pid for pid, cmd in self.running("srup-watchdog") if cmd.endswith("bin/srup-watchdog")]

        before = wait_for(dogs, 5, "the watchdog")
        for pid in before:
            os.kill(pid, signal.SIGKILL)
        wait_for(lambda: set(dogs()) - set(before), 12, "a new watchdog")

    def test_without_a_key_the_worker_is_stopped_and_stays_stopped(self):
        init = subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.children.append(init)
        result = self.srup_start(self.start_env(CONTAINER_API_KEY=None, SRUP_MAX_MINUTES="4",
                                                SRUP_WATCHDOG_INIT_PID=str(init.pid)))
        wait_for(lambda: "NO CONTAINER_ID OR CONTAINER_API_KEY" in read(os.path.join(self.logs, "watchdog.log")), 5,
                 "the warning")
        self.assertIn("key=missing", result.stdout)
        wait_for(lambda: init.poll() is not None, 10, "the fallback")
        time.sleep(4)
        self.assertEqual(len(self.starts()), 1)
        self.assertEqual([c for _, c in self.running("sleep 60") if c.startswith("srup-worker")], [])

    def test_the_log_is_limited(self):
        open(os.path.join(self.dir, "print-a-lot"), "w").close()
        self.srup_start(self.start_env())
        log = os.path.join(self.logs, "worker.log")
        wait_for(lambda: "done-printing" in read(log), 40, "all 6 MB")
        self.assertTrue(os.path.exists(log + ".1"))
        for path in (log, log + ".1"):
            self.assertLess(os.path.getsize(path), 5 * 1024 * 1024 + 8192)

    def test_foreground_stays_and_ends_on_term(self):
        out = open(self.output, "ab")
        child = subprocess.Popen([os.path.join(self.bin, "srup-start"), "--foreground"], env=self.start_env(),
                                 stdout=out, stderr=out, stdin=subprocess.DEVNULL, start_new_session=True)
        out.close()
        self.children.append(child)
        wait_for(lambda: self.starts(), 5, "the worker")
        time.sleep(0.5)
        self.assertIsNone(child.poll())
        worker = int(self.starts()[0].split()[0].split("=")[1])
        child.terminate()
        self.assertEqual(child.wait(timeout=5), 0)
        wait_for(lambda: not alive(worker), 5, "the worker to end")
        self.assertIn("watching: limit", self.log())  # the container's own output shows the watchdog


def parent(pid):
    for line in read("/proc/%d/status" % pid).splitlines():
        if line.startswith("PPid:"):
            return int(line.split()[1])
    return 0


def alive(pid):
    status = read("/proc/%d/status" % pid)
    return bool(status) and "\nState:\tZ" not in status


if __name__ == "__main__":
    unittest.main(verbosity=2)
