"""Tests for bench/bench.py against a fake `splash serve`."""

import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = REPO_ROOT / "bench" / "bench.py"

spec = spec_from_file_location("bench_under_test", BENCH_PATH)
assert spec is not None and spec.loader is not None
bench = module_from_spec(spec)
spec.loader.exec_module(bench)

# A stand-in for `splash serve`: answers /ready, /v1/models, /status and
# non-streaming chat completions with llama-server-style timings, and exits on
# SIGINT as splash does at Ctrl+C. Each start appends its argv to CALLS.
FAKE_SPLASH = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import http.server, json, os, signal, sys, time
    argv = sys.argv[1:]
    with open(os.environ["CALLS"], "a") as f:
        f.write(json.dumps(argv) + "\\n")
    if argv[:1] == ["--version"]:
        print("splash 9.9.9-test"); sys.exit(0)
    model = argv[argv.index("--model") + 1]
    port = int(argv[argv.index("--port") + 1])
    rate = 40.0 if "Glimmer" in model else 190.0
    fault = os.environ.get("FAULT") if "Glimmer" in model else None
    if "PIDS" in os.environ:
        with open(os.environ["PIDS"], "a") as f:
            f.write(f"{os.getpid()}\\n")
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path == "/v1/models" and fault in ("cut-off", "cut-off error"):
                self.send_response(200 if fault == "cut-off" else 500)
                self.send_header("Content-Length", "99")
                self.end_headers(); self.wfile.write(b"{"); return
            if self.path == "/ready": self.send({"ready": True})
            elif self.path == "/v1/models": self.send({"data": [{"id": model}]})
            elif self.path == "/status": self.send({"model": model})
            else: self.send_error(404)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            settings = {k: v for k, v in body.items()
                        if k not in ("messages", "model", "max_tokens")}
            with open(os.environ["BODIES"], "a") as f:
                f.write(json.dumps(settings) + "\\n")
            content = body["messages"][0]["content"]
            if fault == "second-prompt" and content.endswith("] c"):
                self.send_error(500); return
            if fault in ("hang", "slow stop"):
                time.sleep(120)
            n = min(body["max_tokens"], 100)
            thought = 0 if body["reasoning_effort"] == "none" else n // 2
            prompt = len(body["messages"][0]["content"]) // 3
            self.send({
                "choices": [{"message": {"content": "x" * n}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": n, "prompt_tokens": prompt,
                          "completion_tokens_details": {"reasoning_tokens": thought}},
                "timings": {"prompt_n": prompt, "cache_n": 0, "prompt_ms": 50.0,
                            "prompt_per_second": prompt / 0.05,
                            "predicted_per_second": rate,
                            "draft_n": 60, "draft_n_accepted": 30},
                "metrics": {"speculation": {"cycles": 20}},
            })
    server = http.server.HTTPServer(("127.0.0.1", port), H)
    def stop(*a):
        if fault == "slow stop":
            open(os.environ["PIDS"] + ".stopping", "w").close()
            time.sleep(1)
        sys.exit(0)
    signal.signal(signal.SIGINT, stop)
    server.serve_forever()
    """
)


def free_port():
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def kill_recorded(path):
    if path.exists():
        for pid in path.read_text().split():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid), signal.SIGKILL)


def wait_until(check, timeout=30):
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


class BenchRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.splash = self.tmp / "splash"
        self.splash.write_text(
            FAKE_SPLASH.replace("/usr/bin/env python3", sys.executable)
        )
        self.splash.chmod(0o755)
        self.calls = self.tmp / "calls.jsonl"
        self.bodies = self.tmp / "bodies.jsonl"
        self.config = self.tmp / "models.json"
        self.config.write_text(
            json.dumps(
                {
                    "common_args": ["--idle-release", "30m"],
                    "models": [
                        {
                            "label": "qwen",
                            "model": "o/Qwen4-GGUF:3.5bpw",
                            "args": ["--x"],
                            "effort": "high",
                        },
                        {
                            "label": "glimmer",
                            "model": "u/Muse-Glimmer-GGUF:Q8_0",
                            "effort": "xhigh",
                        },
                    ],
                    "tuning": [
                        {
                            "label": "glimmer+act",
                            "model": "u/Muse-Glimmer-GGUF:Q8_0",
                            "args": ["--activations", "auto"],
                        }
                    ],
                }
            )
        )
        self.prompts = self.tmp / "prompts.json"
        self.prompts.write_text(
            json.dumps(
                {
                    "short": [
                        {"category": "prose", "text": "p"},
                        {"category": "code", "text": "c"},
                    ],
                    "long": [{"category": "long-1k", "tokens": 1000, "question": "q"}],
                }
            )
        )

    def bench_env(self, **extra):
        return dict(os.environ, CALLS=str(self.calls), BODIES=str(self.bodies), **extra)

    def run_args(self, out, *extra):
        return [
            "run",
            "--splash", str(self.splash),
            "--config", str(self.config),
            "--prompts", str(self.prompts),
            "--port", str(free_port()),
            "--out", str(out),
            "--rounds", "1",
            "--warmup", "0",
            "--settle", "0",
            *extra,
        ]  # fmt: skip

    def run_bench(self, *args, **extra):
        env = self.bench_env(**extra)
        return subprocess.run(
            [sys.executable, str(BENCH_PATH), *args],
            capture_output=True,
            text=True,
            env=env,
            cwd=self.tmp,
            timeout=120,
            check=False,
        )

    def test_run_rotates_models_and_reports(self):
        out = self.tmp / "out"
        result = self.run_bench(
            "run",
            "--splash", str(self.splash),
            "--config", str(self.config),
            "--prompts", str(self.prompts),
            "--port", str(free_port()),
            "--out", str(out),
            "--rounds", "2",
            "--warmup", "1",
            "--settle", "0",
        )  # fmt: skip
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        starts = [
            json.loads(line)
            for line in self.calls.read_text().splitlines()
            if "serve" in line
        ]
        models = [argv[argv.index("--model") + 1] for argv in starts]
        self.assertEqual(
            models,
            [
                "o/Qwen4-GGUF:3.5bpw",
                "u/Muse-Glimmer-GGUF:Q8_0",
                "u/Muse-Glimmer-GGUF:Q8_0",
                "o/Qwen4-GGUF:3.5bpw",
            ],
        )
        first = starts[0]
        self.assertIn("--offline", first)
        self.assertEqual(first[-3:], ["--idle-release", "30m", "--x"])
        self.assertEqual(first[first.index("--host") + 1], "127.0.0.1")

        rows = [
            json.loads(line)
            for line in (out / "requests.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(rows), 2 * 2 * 3)
        self.assertEqual({row["cached_tokens"] for row in rows}, {0})
        greedy = {"temperature": 0, "reasoning_effort": "none"}
        bodies = [json.loads(line) for line in self.bodies.read_text().splitlines()]
        self.assertEqual([body for body in bodies if body != greedy], [])
        self.assertFalse((out / "report.md").exists())  # run prints; `report` saves
        self.assertIn(
            "| Decode, all short prompts (tok/s) | 190.0 | 40.0 |", result.stdout
        )
        self.assertIn(
            "| Draft tokens per cycle, short prompts | 2.50 | 2.50 |", result.stdout
        )
        self.assertIn("| Draft acceptance, short prompts | 50% | 50% |", result.stdout)
        self.assertIn("Decode after long-1k prompt", result.stdout)

        saved = self.run_bench("report", str(out))
        self.assertEqual(saved.returncode, 0, saved.stderr)
        self.assertIn("splash 9.9.9-test", (out / "report.md").read_text())

        files = {path.name: path.read_bytes() for path in out.iterdir()}
        calls = self.calls.read_text()
        again = self.run_bench(
            "run",
            "--splash", str(self.splash),
            "--config", str(self.config),
            "--prompts", str(self.prompts),
            "--port", str(free_port()),
            "--out", str(out),
            "--rounds", "1",
            "--settle", "0",
        )  # fmt: skip
        self.assertEqual(again.returncode, 1, again.stdout)
        self.assertIn("already holds files", again.stderr)
        self.assertEqual(
            {path.name: path.read_bytes() for path in out.iterdir()}, files
        )
        self.assertEqual(self.calls.read_text(), calls)

    def test_recommended_sends_each_models_effort_and_leaves_sampling(self):
        common = [
            "run",
            "--splash", str(self.splash),
            "--config", str(self.config),
            "--prompts", str(self.prompts),
            "--port", str(free_port()),
            "--rounds", "1",
            "--warmup", "0",
            "--settle", "0",
            "--recommended",
        ]  # fmt: skip
        result = self.run_bench(*common, "--out", str(self.tmp / "recommended"))
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        bodies = [json.loads(line) for line in self.bodies.read_text().splitlines()]
        self.assertEqual(
            sorted(bodies, key=lambda body: body["reasoning_effort"]),
            [{"reasoning_effort": "high"}] * 3 + [{"reasoning_effort": "xhigh"}] * 3,
        )
        self.assertIn("each model's recommended effort", result.stdout)
        self.assertIn("| Reasoning tokens, short prompts | 50 | 50 |", result.stdout)

        refused = self.run_bench(
            *common, "--only", "glimmer+act", "--out", str(self.tmp / "no-effort")
        )
        self.assertEqual(refused.returncode, 1)
        self.assertIn("needs an effort for glimmer+act", refused.stderr)

    def test_prefetch_starts_each_model_once_online(self):
        result = self.run_bench(
            "prefetch",
            "--splash", str(self.splash),
            "--config", str(self.config),
            "--tuning",
            "--port", str(free_port()),
            "--out", str(self.tmp / "prefetch"),
        )  # fmt: skip
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        starts = [json.loads(line) for line in self.calls.read_text().splitlines()]
        self.assertEqual(len(starts), 2)
        self.assertTrue(all("--offline" not in argv for argv in starts))

    def test_refuses_a_port_already_in_use(self):
        port = free_port()
        env = dict(os.environ, CALLS=str(self.tmp / "other.jsonl"))
        other = subprocess.Popen(
            [str(self.splash), "serve", "--model", "x/y:z", "--port", str(port)],
            env=env,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            self.assertTrue(wait_until(lambda: bench.answering(base)), "no server")
            result = self.run_bench(
                "run",
                "--splash", str(self.splash),
                "--config", str(self.config),
                "--prompts", str(self.prompts),
                "--port", str(port),
                "--out", str(self.tmp / "busy"),
                "--rounds", "1",
            )  # fmt: skip
        finally:
            other.terminate()
            other.wait()
        self.assertEqual(result.returncode, 1)
        self.assertIn("already answers", result.stderr)

    def test_keep_going_skips_a_model_whose_reply_is_cut_off(self):
        for fault in ("cut-off", "cut-off error"):
            with self.subTest(fault):
                result = self.run_bench(
                    *self.run_args(self.tmp / fault, "--keep-going"), FAULT=fault
                )
                self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
                self.assertNotIn("Traceback", result.stderr)
                self.assertIn("glimmer failed", result.stderr)
                self.assertIn(
                    "| Decode, all short prompts (tok/s) | 190.0 | - |", result.stdout
                )
                self.assertIn("glimmer finished 0 of 1 rounds", result.stdout)

    def test_a_relative_splash_path_runs_that_launcher(self):
        elsewhere = self.tmp / "on-path" / "splash"
        elsewhere.parent.mkdir()
        elsewhere.write_text("#!/bin/sh\nexit 1\n")
        elsewhere.chmod(0o755)
        args = self.run_args(self.tmp / "relative", "--only", "qwen", "--no-long")
        args[args.index("--splash") + 1] = "./splash"
        result = self.run_bench(
            *args, PATH=f"{elsewhere.parent}{os.pathsep}{os.environ['PATH']}"
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("splash 9.9.9-test", result.stdout)

    def test_a_round_that_did_not_finish_is_left_out_of_the_report(self):
        out = self.tmp / "partial"
        result = self.run_bench(
            *self.run_args(out, "--keep-going"), FAULT="second-prompt"
        )
        self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
        self.assertIn(
            "| Decode, all short prompts (tok/s) | 190.0 | - |", result.stdout
        )
        self.assertIn("Left out 1 request(s)", result.stdout)

    def test_every_model_failing_reports_without_a_traceback(self):
        out = self.tmp / "none"
        result = self.run_bench(
            *self.run_args(out, "--keep-going", "--only", "glimmer"), FAULT="cut-off"
        )
        self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_a_splash_that_cannot_start_is_reported_without_a_traceback(self):
        args = self.run_args(self.tmp / "missing")
        args[args.index("--splash") + 1] = str(self.tmp / "no-such-splash")
        result = self.run_bench(*args)
        self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("cannot start splash", result.stderr)

    def test_sigterm_stops_the_server(self):
        pids = self.tmp / "pids"
        process = subprocess.Popen(
            [
                sys.executable,
                str(BENCH_PATH),
                *self.run_args(self.tmp / "term", "--only", "glimmer"),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=self.bench_env(FAULT="hang", PIDS=str(pids)),
        )
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.addCleanup(kill_recorded, pids)
        self.assertTrue(wait_until(self.bodies.exists), "no request arrived")
        process.terminate()
        self.assertEqual(process.wait(timeout=60), 130)
        self.assertFalse(alive(int(pids.read_text().split()[0])))

    def test_more_signals_during_the_cleanup_change_nothing(self):
        # A shell starts background jobs with SIGINT ignored, and bench.py would
        # inherit that.
        inherited = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, inherited)
        for first in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(first.name):
                pids = self.tmp / first.name
                self.bodies.unlink(missing_ok=True)
                process = subprocess.Popen(
                    [
                        sys.executable,
                        str(BENCH_PATH),
                        *self.run_args(f"{pids}.out", "--only", "glimmer"),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=self.bench_env(FAULT="slow stop", PIDS=str(pids)),
                )
                self.addCleanup(process.kill)
                self.addCleanup(kill_recorded, pids)
                self.assertTrue(wait_until(self.bodies.exists), "no request arrived")
                process.send_signal(first)
                stopping = Path(f"{pids}.stopping")
                self.assertTrue(wait_until(stopping.exists), "no cleanup started")
                for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    process.send_signal(signum)
                _, stderr = process.communicate(timeout=60)
                self.assertEqual(stderr, "bench: interrupted\n")
                self.assertEqual(process.returncode, 130)
                pid = int(pids.read_text().split()[0])
                # Not at once: init may still have to reap it. The server exits by
                # itself after 1 s, so a longer wait would hide a stop() that
                # returns early.
                self.assertTrue(
                    wait_until(lambda pid=pid: not alive(pid), 0.5), "it survived"
                )

    def test_stop_kills_a_child_that_outlives_the_launcher(self):
        child_pid = self.tmp / "child.pid"
        launcher = self.tmp / "launcher.py"
        # The launcher exits at once, as on a crash, and leaves a child that
        # ignores Ctrl+C.
        launcher.write_text(
            textwrap.dedent(
                f"""\
                import subprocess, sys
                child = subprocess.Popen([sys.executable, "-c",
                    "import signal, time; "
                    "signal.signal(signal.SIGINT, signal.SIG_IGN); "
                    "open({str(child_pid)!r}, 'w').write('up'); time.sleep(120)"])
                open({str(child_pid) + ".n"!r}, "w").write(str(child.pid))
                """
            )
        )
        server = bench.Server(
            [sys.executable, str(launcher)],
            "m",
            [],
            free_port(),
            self.tmp / "server.log",
            online=True,
        )
        server.stop_steps = ((signal.SIGINT, 0.5), (signal.SIGKILL, 5))
        with self.assertRaises(bench.BenchError):
            server.start(30)
        self.addCleanup(kill_recorded, Path(f"{child_pid}.n"))
        self.assertTrue(wait_until(child_pid.exists), "the child never started")
        pid = int(Path(f"{child_pid}.n").read_text())
        server.stop()
        self.assertTrue(wait_until(lambda: not alive(pid)), "the child survived")

    def test_an_interrupt_during_stop_still_kills_the_server(self):
        code = (
            "import signal, sys, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
            "open(sys.argv[1], 'w').close(); time.sleep(120)"
        )
        signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        for signum in (*signals, signal.SIGALRM):
            self.addCleanup(signal.signal, signum, signal.getsignal(signum))
        for signum in signals:
            with self.subTest(signum.name):
                server = bench.Server(
                    ["unused"], "m", [], free_port(), self.tmp / "log", online=True
                )
                server.stop_steps = ((signal.SIGINT, 1), (signal.SIGKILL, 5))
                started = self.tmp / f"started-{signum.name}"
                server.process = subprocess.Popen(
                    [sys.executable, "-c", code, str(started)], start_new_session=True
                )
                self.addCleanup(server.process.wait)
                self.addCleanup(server.process.kill)
                self.assertTrue(wait_until(started.exists), "the server never started")
                signal.signal(signum, bench.interrupt)
                signal.signal(
                    signal.SIGALRM, lambda *_, s=signum: os.kill(os.getpid(), s)
                )
                signal.setitimer(signal.ITIMER_REAL, 0.2)
                with self.assertRaises(KeyboardInterrupt):
                    server.stop()
                self.assertIsNotNone(server.process.poll(), "the server survived")


def request(label, round_index, rate, **fields):
    return {
        "label": label,
        "round": round_index,
        "kind": "short",
        "category": "prose",
        "wall_s": 2.0,
        "cached_tokens": 0,
        "ttft_s": 0.5,
        "prefill_tps": 1000.0,
        "decode_tps": rate,
        "draft_n": 40,
        "draft_accepted": 20,
        "cycles": 10,
        "reasoning_tokens": 0,
        "finish_reason": "stop",
        "content_chars": 5,
        **fields,
    }


class BenchReportTest(unittest.TestCase):
    def report(self, rows, finished, rounds, recommended=False):
        labels = dict.fromkeys(label for label, _ in finished)
        meta = {
            "models": [{"label": label} for label in labels],
            "rounds": rounds,
            "recommended": recommended,
            "machine": {},
        }
        starts = [{"label": x, "round": n, "load_s": 1.0} for x, n in finished]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "meta.json").write_text(json.dumps(meta))
            for name, records in (("requests", rows), ("starts", starts)):
                (out / f"{name}.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records)
                )
            return bench.report(out)

    def test_rates_are_the_median_of_the_finished_rounds_means(self):
        saved_before_content_chars = request("a", 1, 50.0)
        del saved_before_content_chars["content_chars"]
        rows = [
            request("a", 0, 10.0, draft_accepted=30),
            request("a", 0, 30.0),
            saved_before_content_chars,
            request("a", 2, 400.0),
            request("a", 3, 9000.0),  # the run stopped in this round
            request("a", 0, 7.0, kind="long", category="9k", ttft_s=2.5),
        ]
        text = self.report(rows, [("a", 0), ("a", 1), ("a", 2)], rounds=3)
        self.assertIn("| Decode, all short prompts (tok/s) | 50.0 |", text)
        self.assertIn("| Decode after 9k prompt | 7.0 |", text)
        self.assertIn("| Prefill, 9k (tok/s) | 1,000 |", text)
        self.assertIn("| Time to first token, 9k | 2.5 s |", text)
        self.assertIn("| Draft tokens per cycle, short prompts | 3.25 |", text)
        self.assertIn("Left out 1 request(s)", text)
        self.assertIn("decode spread between rounds: a 1900%", text)
        self.assertNotIn("finished", text)

    def test_a_model_short_of_rounds_is_named(self):
        rows = [request("a", n, 80.0) for n in range(3)] + [request("b", 0, 40.0)]
        finished = [("a", 0), ("a", 1), ("a", 2), ("b", 0)]
        text = self.report(rows, finished, rounds=3)
        self.assertIn("b finished 1 of 3 rounds", text)
        self.assertNotIn("a finished", text)

    def test_requests_that_skew_a_figure_are_counted(self):
        rows = [
            request("a", 0, 80.0),
            request("a", 0, None, content_chars=0),
            request("a", 0, 80.0, finish_reason="length"),
            request("a", 0, 80.0, kind="long", category="9k", cached_tokens=64),
        ]
        greedy = self.report(rows, [("a", 0)], rounds=1)
        self.assertIn(
            "1 request(s) returned no decode rate, so the decode rates leave them out",
            greedy,
        )
        self.assertIn("1 request(s) returned no answer", greedy)
        self.assertIn("1 long request(s) hit a prefix cache", greedy)
        self.assertNotIn("max_tokens", greedy)  # the greedy caps are short by design
        recommended = self.report(rows, [("a", 0)], rounds=1, recommended=True)
        self.assertIn("1 request(s) ended at max_tokens", recommended)


class BenchUnitTest(unittest.TestCase):
    def test_rotation(self):
        self.assertEqual(bench.rotated([1, 2, 3], 0), [1, 2, 3])
        self.assertEqual(bench.rotated([1, 2, 3], 1), [2, 3, 1])
        self.assertEqual(bench.rotated([1, 2, 3], 5), [3, 1, 2])

    def test_a_request_that_times_out_fails_its_model(self):
        # --keep-going skips a model only on BenchError.
        import socket

        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen()
            base = f"http://127.0.0.1:{silent.getsockname()[1]}"
            with self.assertRaises(bench.BenchError):
                bench.complete(base, "m", "hi", 8, 0.2)

    def test_a_reply_that_is_not_http_is_not_ready(self):
        import socket
        import threading

        def reply(listener):
            for _ in range(2):
                connection, _ = listener.accept()
                with connection:
                    connection.recv(4096)
                    connection.sendall(b"garbage\r\n\r\n")

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            threading.Thread(target=reply, args=(listener,), daemon=True).start()
            base = f"http://127.0.0.1:{listener.getsockname()[1]}"
            self.assertFalse(bench.ready(base))
            self.assertTrue(bench.answering(base))

    def test_a_splash_path_through_a_symlink_runs_the_file_it_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkout" / "sub").mkdir(parents=True)
            (root / "link").symlink_to(root / "checkout" / "sub")
            launcher = root / "checkout" / "splash"
            launcher.write_text("#!/bin/sh\necho named\n")
            launcher.chmod(0o755)
            self.assertEqual(bench.splash_version(f"{tmp}/link/../splash"), "named")

    def test_complete_reads_the_servers_timings(self):
        reply = {
            "choices": [{"message": {"content": "four"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 9, "prompt_tokens": 5},
            "timings": {
                "prompt_ms": 2500.0,
                "prompt_per_second": 600.0,
                "predicted_per_second": 80.0,
            },
        }
        with mock.patch.object(bench, "http_json", return_value=reply):
            row = bench.complete("http://x", "m", "hi", 8, 1)
        self.assertEqual(
            (row["ttft_s"], row["prefill_tps"], row["decode_tps"]), (2.5, 600.0, 80.0)
        )
        self.assertEqual((row["content_chars"], row["finish_reason"]), (4, "stop"))

    def test_splash_commit_is_only_for_a_launcher_git_tracks(self):
        # A git hook's GIT_DIR would send these commits to the caller's repository.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CONFIG_GLOBAL"] = os.devnull
        with tempfile.TemporaryDirectory() as tmp:
            git = ["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t"]
            for name in ("splash", "installed"):
                (Path(tmp) / name).write_text("")
            for args in (["init"], ["add", "splash"], ["commit", "-m", "x"]):
                subprocess.run([*git, *args], env=env, check=True, capture_output=True)
            head = subprocess.check_output(
                [*git, "rev-parse", "HEAD"], env=env, text=True
            ).strip()
            with mock.patch.dict(os.environ, GIT_DIR=f"{tmp}/not-a-repository"):
                self.assertEqual(bench.splash_commit(f"{tmp}/splash"), head)
                # As Homebrew's launcher, inside Homebrew's own repository.
                self.assertIsNone(bench.splash_commit(f"{tmp}/installed"))

    def test_long_prompts_share_no_cacheable_prefix(self):
        # The shorter long prompt's source is a prefix of the longer one's,
        # so only a per-request nonce keeps the second from hitting the cache.
        sent = []
        args = mock.Mock(
            warmup=0, long=True, max_tokens=8, long_max_tokens=8, timeout=1
        )
        long_prompts = [
            {"category": "long-1k", "tokens": 1000, "question": "q"},
            {"category": "long-2k", "tokens": 2000, "question": "q"},
        ]
        with (
            mock.patch.object(bench, "served_model", return_value="m"),
            mock.patch.object(
                bench,
                "complete",
                side_effect=lambda b, m, text, *a, **k: sent.append(text) or {},
            ),
        ):
            bench.measure("http://x", [], long_prompts, args, lambda row: None)
        self.assertEqual(len(sent), 2)
        self.assertLess(len(os.path.commonprefix(sent)), len("[run ") + 4)

    def test_stdlib_text_is_stable_and_sized(self):
        text = bench.stdlib_text(2000)
        self.assertEqual(text, bench.stdlib_text(2000))
        self.assertAlmostEqual(len(text), 2000 * bench.CHARS_PER_TOKEN, delta=10)

    def test_only_selects_tuning_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            path.write_text(
                json.dumps(
                    {
                        "models": [{"label": "a", "model": "r/a:1"}],
                        "tuning": [{"label": "b", "model": "r/b:1", "args": ["--y"]}],
                    }
                )
            )
            _, models = bench.load_config(path, only="b")
            self.assertEqual([m["label"] for m in models], ["b"])
            with self.assertRaises(bench.BenchError):
                bench.load_config(path, only="nope")

    def test_config_entries_need_a_label_of_their_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            for config, message in (
                ({"models": [{"model": "r/a:1"}]}, "needs a label"),
                (
                    {
                        "models": [{"label": "a", "model": "r/a:1"}],
                        "tuning": [{"label": "a", "model": "r/b:1"}],
                    },
                    "duplicate labels",
                ),
            ):
                path.write_text(json.dumps(config))
                with (
                    self.subTest(message),
                    self.assertRaisesRegex(bench.BenchError, message),
                ):
                    bench.load_config(path, only="a")

    def test_variants_names_root_folder_and_sharded_files(self):
        listing = [
            {"path": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "size": 17_000_000_000},
            {
                "path": "Q8_0/Muse-Glimmer-1.5-30B-Q8_0-00001-of-00002.gguf",
                "size": 20e9,
            },
            {
                "path": "Q8_0/Muse-Glimmer-1.5-30B-Q8_0-00002-of-00002.gguf",
                "size": 12e9,
            },
            {"path": "Muse-Glimmer-1.5-30B-BF16-00001-of-00002.gguf", "size": 40e9},
            {"path": "Muse-Glimmer-1.5-30B-BF16-00002-of-00002.gguf", "size": 21e9},
            {"path": "mmproj-F16.gguf", "size": 1e9},
            # Files published beside a model, which splash does not serve.
            {"path": "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "size": 2e9},
            {"path": "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", "size": 3e9},
            {"path": "mtp-Muse-Glimmer-1.5-30B-Q8_0.gguf", "size": 1e9},
            {"path": "Muse-Glimmer-1.5-30B.imatrix.gguf", "size": 1e7},
            {"path": "README.md", "size": 1},
        ]
        response = mock.MagicMock()
        response.__enter__.return_value = io.BytesIO(json.dumps(listing).encode())
        out = io.StringIO()
        with (
            mock.patch.object(bench.urllib.request, "urlopen", return_value=response),
            mock.patch("sys.stdout", out),
        ):
            code = bench.main(["variants", "unsloth/Muse-Glimmer-1.5-30B-GGUF"])
        self.assertEqual(code, 0)
        self.assertEqual(
            out.getvalue().splitlines(),
            [
                "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL\t17.00 GB",
                "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0\t32.00 GB",
                "unsloth/Muse-Glimmer-1.5-30B-GGUF:BF16\t61.00 GB",
            ],
        )


if __name__ == "__main__":
    unittest.main()
