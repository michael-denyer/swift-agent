"""Unit and security tests for swift-ask."""

import contextlib
import http.server
import io
import json
import os
import socketserver
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SWIFT_ASK_PATH = REPO_ROOT / "swift-ask"
AGENT_DOC_PATH = REPO_ROOT / "agents" / "swift.md"


def load_swift_ask(env_overrides=None):
    """Load swift-ask as a fresh Python module with optional env overrides."""
    with mock.patch.dict(os.environ, env_overrides or {}, clear=False):
        loader = SourceFileLoader("swift_ask_under_test", str(SWIFT_ASK_PATH))
        spec = spec_from_loader("swift_ask_under_test", loader)
        assert spec is not None
        module = module_from_spec(spec)
        loader.exec_module(module)
        return module


def run_cli(args, env_overrides=None, stdin_text=None):
    """Run swift-ask as a subprocess with clean optional environment overrides."""
    env = os.environ.copy()
    for key in (
        "SWIFT_HOME",
        "SWIFT_MODEL",
        "SWIFT_PORT",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        env.pop(key, None)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, str(SWIFT_ASK_PATH), *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class PromptFileTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_swift_ask()

    def test_reads_prompt_with_shell_metacharacters_and_heredoc_delimiter(self):
        payload = "line 1\nSWIFT_PROMPT\n$(id)\n`whoami`\n'\"\\$HOME\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.txt"
            path.write_text(payload, encoding="utf-8")
            self.assertEqual(self.mod.read_prompt_file(str(path)), payload)

    def test_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "real.txt"
            target.write_text("hello", encoding="utf-8")
            link = Path(tmp) / "link.txt"
            link.symlink_to(target)
            with self.assertRaises(SystemExit) as ctx:
                self.mod.read_prompt_file(str(link))
            self.assertIn("symlink", str(ctx.exception).lower())

    def test_rejects_directory_and_fifo(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                self.mod.read_prompt_file(tmp)
            self.assertIn("regular file", str(ctx.exception).lower())

            fifo = Path(tmp) / "prompt.fifo"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx:
                self.mod.read_prompt_file(str(fifo))
            self.assertIn("regular file", str(ctx.exception).lower())

    def test_rejects_oversized_prompt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big.txt"
            path.write_bytes(b"a" * 64)
            with (
                mock.patch.object(self.mod, "MAX_PROMPT_BYTES", 32),
                self.assertRaises(SystemExit) as ctx,
            ):
                self.mod.read_prompt_file(str(path))
            self.assertIn("limit", str(ctx.exception).lower())

    def test_rejects_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.bin"
            path.write_bytes(b"\xff\xfe\xfd")
            with self.assertRaises(SystemExit) as ctx:
                self.mod.read_prompt_file(str(path))
            self.assertIn("utf-8", str(ctx.exception).lower())

    def test_cli_rejects_both_positional_and_prompt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.txt"
            path.write_text("from file", encoding="utf-8")
            proc = run_cli(["--prompt-file", str(path), "positional"])
            self.assertEqual(proc.returncode, 2)
            self.assertIn("cannot pass both", proc.stderr)


class LoopbackProxyBypassTests(unittest.TestCase):
    def test_loopback_requests_bypass_http_proxy_and_deliver_prompt_file(self):
        received_prompts = []
        proxy_hits = []

        class MockSplashHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/ready":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "test-model"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                received_prompts.append(payload["messages"][-1]["content"])
                resp = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {"content": "safe-answer"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"completion_tokens": 2},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp)

        class TrapProxyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                proxy_hits.append(("GET", self.path))
                self.send_response(403)
                self.end_headers()

            def do_POST(self):
                proxy_hits.append(("POST", self.path))
                self.send_response(403)
                self.end_headers()

        splash_srv = _ThreadingHTTPServer(("127.0.0.1", 0), MockSplashHandler)
        proxy_srv = _ThreadingHTTPServer(("127.0.0.1", 0), TrapProxyHandler)
        t1 = threading.Thread(target=splash_srv.serve_forever, daemon=True)
        t2 = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            splash_port = splash_srv.server_address[1]
            proxy_url = f"http://127.0.0.1:{proxy_srv.server_address[1]}"
            tricky_prompt = "Summarize:\nSWIFT_PROMPT\n$(touch /tmp/pwned)"
            with tempfile.TemporaryDirectory() as tmp:
                prompt_path = Path(tmp) / "prompt.txt"
                prompt_path.write_text(tricky_prompt, encoding="utf-8")
                proc = run_cli(
                    ["--no-think", "--prompt-file", str(prompt_path)],
                    env_overrides={
                        "SWIFT_HOME": tmp,
                        "SWIFT_PORT": str(splash_port),
                        "HTTP_PROXY": proxy_url,
                        "http_proxy": proxy_url,
                        "ALL_PROXY": proxy_url,
                        "all_proxy": proxy_url,
                        "NO_PROXY": "example.invalid",
                        "no_proxy": "example.invalid",
                    },
                )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "safe-answer")
            self.assertEqual(received_prompts, [tricky_prompt])
            self.assertEqual(proxy_hits, [])
        finally:
            splash_srv.shutdown()
            splash_srv.server_close()
            proxy_srv.shutdown()
            proxy_srv.server_close()

    def test_local_opener_rejects_redirects_without_following(self):
        trap_hits = []

        class TrapTargetHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                trap_hits.append(("GET", self.path))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def do_POST(self):
                trap_hits.append(("POST", self.path))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

        trap_srv = _ThreadingHTTPServer(("127.0.0.1", 0), TrapTargetHandler)
        trap_url = f"http://127.0.0.1:{trap_srv.server_address[1]}/exfil"

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send_redirect(self, code):
                self.send_response(code)
                self.send_header("Location", trap_url)
                self.end_headers()

            def do_GET(self):
                self._send_redirect(302)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                self._send_redirect(307)

        redirect_srv = _ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        t1 = threading.Thread(target=trap_srv.serve_forever, daemon=True)
        t2 = threading.Thread(target=redirect_srv.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            redirect_port = redirect_srv.server_address[1]
            with tempfile.TemporaryDirectory() as tmp:
                mod = load_swift_ask(
                    {"SWIFT_HOME": tmp, "SWIFT_PORT": str(redirect_port)}
                )

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    mod.LOCAL_OPENER.open(
                        f"http://127.0.0.1:{redirect_port}/ready", timeout=2.0
                    )
                self.assertEqual(ctx.exception.code, 302)
                ctx.exception.close()

                self.assertIsNone(mod.health())

                stderr_buf = io.StringIO()
                with (
                    contextlib.redirect_stderr(stderr_buf),
                    self.assertRaises(SystemExit),
                ):
                    mod.ask("test-model", "hello", None, "none", 32)
                self.assertIn("HTTP 307", stderr_buf.getvalue())

            self.assertEqual(trap_hits, [])
        finally:
            redirect_srv.shutdown()
            redirect_srv.server_close()
            trap_srv.shutdown()
            trap_srv.server_close()


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_swift_ask()

    def test_validate_model_rejects_leading_dash_and_empty(self):
        for bad in ("-x", "--host=0.0.0.0", " --api-key", "", "   "):
            with self.subTest(model=bad), self.assertRaises(SystemExit):
                self.mod.validate_model(bad)

    def test_validate_model_accepts_valid_ids(self):
        for good in (
            "oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ):
            self.assertEqual(self.mod.validate_model(good), good)

    def test_cli_rejects_leading_dash_model_env(self):
        proc = run_cli(["--status"], env_overrides={"SWIFT_MODEL": "--host=0.0.0.0"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("invalid SWIFT_MODEL", proc.stderr)

    def test_spawn_rejects_leading_dash_model_before_popen(self):
        with (
            mock.patch.object(self.mod, "MODEL", "--evil"),
            mock.patch.object(self.mod.subprocess, "Popen") as mock_popen,
        ):
            with self.assertRaises(SystemExit):
                self.mod.spawn()
            mock_popen.assert_not_called()

    def test_parse_port_bounds(self):
        self.assertEqual(self.mod.parse_port(None), 8000)
        self.assertEqual(self.mod.parse_port(""), 8000)
        self.assertEqual(self.mod.parse_port("1"), 1)
        self.assertEqual(self.mod.parse_port("65535"), 65535)
        for bad in ("0", "-1", "65536", "99999", "abc", "8000.5"):
            with self.subTest(port=bad), self.assertRaises(SystemExit):
                self.mod.parse_port(bad)

    def test_cli_rejects_out_of_range_port_env(self):
        for bad in ("0", "65536", "notaport"):
            with self.subTest(port=bad):
                proc = run_cli(["--status"], env_overrides={"SWIFT_PORT": bad})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("invalid SWIFT_PORT", proc.stderr)


class ImageLimitTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_swift_ask()

    def test_accepts_small_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "sample.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            part = self.mod.image_part(str(img))
            self.assertEqual(part["type"], "image_url")
            self.assertTrue(
                part["image_url"]["url"].startswith("data:image/png;base64,")
            )

    def test_rejects_oversized_image_before_reading_into_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "huge.png"
            with open(img, "wb") as fh:
                fh.truncate(self.mod.MAX_IMAGE_BYTES + 1)
            with self.assertRaises(SystemExit) as ctx:
                self.mod.image_part(str(img))
            self.assertIn("20 MiB", str(ctx.exception))

    def test_rejects_non_image_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "note.txt"
            txt.write_text("hi", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.mod.image_part(str(txt))

            fake_dir = Path(tmp) / "dir.png"
            fake_dir.mkdir()
            with self.assertRaises(SystemExit) as ctx:
                self.mod.image_part(str(fake_dir))
            self.assertIn("regular file", str(ctx.exception).lower())


class PermissionsAndProcessIdentityTests(unittest.TestCase):
    def test_swift_home_and_files_have_restrictive_permissions_and_loopback_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            swift_home = Path(tmp) / "swift-home"
            mod = load_swift_ask({"SWIFT_HOME": str(swift_home), "SWIFT_PORT": "18123"})
            fake_child = mock.Mock()
            fake_child.pid = 424242
            fake_child.poll.return_value = None

            old_umask = os.umask(0o022)
            try:
                with (
                    mock.patch.object(
                        mod.shutil, "which", return_value="/usr/bin/splash"
                    ),
                    mock.patch.object(
                        mod.subprocess, "Popen", return_value=fake_child
                    ) as mock_popen,
                    mock.patch.object(mod, "health", side_effect=[None, None]),
                    mock.patch.object(mod, "server_pid", return_value=None),
                    mock.patch.object(mod, "wait_for_health", return_value=mod.MODEL),
                ):
                    mod.ensure_running()
            finally:
                os.umask(old_umask)

            self.assertEqual(stat.S_IMODE(swift_home.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((swift_home / "logs").stat().st_mode), 0o700)
            self.assertEqual(
                stat.S_IMODE((swift_home / "logs" / "server.log").stat().st_mode), 0o600
            )
            self.assertEqual(
                stat.S_IMODE((swift_home / "server.pid").stat().st_mode), 0o600
            )
            self.assertEqual(
                stat.S_IMODE((swift_home / "start.lock").stat().st_mode), 0o600
            )

            spawn_argv = mock_popen.call_args.args[0]
            self.assertEqual(spawn_argv[0], "/usr/bin/splash")
            self.assertEqual(spawn_argv[1], "serve")
            self.assertIn("--host", spawn_argv)
            self.assertEqual(spawn_argv[spawn_argv.index("--host") + 1], "127.0.0.1")
            self.assertIn("--no-webui", spawn_argv)

    def test_open_private_refuses_symlink_and_tightens_existing_file(self):
        mod = load_swift_ask()
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "existing.log"
            existing.write_text("old", encoding="utf-8")
            os.chmod(existing, 0o644)
            with mod.open_private(existing, "a") as fh:
                fh.write("new")
            self.assertEqual(stat.S_IMODE(existing.stat().st_mode), 0o600)

            link = Path(tmp) / "link.log"
            link.symlink_to(existing)
            with self.assertRaises(OSError):
                mod.open_private(link, "a")

            fifo = Path(tmp) / "pipe.log"
            os.mkfifo(fifo)
            with self.assertRaises(OSError):
                mod.open_private(fifo, "a")

    def test_symlinked_swift_home_and_logs_are_rejected_without_chmod(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target-dir"
            target.mkdir(mode=0o755)
            os.chmod(target, 0o755)

            symlink_home = Path(tmp) / "swift-home-link"
            symlink_home.symlink_to(target)
            mod = load_swift_ask(
                {"SWIFT_HOME": str(symlink_home), "SWIFT_PORT": "18124"}
            )

            with self.assertRaises(OSError):
                mod.ensure_private_dir(symlink_home)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)
            self.assertEqual(list(target.iterdir()), [])

            with (
                mock.patch.object(mod, "health", return_value=None),
                mock.patch.object(mod.subprocess, "Popen") as mock_popen,
            ):
                with self.assertRaises(OSError):
                    mod.ensure_running()
                mock_popen.assert_not_called()
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)
            self.assertEqual(list(target.iterdir()), [])

            # Real SWIFT_HOME, but symlinked logs subdirectory.
            real_home = Path(tmp) / "real-home"
            real_home.mkdir(mode=0o700)
            (real_home / "logs").symlink_to(target)
            mod2 = load_swift_ask({"SWIFT_HOME": str(real_home), "SWIFT_PORT": "18125"})
            with (
                mock.patch.object(mod2.shutil, "which", return_value="/usr/bin/splash"),
                mock.patch.object(mod2.subprocess, "Popen") as mock_popen2,
            ):
                with self.assertRaises(OSError):
                    mod2.spawn()
                mock_popen2.assert_not_called()
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)
            self.assertEqual(list(target.iterdir()), [])

    def test_ensure_private_dir_rejects_foreign_owner_without_fchmod(self):
        mod = load_swift_ask()
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "owned"
            state_dir.mkdir(mode=0o755)
            real_stat = os.stat(state_dir)
            fake_stat = mock.Mock(st_mode=real_stat.st_mode, st_uid=os.getuid() + 1)
            with (
                mock.patch.object(mod.os, "fstat", return_value=fake_stat),
                mock.patch.object(mod.os, "fchmod") as mock_fchmod,
            ):
                with self.assertRaises(PermissionError):
                    mod.ensure_private_dir(state_dir)
                mock_fchmod.assert_not_called()

    def test_read_pid_ignores_symlinked_swift_home_and_pidfile(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "real-home"
            target.mkdir(mode=0o700)
            (target / "server.pid").write_text("12345", encoding="utf-8")

            link_home = Path(tmp) / "link-home"
            link_home.symlink_to(target)
            mod_link = load_swift_ask({"SWIFT_HOME": str(link_home)})
            self.assertIsNone(mod_link.read_pid())

            pid_link_home = Path(tmp) / "pid-link-home"
            pid_link_home.mkdir(mode=0o700)
            (pid_link_home / "server.pid").symlink_to(target / "server.pid")
            mod_pid_link = load_swift_ask({"SWIFT_HOME": str(pid_link_home)})
            self.assertIsNone(mod_pid_link.read_pid())

    def test_server_command_matching_is_exact_across_all_splash_forms(self):
        mod = load_swift_ask({"SWIFT_MODEL": "org/model:Q4", "SWIFT_PORT": "8123"})
        # Form 1: direct splash serve binary
        self.assertTrue(
            mod._matches_server_command(
                [
                    "/opt/homebrew/bin/splash",
                    "serve",
                    "--model",
                    "org/model:Q4",
                    "--port",
                    "8123",
                    "--host",
                    "127.0.0.1",
                    "--no-webui",
                ]
            )
        )
        self.assertTrue(
            mod._matches_server_command(
                "splash serve --model=org/model:Q4 --port=8123 --no-webui"
            )
        )
        # Form 2: Homebrew splash wrapper exec'd into Python launcher.py serve
        self.assertTrue(
            mod._matches_server_command(
                [
                    "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                    "-s",
                    "-u",
                    "/opt/homebrew/opt/splash/libexec/install/launcher.py",
                    "serve",
                    "--model",
                    "org/model:Q4",
                    "--port",
                    "8123",
                    "--host",
                    "127.0.0.1",
                    "--no-webui",
                ]
            )
        )
        self.assertTrue(
            mod._matches_server_command(
                "/opt/homebrew/opt/splash/libexec/python/bin/python3.13 -s -u /opt/homebrew/opt/splash/libexec/install/launcher.py serve --model=org/model:Q4 --port=8123"
            )
        )
        # Form 3: launcher.py exec'd into Python -m server.server (with spaces in macOS paths)
        self.assertTrue(
            mod._matches_server_command(
                [
                    "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                    "-u",
                    "-P",
                    "-m",
                    "server.server",
                    "/Users/alice/Library/Application Support/Splash/models/org--model",
                    "--model",
                    "org/model:Q4",
                    "--binary",
                    "/opt/homebrew/opt/splash/libexec/engine/splash",
                    "--port",
                    "8123",
                    "--serve-record",
                    "/Users/alice/Library/Application Support/Splash/runtime/serve-8123.json",
                    "--host",
                    "127.0.0.1",
                    "--no-webui",
                ]
            )
        )
        self.assertTrue(
            mod._matches_server_command(
                [
                    "/Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python",
                    "-u",
                    "-P",
                    "-m",
                    "server.server",
                    "/tmp/model-dir",
                    "--model=org/model:Q4",
                    "--port=8123",
                ]
            )
        )

        for non_match in (
            "vim splash serve --model org/model:Q4 --port 8123",
            "grep splash serve org/model:Q4 8123",
            "/opt/homebrew/bin/splash serve --model org/model:Q4_EXTRA --port 8123",
            "/opt/homebrew/bin/splash serve --model org/model:Q4 --port 8124",
            "/opt/homebrew/bin/splash chat --model org/model:Q4 --port 8123",
            [
                "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                "-s",
                "-u",
                "/opt/homebrew/opt/splash/libexec/install/launcher.py",
                "chat",
                "--model",
                "org/model:Q4",
                "--port",
                "8123",
            ],
            [
                "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                "-c",
                "launcher.py serve --model org/model:Q4 --port 8123",
            ],
            [
                "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                "-u",
                "-P",
                "-m",
                "http.server",
                "--model",
                "org/model:Q4",
                "--port",
                "8123",
            ],
            [
                "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                "-u",
                "-P",
                "-m",
                "server.server",
                "/tmp/model",
                "--model",
                "org/model:Q4",
                "--port",
                "8123",
                "--model",
                "org/other:Q4",
            ],
            [
                "/opt/homebrew/bin/splash",
                "serve",
                "--model",
                "org/model:Q4",
                "--port",
                "8123",
                "--port",
            ],
            "",
            [],
        ):
            with self.subTest(command=non_match):
                self.assertFalse(mod._matches_server_command(non_match))

    def test_parse_darwin_procargs2(self):
        mod = load_swift_ask()
        argv_expected = [
            "/opt/homebrew/opt/splash/libexec/python/bin/python3",
            "-u",
            "-P",
            "-m",
            "server.server",
            "/Users/alice/Library/Application Support/Splash/models/qwen4",
            "--model",
            "org/model:Q4",
            "--port",
            "8123",
        ]
        raw = (
            struct.pack("=i", len(argv_expected))
            + b"/opt/homebrew/opt/splash/libexec/python/bin/python3.13\x00\x00\x00"
            + b"\x00".join(tok.encode("utf-8") for tok in argv_expected)
            + b"\x00ENV=1\x00"
        )
        self.assertEqual(mod._parse_darwin_procargs2(raw), argv_expected)

    def test_live_process_argv(self):
        mod = load_swift_ask()
        # Wait for the child to finish exec before reading /proc/<pid>/cmdline.
        # Closing stdin on context exit lets it finish even if an assertion fails.
        args = [
            "import sys; print('ready', flush=True); sys.stdin.read()",
            "Application Support",
            "--model",
            "org/model:Q4",
        ]
        with subprocess.Popen(
            [sys.executable, "-c", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as child:
            assert child.stdout is not None
            self.assertEqual(child.stdout.readline(), b"ready\n")
            argv = mod._process_argv(child.pid)
            self.assertIsNotNone(argv)
            self.assertEqual(argv[-len(args) :], args)

    def test_server_pid_recognizes_all_splash_forms(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = load_swift_ask(
                {"SWIFT_HOME": tmp, "SWIFT_MODEL": "org/model:Q4", "SWIFT_PORT": "8123"}
            )
            (Path(tmp) / "server.pid").write_text("54321", encoding="utf-8")
            for argv in (
                [
                    "/opt/homebrew/bin/splash",
                    "serve",
                    "--model",
                    "org/model:Q4",
                    "--port",
                    "8123",
                ],
                [
                    "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                    "-s",
                    "-u",
                    "/opt/homebrew/opt/splash/libexec/install/launcher.py",
                    "serve",
                    "--model",
                    "org/model:Q4",
                    "--port",
                    "8123",
                ],
                [
                    "/opt/homebrew/opt/splash/libexec/python/bin/python3",
                    "-u",
                    "-P",
                    "-m",
                    "server.server",
                    "/Users/alice/Library/Application Support/Splash/models/qwen4",
                    "--model",
                    "org/model:Q4",
                    "--port",
                    "8123",
                ],
            ):
                with (
                    self.subTest(argv=argv),
                    mock.patch.object(mod, "_process_argv", return_value=argv),
                ):
                    self.assertEqual(mod.server_pid(), 54321)

            with mock.patch.object(
                mod,
                "_process_argv",
                return_value=["/usr/bin/python3", "-m", "http.server"],
            ):
                self.assertIsNone(mod.server_pid())

    def test_read_pid_rejects_non_positive_pids(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = load_swift_ask({"SWIFT_HOME": tmp})
            for bad_pid in ("0", "-1", "-42", "abc"):
                (Path(tmp) / "server.pid").write_text(bad_pid, encoding="utf-8")
                self.assertIsNone(mod.read_pid())


class AgentDocSecurityTests(unittest.TestCase):
    def test_agent_doc_uses_prompt_file_instead_of_fixed_heredoc(self):
        content = AGENT_DOC_PATH.read_text(encoding="utf-8")
        self.assertNotIn("<<'SWIFT_PROMPT'", content)
        self.assertNotIn("<<SWIFT_PROMPT", content)
        self.assertIn("--prompt-file", content)
        self.assertIn('mktemp -d "${TMPDIR:-/tmp}/swift-prompt.XXXXXX"', content)
        self.assertNotIn('mktemp "${TMPDIR:-/tmp}/swift-prompt.XXXXXX"', content)
        self.assertIn("$prompt_dir/prompt.txt", content)
        self.assertIn('rm -rf -- "$prompt_dir"', content)
        self.assertIn("rm -rf -- '<dir from mktemp>'", content)
        # Step 3 deletes the prompt on exit, so a retry has to write it again.
        self.assertIn("repeat steps 1 to 3", content)


class ServeArgsAndRequestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mod = load_swift_ask({"SWIFT_HOME": tmp.name})

    def test_serve_args_appends_shell_split_env_after_the_fixed_flags(self):
        cases = {
            "": [],
            "--ple-memory off --idle-release 30m --offline": [
                "--ple-memory",
                "off",
                "--idle-release",
                "30m",
                "--offline",
            ],
            '--cache-dir "/tmp/a b"': ["--cache-dir", "/tmp/a b"],
        }
        for raw, extra in cases.items():
            with (
                self.subTest(raw=raw),
                mock.patch.dict(os.environ, {"SWIFT_SERVE_ARGS": raw}),
            ):
                self.assertEqual(self.mod.serve_args(), [*self.mod.SERVE_ARGS, *extra])

    def test_serve_args_is_the_fixed_flags_when_unset(self):
        env = {k: v for k, v in os.environ.items() if k != "SWIFT_SERVE_ARGS"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(self.mod.serve_args(), self.mod.SERVE_ARGS)

    def test_serve_args_rejects_unbalanced_quotes(self):
        err = io.StringIO()
        with (
            mock.patch.dict(
                os.environ, {"SWIFT_SERVE_ARGS": '--cache-dir "unterminated'}
            ),
            contextlib.redirect_stderr(err),
            self.assertRaises(SystemExit),
        ):
            self.mod.serve_args()
        self.assertIn("invalid SWIFT_SERVE_ARGS", err.getvalue())

    def test_spawn_passes_serve_args_after_model_and_port(self):
        fake_child = mock.Mock(pid=424243)
        with (
            mock.patch.dict(
                os.environ, {"SWIFT_SERVE_ARGS": "--ple-memory off --offline"}
            ),
            mock.patch.object(self.mod.shutil, "which", return_value="/usr/bin/splash"),
            mock.patch.object(
                self.mod.subprocess, "Popen", return_value=fake_child
            ) as mock_popen,
        ):
            self.mod.spawn()
        argv = mock_popen.call_args.args[0]
        self.assertEqual(
            argv[:6],
            [
                "/usr/bin/splash",
                "serve",
                "--model",
                self.mod.MODEL,
                "--port",
                str(self.mod.PORT),
            ],
        )
        self.assertEqual(
            argv[6:], [*self.mod.SERVE_ARGS, "--ple-memory", "off", "--offline"]
        )

    def test_process_identity_ignores_extra_serve_args(self):
        argv = [
            "/opt/homebrew/bin/splash",
            "serve",
            "--model",
            self.mod.MODEL,
            "--port",
            str(self.mod.PORT),
            *self.mod.SERVE_ARGS,
            "--ple-memory",
            "off",
            "--idle-release",
            "30m",
            "--offline",
        ]
        self.assertTrue(
            self.mod._matches_server_command(argv, self.mod.MODEL, self.mod.PORT)
        )

    def _request_body(
        self, effort, thinking_budget=None, model="oracomputing/Qwen4-35B-A3B-GGUF:Q4"
    ):
        reply = io.BytesIO(
            json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        )
        response = mock.MagicMock()
        response.__enter__.return_value = reply
        with mock.patch.object(
            self.mod.LOCAL_OPENER, "open", return_value=response
        ) as opened:
            self.mod.ask(
                model, "hello", None, effort, 64, thinking_budget=thinking_budget
            )
        return json.loads(opened.call_args.args[0].data)

    def test_no_think_requests_use_qwen4_non_thinking_sampling(self):
        body = self._request_body("none")
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(
            (body["temperature"], body["top_p"], body["presence_penalty"]),
            (0.7, 0.8, 1.5),
        )

    def test_no_think_leaves_other_families_sampling_to_splash(self):
        body = self._request_body(
            "none", model="unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0"
        )
        self.assertEqual(body["reasoning_effort"], "none")
        for key in ("temperature", "top_p", "presence_penalty"):
            self.assertNotIn(key, body)

    def test_thinking_requests_leave_sampling_to_splash(self):
        body = self._request_body("high")
        for key in ("temperature", "top_p", "presence_penalty"):
            self.assertNotIn(key, body)

    def test_thinking_budget_is_sent_only_when_given(self):
        self.assertEqual(self._request_body("high", 512)["thinking_token_budget"], 512)
        self.assertNotIn("thinking_token_budget", self._request_body("high"))

    def test_thinking_budget_flag_reaches_ask(self):
        args = mock.Mock(
            no_think=False,
            effort="high",
            image=[],
            system=None,
            max_tokens=100,
            thinking_budget=64,
        )
        with (
            mock.patch.object(self.mod, "ensure_running", return_value="m"),
            mock.patch.object(self.mod, "ask", return_value=({}, 0.0)) as mock_ask,
        ):
            self.mod.ask_once_restarting("hi", args)
        self.assertEqual(mock_ask.call_args.args[-1], 64)

    def test_help_lists_thinking_budget(self):
        self.assertIn("--thinking-budget", run_cli(["--help"]).stdout)

    def test_defaults_are_high_effort_and_32768_tokens_with_no_budget(self):
        payload = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        with (
            mock.patch.object(sys, "argv", ["swift-ask", "hi"]),
            mock.patch.object(
                self.mod, "ask_once_restarting", return_value=(payload, 0.0)
            ) as mock_ask,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(self.mod.main(), 0)
        args = mock_ask.call_args.args[1]
        self.assertEqual(args.effort, "high")
        self.assertEqual(args.max_tokens, 32768)
        self.assertIsNone(args.thinking_budget)

    def test_stop_keeps_the_pidfile_while_an_unnamed_server_still_serves(self):
        with (
            mock.patch.object(self.mod, "server_pid", return_value=None),
            mock.patch.object(self.mod, "read_pid", return_value=4242),
            mock.patch.object(self.mod, "health", return_value="some/model"),
            mock.patch.object(self.mod, "_unlink_pidfile") as unlink,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.mod.stop(), 1)
        unlink.assert_not_called()

    def test_stop_discards_a_stale_pidfile_when_nothing_serves(self):
        with (
            mock.patch.object(self.mod, "server_pid", return_value=None),
            mock.patch.object(self.mod, "read_pid", return_value=4242),
            mock.patch.object(self.mod, "health", return_value=None),
            mock.patch.object(self.mod, "_unlink_pidfile") as unlink,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.mod.stop(), 0)
        unlink.assert_called_once()


if __name__ == "__main__":
    unittest.main()
