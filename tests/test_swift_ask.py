"""Unit and security tests for swift-ask."""

import http.server
import json
import os
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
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
    for key in ("SWIFT_HOME", "SWIFT_MODEL", "SWIFT_PORT", "HTTP_PROXY", "http_proxy"):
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
            with mock.patch.object(self.mod, "MAX_PROMPT_BYTES", 32):
                with self.assertRaises(SystemExit) as ctx:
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
            def log_message(self, format, *args):  # noqa: A002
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
            def log_message(self, format, *args):  # noqa: A002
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


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_swift_ask()

    def test_validate_model_rejects_leading_dash_and_empty(self):
        for bad in ("-x", "--host=0.0.0.0", " --api-key", "", "   "):
            with self.subTest(model=bad):
                with self.assertRaises(SystemExit):
                    self.mod.validate_model(bad)

    def test_validate_model_accepts_valid_ids(self):
        for good in (
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0",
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
            with self.subTest(port=bad):
                with self.assertRaises(SystemExit):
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
            mod = load_swift_ask(
                {"SWIFT_HOME": str(swift_home), "SWIFT_PORT": "18123"}
            )
            fake_child = mock.Mock()
            fake_child.pid = 424242
            fake_child.poll.return_value = None

            old_umask = os.umask(0o022)
            try:
                with (
                    mock.patch.object(mod.shutil, "which", return_value="/usr/bin/splash"),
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

    def test_server_command_matching_is_exact(self):
        mod = load_swift_ask(
            {"SWIFT_MODEL": "org/model:Q4", "SWIFT_PORT": "8123"}
        )
        self.assertTrue(
            mod._matches_server_command(
                "/opt/homebrew/bin/splash serve --model org/model:Q4 --port 8123 --host 127.0.0.1 --no-webui"
            )
        )
        self.assertTrue(
            mod._matches_server_command(
                "splash serve --model=org/model:Q4 --port=8123 --no-webui"
            )
        )
        for non_match in (
            "vim splash serve --model org/model:Q4 --port 8123",
            "grep splash serve org/model:Q4 8123",
            "/opt/homebrew/bin/splash serve --model org/model:Q4_EXTRA --port 8123",
            "/opt/homebrew/bin/splash serve --model org/model:Q4 --port 8124",
            "/opt/homebrew/bin/splash chat --model org/model:Q4 --port 8123",
            "",
        ):
            with self.subTest(command=non_match):
                self.assertFalse(mod._matches_server_command(non_match))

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


if __name__ == "__main__":
    unittest.main()
