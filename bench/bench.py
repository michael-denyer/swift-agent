#!/usr/bin/env python3
"""Benchmark the decode speed of models served by splash, one at a time.

    bench/bench.py variants unsloth/Muse-Glimmer-1.5-30B-GGUF
    bench/bench.py prefetch --splash ~/src/splash/splash
    bench/bench.py run --splash ~/src/splash/splash --rounds 3
    bench/bench.py report bench/results/20261219-120000

Each round starts every configured model on its own server, in an order
rotated by one model each round, measures it and stops it before the next
starts, so that only one model holds memory at a time. A measurement is two
warmup requests, the short prompts of prompts.json (prose, code, JSON, a file
edit, math and SQL) and the long prompts, built from this Python's standard
library source behind a fresh nonce per request so that no prefix cache holds
them. Every request is greedy (temperature 0) with thinking off, or with
--recommended at each model's `effort` from models.json, thinking on, with
the sampling splash applies for the model's family.

Rates are the server's own `timings`: decode tok/s is `predicted_per_second`
(output after the first emission over its time), prefill tok/s is
`prompt_per_second` (uncached prompt tokens over the time to the first
emission), and the draft's yield per cycle is 1 + accepted / cycles where the
server reports cycles. Each round's figure for a model is the mean over its
requests of a category; the report gives the median over rounds, but pools the
draft's yield and acceptance over all of them. It leaves out a round that did
not finish and names the model, and a run in which a model failed exits with
status 1.

Python standard library only (3.9+), as swift-ask.
"""

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import re
import secrets
import signal
import statistics
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "models.json"
DEFAULT_PROMPTS = HERE / "prompts.json"
DEFAULT_RESULTS = HERE / "results"
# splash's own estimate of characters a token for Qwen-style tokenizers.
CHARS_PER_TOKEN = 3.2
WARMUP_TEXT = "Count upward from 1 to 20, one number a line."
# Requests to the local server go direct: a proxy would sit inside the timing.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SHORT_CATEGORIES_ORDER = ("prose", "code", "json", "edit", "math", "sql")
INTERRUPTS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# Drafts and importance matrices, which splash does not serve as models.
COMPANION = re.compile(r"^(mtp-|dflash-|imatrix)|[.-]imatrix$")


class BenchError(RuntimeError):
    pass


# ---------------------------------------------------------------- config


def load_config(path, only=None, tuning=False):
    config = json.loads(Path(path).read_text())
    models = config.get("models", [])
    entries = [*models, *config.get("tuning", [])]
    for model in entries:
        if not model.get("model") or not model.get("label"):
            raise BenchError(f"each model needs a label and a model: {model}")
        model.setdefault("args", [])
    by_label = {model["label"]: model for model in entries}
    if len(by_label) != len(entries):
        raise BenchError(f"duplicate labels in {path}")
    if tuning:
        models = entries
    if only:
        wanted = dict.fromkeys(x.strip() for x in only.split(",") if x.strip())
        missing = [label for label in wanted if label not in by_label]
        if missing:
            raise BenchError(f"no model labelled {', '.join(missing)} in {path}")
        models = [by_label[label] for label in wanted]
    if not models:
        raise BenchError(f"no models to run from {path}")
    return config.get("common_args", []), models


def rotated(models, round_index):
    shift = round_index % len(models)
    return models[shift:] + models[:shift]


def load_prompts(path):
    data = json.loads(Path(path).read_text())
    return data["short"], data.get("long", [])


def stdlib_text(tokens):
    """Python standard library source of about `tokens` tokens, the same on
    every call in one Python, so that every model reads the same prompt."""
    want = int(tokens * CHARS_PER_TOKEN)
    root = Path(sysconfig.get_paths()["stdlib"])
    parts, size = [], 0
    for path in sorted(root.glob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        chunk = f"# ===== {path.name}\n{text}\n"
        parts.append(chunk[: want - size])
        size += len(parts[-1])
        if size >= want:
            break
    if size < want * 0.9:
        raise BenchError(f"the standard library at {root} holds too little source")
    return "".join(parts)


# ---------------------------------------------------------------- HTTP


def http_json(url, body=None, timeout=30.0):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with DIRECT.open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            detail = error.read().decode(errors="replace")[:500]
        except (OSError, http.client.HTTPException) as cut_off:
            detail = f"unreadable reply: {cut_off}"
        finally:
            error.close()
        raise BenchError(f"HTTP {error.code}: {detail}") from None
    # A timeout, a dropped or cut-off reply, or one that is not JSON.
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise BenchError(f"request failed: {error}") from None


def ready(base):
    try:
        with DIRECT.open(f"{base}/ready", timeout=5) as response:
            return response.status == 200
    except (OSError, ValueError, http.client.HTTPException):
        return False


def answering(base):
    try:
        with DIRECT.open(f"{base}/ready", timeout=5):
            return True
    except urllib.error.HTTPError:
        return True
    except (OSError, ValueError):
        return False
    except http.client.HTTPException:  # something that does not speak HTTP
        return True


def served_model(base):
    data = http_json(f"{base}/v1/models")
    return data["data"][0]["id"]


def complete(base, model, text, max_tokens, timeout, effort=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
    }
    if effort is None:
        body.update(temperature=0, reasoning_effort="none")
    else:  # no sampling fields, so splash applies the family's published ones
        body.update(reasoning_effort=effort)
    started = time.monotonic()
    data = http_json(f"{base}/v1/chat/completions", body, timeout=timeout)
    wall = time.monotonic() - started
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    speculation = (data.get("metrics") or {}).get("speculation") or {}
    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    return {
        "wall_s": wall,
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n")),
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n")),
        "cached_tokens": timings.get("cache_n"),
        "ttft_s": (timings["prompt_ms"] / 1000) if "prompt_ms" in timings else None,
        "prefill_tps": timings.get("prompt_per_second") or None,
        "decode_tps": timings.get("predicted_per_second") or None,
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
        "cycles": speculation.get("cycles"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "content_chars": len(content),
        "content_sha256": hashlib.sha256(content.encode()).hexdigest()[:16],
    }


# ---------------------------------------------------------------- server


class Server:
    """One `splash serve` process group, started and stopped by this script."""

    stop_steps = ((signal.SIGINT, 30), (signal.SIGINT, 15), (signal.SIGKILL, 10))

    def __init__(self, splash, model, args, port, log_path, online):
        self.base = f"http://127.0.0.1:{port}"
        self.command = [
            *splash,
            "serve",
            "--model",
            model,
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "--no-webui",
            *([] if online else ["--offline"]),
            *args,
        ]
        self.log_path = log_path
        self.process = None

    def start(self, timeout):
        if answering(self.base):
            raise BenchError(
                f"something already answers on {self.base}; stop it or pass --port"
            )
        env = dict(os.environ)
        for name in ("NO_PROXY", "no_proxy"):
            env[name] = ",".join(
                filter(None, [env.get(name), "127.0.0.1", "localhost"])
            )
        log = open(self.log_path, "ab")  # noqa: SIM115 - the child keeps it
        log.write(f"\n$ {' '.join(self.command)}\n".encode())
        log.flush()
        started = time.monotonic()
        try:
            self.process = subprocess.Popen(
                self.command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except OSError as error:
            raise BenchError(f"cannot start splash: {error}") from None
        finally:
            log.close()
        while time.monotonic() - started < timeout:
            if self.process.poll() is not None:
                raise BenchError(
                    f"splash exited with {self.process.returncode} before Ready:\n"
                    + self.log_tail()
                )
            if ready(self.base):
                return time.monotonic() - started
            time.sleep(1)
        self.stop()
        raise BenchError(f"not Ready after {timeout:.0f} s:\n" + self.log_tail())

    def signal(self, signum):
        if self.process is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.process.pid, signum)

    def running(self):
        """Whether anything in the process group is still alive."""
        if self.process is None:
            return False
        self.process.poll()  # an unreaped launcher would still count
        try:
            os.killpg(self.process.pid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        return True

    def stop(self):
        """Ctrl+C stops serving and a second stops the engine, as at a
        terminal; whatever of the group outlives both is killed, even when
        the launcher has already exited."""
        if self.process is None:
            return
        # Nothing else stops the server, so an interrupt waits until it is gone.
        unblocked = signal.pthread_sigmask(signal.SIG_BLOCK, INTERRUPTS)
        try:
            for signum, wait in self.stop_steps:
                if not self.running():
                    break
                self.signal(signum)
                deadline = time.monotonic() + wait
                while self.running() and time.monotonic() < deadline:
                    time.sleep(0.1)
            # The engine is a child of the launcher; wait for the port to close.
            deadline = time.monotonic() + 30
            while answering(self.base) and time.monotonic() < deadline:
                time.sleep(0.5)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, unblocked)

    def log_tail(self, lines=25):
        try:
            text = Path(self.log_path).read_text(errors="replace")
        except OSError:
            return "(no log)"
        return "\n".join(text.splitlines()[-lines:])


# ---------------------------------------------------------------- measure


def measure(base, short, long_prompts, args, log, effort=None):
    model = served_model(base)
    for _ in range(args.warmup):
        complete(base, model, WARMUP_TEXT, 32, args.timeout, effort)
    for prompt in short:
        text = f"[run {secrets.token_hex(6)}] {prompt['text']}"
        row = complete(base, model, text, args.max_tokens, args.timeout, effort)
        row.update(category=prompt["category"], kind="short")
        log(row)
    for prompt in long_prompts if args.long else []:
        # One nonce per request: each long prompt's source is a prefix of the
        # next one's, so a shared nonce would let the cache serve it.
        nonce = secrets.token_hex(6)
        text = f"[run {nonce}]\n{stdlib_text(prompt['tokens'])}\n\n{prompt['question']}"
        row = complete(base, model, text, args.long_max_tokens, args.timeout, effort)
        row.update(category=prompt["category"], kind="long")
        log(row)
    return model


def describe(row):
    rate = row["decode_tps"]
    text = f"    {row['category']:<9} {row['completion_tokens'] or 0:>5} tok"
    text += f"  decode {rate:7.1f} tok/s" if rate else "  no decode rate"
    yield_ = draft_yield([row])
    return text + (f"  draft {yield_:.2f}/cycle" if yield_ else "")


def draft_yield(rows):
    cycles = sum(row["cycles"] or 0 for row in rows)
    accepted = sum(row["draft_accepted"] or 0 for row in rows)
    return 1 + accepted / cycles if cycles else None


def acceptance(rows):
    proposed = sum(row["draft_n"] or 0 for row in rows)
    accepted = sum(row["draft_accepted"] or 0 for row in rows)
    return accepted / proposed if proposed else None


def cmd_run(args):
    common, models = load_config(args.config, args.only, args.tuning)
    short, long_prompts = load_prompts(args.prompts)
    if args.recommended:
        missing = [spec["label"] for spec in models if not spec.get("effort")]
        if missing:
            raise BenchError(
                f"--recommended needs an effort for {', '.join(missing)} in {args.config}"
            )
    out = Path(args.out or DEFAULT_RESULTS / time.strftime("%Y%m%d-%H%M%S"))
    # Rows append and rounds restart at zero, so a rerun would pool with the old one.
    if out.is_dir() and any(out.iterdir()):
        raise BenchError(f"{out} already holds files; pass a new or empty --out")
    out.mkdir(parents=True, exist_ok=True)
    splash = splash_command(args.splash)
    meta = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "splash": splash,
        "splash_version": splash_version(args.splash),
        "splash_commit": splash_commit(args.splash),
        "machine": machine(),
        "common_args": common,
        "models": models,
        "rounds": args.rounds,
        "recommended": args.recommended,
        "max_tokens": args.max_tokens,
        "long_max_tokens": args.long_max_tokens,
        "python_stdlib": sysconfig.get_paths()["stdlib"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    results = out / "requests.jsonl"
    failed = 0
    print(f"writing {out}", flush=True)
    for round_index in range(args.rounds):
        for spec in rotated(models, round_index):
            label = spec["label"]
            print(f"round {round_index + 1}/{args.rounds} · {label}", flush=True)
            server = Server(
                splash,
                spec["model"],
                [*common, *spec["args"]],
                args.port,
                out / f"{label}.log",
                args.online,
            )
            try:
                load_s = server.start(args.ready_timeout)
                print(f"  Ready in {load_s:.0f} s", flush=True)
                status = None
                with contextlib.suppress(BenchError):
                    status = http_json(f"{server.base}/status")

                def log(row, label=label, round_index=round_index):
                    row.update(label=label, round=round_index)
                    with results.open("a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    print(describe(row), flush=True)

                effort = spec["effort"] if args.recommended else None
                served = measure(server.base, short, long_prompts, args, log, effort)
                with (out / "starts.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "label": label,
                                "round": round_index,
                                "served_model": served,
                                "load_s": load_s,
                                "status": status,
                            }
                        )
                        + "\n"
                    )
            except BenchError as error:
                failed += 1
                print(f"  {label} failed: {error}", file=sys.stderr, flush=True)
                if not args.keep_going:
                    return 1
            finally:
                server.stop()
            time.sleep(args.settle)
    print()
    print(report(out))
    return 1 if failed else 0


def cmd_prefetch(args):
    common, models = load_config(args.config, args.only, args.tuning)
    splash = splash_command(args.splash)
    out = Path(args.out or DEFAULT_RESULTS / "prefetch")
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    failed = 0
    for spec in models:
        if spec["model"] in seen:
            continue
        seen.add(spec["model"])
        print(f"prefetch · {spec['model']} (downloads go to the Hugging Face cache)")
        server = Server(
            splash,
            spec["model"],
            [*common, *spec["args"]],
            args.port,
            out / f"{spec['label']}.log",
            online=True,
        )
        try:
            print(f"  Ready in {server.start(args.ready_timeout):.0f} s", flush=True)
            print(f"  serves {served_model(server.base)}", flush=True)
        except BenchError as error:
            failed += 1
            print(f"  failed: {error}", file=sys.stderr, flush=True)
        finally:
            server.stop()
    return 1 if failed else 0


def cmd_variants(args):
    """The GGUF variants of a Hugging Face repository, as splash's
    REPO:VARIANT names them, with their sizes."""
    url = f"https://huggingface.co/api/models/{args.repo}/tree/main?recursive=true"
    with urllib.request.urlopen(url, timeout=30) as response:
        files = json.load(response)
    stem = args.repo.split("/")[-1].removesuffix("-GGUF")
    sizes = {}
    for entry in files:
        path = entry.get("path", "")
        if not path.endswith(".gguf") or "mmproj" in path.lower():
            continue
        name = path.rsplit("/", 1)[-1][: -len(".gguf")]
        if COMPANION.search(name.lower()):
            continue
        variant = path.split("/", 1)[0] if "/" in path else name
        variant = re.sub(r"-\d{5}-of-\d{5}$", "", variant)
        variant = variant.replace(stem + "-", "", 1)
        sizes[variant] = sizes.get(variant, 0) + (entry.get("size") or 0)
    for variant, size in sorted(sizes.items(), key=lambda item: item[1]):
        print(f"{args.repo}:{variant}\t{size / 1e9:.2f} GB")
    return 0 if sizes else 1


# ---------------------------------------------------------------- report


def median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def mean(values):
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def per_round(rows, pick, field):
    """The median over rounds of each round's mean of `field` over the rows
    `pick` keeps."""
    rounds = {}
    for row in rows:
        if pick(row):
            rounds.setdefault(row["round"], []).append(row[field])
    return median([mean(values) for values in rounds.values()])


def fmt(value, digits=0, suffix=""):
    return "-" if value is None else f"{value:,.{digits}f}{suffix}"


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def report(out):
    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    recorded = read_jsonl(out / "requests.jsonl")
    # A round is in starts.jsonl only once all its requests returned.
    starts = read_jsonl(out / "starts.jsonl")
    finished = {(s["label"], s["round"]) for s in starts}
    rows = [row for row in recorded if (row["label"], row["round"]) in finished]
    labels = [model["label"] for model in meta["models"]]
    longs = sorted({row["category"] for row in rows if row["kind"] == "long"})
    shorts = [
        c for c in SHORT_CATEGORIES_ORDER if any(r["category"] == c for r in rows)
    ]
    lines = [
        f"splash {meta.get('splash_version') or '?'}"
        + (f" ({meta['splash_commit'][:10]})" if meta.get("splash_commit") else "")
        + f" · {meta['machine'].get('chip', '?')}"
        f" · {meta['rounds']} rounds · "
        + (
            "each model's recommended effort, its family's sampling"
            if meta.get("recommended")
            else "greedy, thinking off"
        ),
        "",
        "| | " + " | ".join(f"`{label}`" for label in labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]

    def line(name, values):
        lines.append(f"| {name} | " + " | ".join(values) + " |")

    def is_short(row):
        return row["kind"] == "short"

    by = {label: [row for row in rows if row["label"] == label] for label in labels}
    line(
        "Decode, all short prompts (tok/s)",
        [fmt(per_round(by[x], is_short, "decode_tps"), 1) for x in labels],
    )
    line(
        "Decode: " + " / ".join(shorts),
        [
            " / ".join(
                fmt(per_round(by[x], lambda r, c=c: r["category"] == c, "decode_tps"))
                for c in shorts
            )
            for x in labels
        ],
    )
    if meta.get("recommended"):
        # Decode rates now mix reasoning and answer tokens, and the models
        # reason at different lengths, so show what an answer costs.
        line(
            "Reasoning tokens, short prompts",
            [fmt(per_round(by[x], is_short, "reasoning_tokens")) for x in labels],
        )
        line(
            "Seconds per short answer",
            [fmt(per_round(by[x], is_short, "wall_s"), 1) for x in labels],
        )
    for category in longs:
        pick = lambda r, c=category: r["category"] == c
        line(
            f"Decode after {category} prompt",
            [fmt(per_round(by[x], pick, "decode_tps"), 1) for x in labels],
        )
        line(
            f"Prefill, {category} (tok/s)",
            [fmt(per_round(by[x], pick, "prefill_tps")) for x in labels],
        )
        line(
            f"Time to first token, {category}",
            [fmt(per_round(by[x], pick, "ttft_s"), 1, " s") for x in labels],
        )
    line(
        "Draft tokens per cycle, short prompts",
        [
            fmt(draft_yield([r for r in by[x] if r["kind"] == "short"]), 2)
            for x in labels
        ],
    )
    line(
        "Draft acceptance, short prompts",
        [
            fmt(_pct(acceptance([r for r in by[x] if r["kind"] == "short"])), 0, "%")
            for x in labels
        ],
    )
    line(
        "Start to Ready (median)",
        [
            fmt(median([s["load_s"] for s in starts if s["label"] == x]), 0, " s")
            for x in labels
        ],
    )
    cached = [
        r for r in rows if r["kind"] == "long" and (r.get("cached_tokens") or 0) > 0
    ]
    notes = []
    if len(recorded) > len(rows):
        notes.append(
            f"- Left out {len(recorded) - len(rows)} request(s) from rounds that"
            " did not finish."
        )
    for label in labels:
        done = sum(name == label for name, _ in finished)
        if done < meta["rounds"]:
            notes.append(f"- {label} finished {done} of {meta['rounds']} rounds.")
    if cached:
        notes.append(
            f"- {len(cached)} long request(s) hit a prefix cache, so their prefill is not cold."
        )
    unrated = sum(row["decode_tps"] is None for row in rows)
    if unrated:
        notes.append(
            f"- {unrated} request(s) returned no decode rate, so the decode rates"
            " leave them out."
        )
    unanswered = sum(row.get("content_chars") == 0 for row in rows)
    if unanswered:
        notes.append(f"- {unanswered} request(s) returned no answer.")
    # The greedy caps are meant to cut answers short.
    cut_off = sum(row["finish_reason"] == "length" for row in rows)
    if cut_off and meta.get("recommended"):
        notes.append(f"- {cut_off} request(s) ended at max_tokens.")
    spread = []
    for label in labels:
        rates = {}
        for row in by[label]:
            if row["kind"] == "short":
                rates.setdefault(row["round"], []).append(row["decode_tps"])
        means = [mean(v) for v in rates.values() if mean(v)]
        if len(means) > 1:
            spread.append(
                f"{label} {100 * (max(means) - min(means)) / min(means):.0f}%"
            )
    if spread:
        notes.append(
            "- Short-prompt decode spread between rounds: " + ", ".join(spread) + "."
        )
    return "\n".join(lines + ([""] + notes if notes else []))


def _pct(value):
    return None if value is None else 100 * value


def cmd_report(args):
    text = report(args.results)
    print(text)
    (Path(args.results) / "report.md").write_text(text + "\n")
    return 0


# ---------------------------------------------------------------- environment


def splash_command(path):
    # Path shortens "./splash" to "splash", which would run the one on PATH.
    # absolute() keeps "..", which os.path.abspath gets wrong after a symlink.
    return [str(Path(path).expanduser().absolute())] if "/" in path else [path]


def splash_version(path):
    try:
        result = subprocess.run(
            [*splash_command(path), "--version"],
            capture_output=True,
            check=False,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (result.stdout or result.stderr).strip()
    return text.splitlines()[0] if text else None


def splash_commit(path):
    """The commit of a source checkout's launcher, such as a PR's build. None for
    a launcher git does not track, such as Homebrew's inside its own repository."""
    if "/" not in path:
        return None
    folder, name = os.path.split(Path(path).expanduser())
    # A git hook exports GIT_DIR, which git obeys over -C.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        result = subprocess.run(
            # The second name fails the command unless git tracks the launcher.
            ["git", "-C", folder or ".", "rev-parse", "HEAD", f":./{name}"],
            env=env,
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
        return result.stdout.split()[0]
    return None


def machine():
    info = {"platform": sys.platform}
    if sys.platform == "darwin":
        for key, name in (
            ("chip", "machdep.cpu.brand_string"),
            ("memory_bytes", "hw.memsize"),
            ("model", "hw.model"),
        ):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                info[key] = subprocess.run(
                    ["sysctl", "-n", name],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=10,
                ).stdout.strip()
    return info


# ---------------------------------------------------------------- CLI


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def serving(p, default_out):
        p.add_argument(
            "--splash",
            default="splash",
            help="the splash launcher: `splash` on PATH, or a source checkout's ./splash",
        )
        p.add_argument("--config", default=str(DEFAULT_CONFIG))
        p.add_argument("--only", help="comma list of labels to run")
        p.add_argument(
            "--tuning", action="store_true", help="add the config's tuning entries"
        )
        p.add_argument("--port", type=int, default=8123)
        p.add_argument("--out", help=f"results directory (default: {default_out})")
        p.add_argument(
            "--ready-timeout",
            type=float,
            default=3600,
            help="seconds a start may take to reach Ready (first downloads are large)",
        )

    run = sub.add_parser("run", help="measure every model over several rounds")
    serving(run, "bench/results/DATE")
    run.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    run.add_argument("--rounds", type=int, default=3)
    run.add_argument("--warmup", type=int, default=2)
    run.add_argument("--max-tokens", type=int, default=512)
    run.add_argument("--long-max-tokens", type=int, default=256)
    run.add_argument("--no-long", dest="long", action="store_false")
    run.add_argument("--timeout", type=float, default=900)
    run.add_argument(
        "--settle", type=float, default=10, help="seconds idle between models"
    )
    run.add_argument(
        "--online",
        action="store_true",
        help="let splash ask the Hub at each start (default: --offline after prefetch)",
    )
    run.add_argument(
        "--keep-going",
        action="store_true",
        help="go on to the next model when one fails; the run still exits 1",
    )
    run.add_argument(
        "--recommended",
        action="store_true",
        help="send each model's effort from the config and no sampling fields, so"
        " splash applies the family's (default: greedy, thinking off)",
    )
    run.set_defaults(func=cmd_run)

    prefetch = sub.add_parser(
        "prefetch", help="download and first-start each model once"
    )
    serving(prefetch, "bench/results/prefetch")
    prefetch.set_defaults(func=cmd_prefetch)

    variants = sub.add_parser("variants", help="list a GGUF repository's variants")
    variants.add_argument("repo")
    variants.set_defaults(func=cmd_variants)

    rep = sub.add_parser("report", help="print and save a results directory's table")
    rep.add_argument("results")
    rep.set_defaults(func=cmd_report)
    return parser.parse_args(argv)


def interrupt(_signum, _frame):
    # The first one starts the cleanup, and no later one may cut it short. SIG_IGN
    # would make Python complain about a signal that has already arrived.
    for signum in INTERRUPTS:
        signal.signal(signum, lambda *_: None)
    raise KeyboardInterrupt


def main(argv=None):
    args = parse_args(argv)
    try:
        return args.func(args)
    except BenchError as error:
        print(f"bench: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("bench: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    # splash runs in its own session, so only this script's cleanup stops it.
    for signum in INTERRUPTS:
        if signal.getsignal(signum) != signal.SIG_IGN:  # as under nohup
            signal.signal(signum, interrupt)
    sys.exit(main())
