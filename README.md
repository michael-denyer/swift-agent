# Swift Agent

A Claude Code subagent that runs a local model on Apple Silicon. The `swift` agent uses [splash](https://github.com/incoai/splash) to serve the 3.5bpw build of Ora Computing's [Qwen4-35B-A3B GGUF](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF). The server starts itself on the first request.

## Quick start

Requires Python 3 and splash. Qwen4 support arrived in splash 1.7.6, and this model was tested with splash 1.8.0 (`brew upgrade incoai/tap/splash` on an older install). [splash requires an M3 or newer Mac with macOS 26.4 or later](https://github.com/incoai/splash#quick-start). The first request downloads about 29 GB: two weight shards, the vision projector, and the DFlash2 draft. Run it in a terminal so the download does not hit Claude Code's 10-minute Bash timeout.

```bash
brew install python incoai/tap/splash
git clone https://github.com/michael-denyer/swift-agent.git
./swift-agent/install.sh
```

Make sure `~/.local/bin` is on your `PATH`, then try:

```bash
swift-ask --no-think "What is 17 * 23? Reply with the number only."
```

In Claude Code, ask for the `swift` agent by name, or say "use the local model". The installer links `swift-ask` into `~/.local/bin/` and `agents/swift.md` into `~/.claude/agents/`. The first request downloads the model from Hugging Face; later requests use the cached weights.

## How it works

![Claude Code's main session calls the swift subagent, which runs swift-ask. swift-ask checks GET /ready on 127.0.0.1:8000 and starts splash serve if it is down. splash runs Swift 1.5 Q4_K_M GGUF on Apple Silicon.](assets/swift-architecture.png)

The graphic shows Swift 1.5, an earlier default; the flow is the same for every model. `SWIFT_MODEL` changes the model served by splash.

The subagent relays the task to `swift-ask` and returns the local model's answer. The model sees only the prompt it receives, so the subagent includes the context it needs.

`swift-ask` decides what to do from `GET /ready` and its pidfile:

| Ready | Pidfile process | Action |
| --- | --- | --- |
| ok | any | Use the running server. |
| down | alive | Wait. Another caller is starting it. |
| down | dead or missing | Remove the stale pidfile, start the server, wait. |

An exclusive lock on the start path means concurrent callers produce one server. The launcher starts `splash serve --model "$SWIFT_MODEL" --port "$SWIFT_PORT" --host 127.0.0.1 --no-webui` plus any `SWIFT_SERVE_ARGS` detached, using the defaults below when the variables are unset, and bypasses HTTP proxy settings for all `127.0.0.1` requests. Its pidfile identity check requires a `splash serve` command line with this launcher's model and port. If the server dies while starting, `swift-ask` exits nonzero and prints the tail of the server log.

## Usage

```text
swift-ask [--no-think] [--effort {max,xhigh,high,medium,low,minimal}] [--max-tokens N] [--thinking-budget N] [--system TEXT] [--prompt-file PATH] [--image PATH ...] [PROMPT]
swift-ask --status
swift-ask --stop
```

The prompt comes from `--prompt-file PATH` (a regular, non-symlink file), a positional argument, or stdin when neither is given. Only the answer goes to stdout; timing and errors go to stderr. The model's thinking is dropped from the output. The default effort is `high` (Qwen4's standard reasoning level; Qwen4 takes `low`, `high`, and `xhigh`, and splash maps `medium` to `high`, `minimal` to `low`, and `max` to `xhigh`), and the default token budget is 32768, including thinking. `--thinking-budget N` caps thinking tokens before splash closes the think block so the model still writes its answer. `--no-think` disables thinking and, when the served model's id names Qwen, applies Qwen4's published non-thinking sampling (`temperature=0.7`, `top_p=0.8`, `presence_penalty=1.5`); other families, such as Muse Glimmer, on which a presence penalty makes the model write stray tag text, keep splash's defaults from their own generation config. Thinking requests use splash's family defaults (`temperature=1.0`, `top_p=0.95`, `top_k=20` for Qwen).

`--image PATH` attaches an image file to the prompt, and it can be repeated. `swift-ask` reads each file before it starts the server and stops with an error when a file is missing or its extension is not an image type. splash loads the model's vision projector at start. Ora's model card says Ora did not evaluate vision; on 2026-12-12 the 3.5bpw build read the host and port in this repository's architecture diagram correctly.

```bash
swift-ask --no-think --image invoice.png "What is the invoice number and the total due?"
```

A server started with `--language-only`, as earlier versions of this launcher did, answers image requests with `HTTP 400: image input is not supported: this model is serving without vision`. Run `swift-ask --stop` once, and the next request starts a server with vision.

| Variable | Default | Purpose |
| --- | --- | --- |
| `SWIFT_HOME` | `~/.local/share/swift` | Logs, pidfile, start lock. |
| `SWIFT_MODEL` | `oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw` | The model splash serves, as `splash serve --model` takes it. |
| `SWIFT_PORT` | `8000` | Server port on `127.0.0.1`, splash's default. |
| `SWIFT_SERVE_ARGS` | *(unset)* | Extra shell-quoted flags appended to `splash serve`, e.g. `--ple-memory off --idle-release 30m --offline` on 64 GB+ Macs once weights are cached. `--offline` also stops splash from fetching new drafts and model revisions; see [Keeping the model current](#keeping-the-model-current). |

The launcher checks `GET /ready`, reads the model id from `GET /v1/models`, and sends requests to `POST /v1/chat/completions` without streaming.

## Model

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a mixture-of-experts vision-language model with 3B of its 35B parameters active per token, a native 1M-token context window (1,048,576 tokens), and a Per-Layer Embedding (PLE) n-gram table of 20B parameters. Its chat template supports `low`, `high`, and `xhigh` reasoning efforts, plus `--no-think`.

Ora Computing's 3.5bpw build (3.45 bits per weight) quantizes the first shard to 15.49 GB. The second shard, the 11.52 GB n-gram table, and the 0.90 GB `mmproj` vision projector are Unsloth's files, unchanged. Ora's model card reports that it keeps 99.7% of the BF16 model's accuracy, averaged over IFEval, AIME25, MBPP+, and BFCL single- and multi-turn. It is licensed Apache 2.0. splash serves it with a DFlash2 draft (0.79 GB) that it selects on its own; as of splash 1.8.0 that is Inco's `incoai/Qwen4-35B-A3B-DFlash2`.

It has been tested only on a 64 GB Mac. Idle after load, the engine used 18 GB with splash's default memory flags, and 29 GiB with `--ple-memory off`, which keeps the 11 GB n-gram table in memory instead of streaming it from the SSD.

### Against Unsloth's `UD-Q4_K_M`

Measured with splash 1.8.0 on an M5 Pro (20 GPU cores, 64 GB) on 2026-12-12, with each model serving alone, `--ple-memory off --idle-release 30m --offline`, thinking off, and requests sent with `temperature: 0`. All three loaded Inco's draft. Accuracy ran twice per model. Speed is the median over three server starts in rotated order, on six short prompts (prose, code, JSON, a file edit, math, SQL; output capped at 512 tokens) and two long ones (8.9K and 36K tokens of Python standard-library source), with `cached_tokens` 0 in every request.

| | Unsloth `UD-Q4_K_M` | Ora 3.5bpw | Ora 2.6bpw |
| --- | ---: | ---: | ---: |
| HumanEval pass@1, 164 problems, two runs | 153, 150 | 153, 151 | 151, 152 |
| GSM8K, 200 sampled problems, two runs | 196, 196 | 194, 195 | 193, 191 |
| Decode, all short prompts | 165 tok/s | 191 tok/s | 218 tok/s |
| Decode: prose / code / JSON | 109 / 176 / 168 | 124 / 200 / 187 | 135 / 244 / 203 |
| Decode: file edit / math / SQL | 164 / 204 / 160 | 187 / 239 / 194 | 223 / 248 / 197 |
| Decode after an 8.9K / 36K-token prompt | 192 / 189 | 245 / 232 | 224 / 220 |
| Cold prefill, 8.9K / 36K tokens | 2,291 / 2,192 tok/s | 2,504 / 2,405 tok/s | 2,290 / 2,203 tok/s |
| Time to first token, 8.9K / 36K tokens | 3.9 s / 16.4 s | 3.6 s / 15.0 s | 3.9 s / 16.4 s |
| Engine footprint, idle, splash default memory flags | 25 GB | 18 GB | 14 GB |
| Engine footprint, idle, with `--ple-memory off` | 36 GiB | 29 GiB | 25 GiB |
| Download, two shards and vision projector | 36.1 GB | 27.9 GB | 24.3 GB |

Greedy output on splash is not repeatable, which is why accuracy ran twice. GSM8K was steady: the baseline gave the same result on all 200 problems in both runs, and 3.5bpw failed one problem twice that the baseline solved. 2.6bpw failed three such problems, and none went the other way. HumanEval was noisier, with 3 to 7 problems per model passing in one run and failing in the other, and the problems one model failed twice while the other passed were balanced in both directions.

Both Ora builds decoded faster than the baseline in every round: 3.5bpw by 9 to 23% per round and 2.6bpw by 21 to 40%. The baseline's own mean moved 20% between rounds, so the size of the 3.5bpw gain is uncertain. Other work on the Mac put the median load average at 7 to 20 during these runs, so the rates are likely below what an idle Mac reaches. Draft tokens accepted per cycle were within about 12% across the three models, so the gain most likely comes from reading fewer weight bytes per token; that is not profiled. Prefill and time to first token show no clear difference. Concurrent requests, tool calling, and quality with thinking on were not measured here; Ora's model card reports tool-calling (BFCL) results.

If splash's downloader stalls, `hf download oracomputing/Qwen4-35B-A3B-Ora-GGUF Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf mmproj-Qwen4-35B-A3B-BF16.gguf` fills the same Hugging Face cache, and splash reuses the files.

### Keeping the model current

`--offline` stops splash from contacting the Hugging Face Hub, so a server started with it never picks up a new draft or a new Ora revision. After upgrading splash, or when Ora publishes a new revision, run one start without `--offline` on a spare port, and press Ctrl+C once it prints Ready:

```bash
splash serve --model oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw --ple-memory off --port 8123
```

The previous revision's files stay in the Hugging Face cache until you delete them.

### Switching models

`SWIFT_MODEL` takes any Hugging Face `REPO:VARIANT` that `splash serve --model` accepts; check [splash's supported formats](https://github.com/incoai/splash/blob/main/DEVELOPMENT.md#gguf-targets) first. It selects what splash starts, and does not replace a server already answering on `SWIFT_PORT`: the launcher reuses that server and its reported model id. Stop the server **before** changing the variable:

```bash
swift-ask --stop
export SWIFT_MODEL='REPO:VARIANT'
swift-ask --no-think "What is 17 * 23? Reply with the number only."
swift-ask --status
```

To use that model from Claude Code, start a new Claude Code session from the same shell after exporting the variable, then ask for the `swift` agent. An already running Claude Code session will not inherit a later shell export. To return to the default, run `swift-ask --stop` while the override is still set, then `unset SWIFT_MODEL` before the next request.

Use a distinct `SWIFT_HOME` **and** `SWIFT_PORT` for each server if you keep several models running, and pass the same settings to its requests, `--status`, and `--stop` commands.

### Benchmarking models

`bench/bench.py` measures decode speed for the models in `bench/models.json`, one server at a time, on a port of its own (8123), so a running `swift-ask` server on 8000 is not touched. It needs only Python 3, like `swift-ask`. Run it from a terminal, not through Claude Code, because the first downloads take longer than its Bash timeout.

```bash
bench/bench.py variants unsloth/Muse-Glimmer-1.5-30B-GGUF   # check the REPO:VARIANT names
bench/bench.py prefetch                                      # download each model and start it once
bench/bench.py run --rounds 3                                # measure, offline, in rotated order
bench/bench.py run --rounds 3 --tuning                       # also the tuning entries
bench/bench.py report bench/results/DATE                     # reprint and save report.md
```

`--splash PATH` runs a source checkout's `./splash` instead of the one on `PATH`, for example a pull request's build; the report records the checkout's commit. Compare models on the same splash build, since splash releases change speed too. Each request is greedy with thinking off. The short prompts are prose, code, JSON, a file edit, math, and SQL, capped at 512 tokens. The long prompts are about 9K and 36K tokens of this Python's standard-library source, behind a fresh nonce so no prefix cache holds them. Rates come from the server's own `timings`, and the report gives the median over rounds of each round's mean, plus the draft's tokens per cycle and acceptance. Results go to `bench/results/`, which git ignores. Quit other heavy work first: load on the Mac moved the baseline by 20% between rounds in the comparison above.

## Startup

The first start downloads the model into the Hugging Face Hub cache, so the ready wait is 60 minutes. With cached weights, the 3.5bpw build reached Ready in about 35 seconds on its first load on 2026-12-12; later starts depend on whether the weights are still in the file cache. splash releases the weights after 10 idle minutes, or after `--idle-release` if set, and reloads them on the next request.

## Structure

- `agents/swift.md` is the Claude Code subagent definition.
- `swift-ask` is the client and launcher. Python standard library only.
- `install.sh` links the Swift launcher and agent definition into place.
- `assets/swift-architecture.png` illustrates the request and startup flow.
- `bench/` holds the speed benchmark: `bench.py`, the models it serves (`models.json`), and its prompts (`prompts.json`).
- `tests/` holds the unit tests, run with `python3 -m unittest discover -s tests`. CI runs them, and runs the pre-commit hooks (private-key detection, ruff, ty, markdownlint) over all files; `prek run --all-files` does the same locally. The gitleaks hook checks staged changes on commit, and the Secret scan workflow scans each push's commits.

## Limits

Text and images only. The local model has no tools, file access, or memory of earlier calls. Include file contents, constraints, and the expected output format in each task. Allow extra time for the first download and cold starts.
