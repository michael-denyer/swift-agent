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

The prompt comes from `--prompt-file PATH` (a regular, non-symlink file), a positional argument, or stdin when neither is given. Only the answer goes to stdout; timing and errors go to stderr. The model's thinking is dropped from the output. The default effort is `high` (Qwen4's standard reasoning level; Qwen4 takes `low`, `high`, and `xhigh`, and splash maps `medium` to `high`, `minimal` to `low`, and `max` to `xhigh`), and the default token budget is 32768, including thinking. `--thinking-budget N` caps thinking tokens before splash closes the think block so the model still writes its answer. `--no-think` disables thinking and, when the served model's id names Qwen, applies Qwen4's published non-thinking sampling (`temperature=0.7`, `top_p=0.8`, `presence_penalty=1.5`); other families keep splash's sampling defaults for the family. [splash's API docs](https://github.com/incoai/splash/blob/main/docs/api.md) warn that penalties can make Muse Glimmer write stray text of its call tags. Thinking requests use splash's family defaults (`temperature=1.0`, `top_p=0.95`, `top_k=20` for Qwen).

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

### Against Muse Glimmer 1.5

[Muse Glimmer 1.5 30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) is a dense model: every token reads all 30B parameters, where Qwen4 reads 3B. At each model card's recommended settings, Glimmer decodes at about a third of Qwen4's rate at Unsloth's 4-bit quant and a fifth at 8-bit. It also reasons about 2.2 times as long, so a short answer takes 5 to 7 times as long. The default model stays Qwen4.

Measured on 2026-12-20 on an M5 Pro (20 GPU cores, 64 GB) with a source build of splash at commit `5ec5eb71`, the [splash 1.9.0](https://github.com/incoai/splash/releases/tag/1.9.0) release commit. Each model served alone with `--idle-release 30m --offline`, Qwen4 also with `--ple-memory off`. splash chose the drafts on its own: Inco's `incoai/Qwen4-35B-A3B-DFlash2` for Qwen4 and `meta-models/Muse-Glimmer-1.5-30B-assistant` for Glimmer. The method is the one in [Benchmarking models](#benchmarking-models): models in rotated order over several rounds, with `cached_tokens` 0 in every request. Every request returned content.

The first table uses each model card's settings, from `bench/bench.py run --rounds 5 --recommended --max-tokens 16384 --long-max-tokens 8192 --timeout 1800`. Qwen4 ran at `high` reasoning effort and Glimmer at `xhigh`, each card's default. Requests sent no sampling fields, so splash applied each family's defaults. Its `install/families.py` at `5ec5eb71` sets those to the cards' values: temperature 1.0 and top_p 0.95 for both, top_k 20 for Qwen4 and 64 for Glimmer. All 120 requests finished below the token caps. `report` does not print the ranges of round means or the draft yields after long prompts, so those were computed from each run's `requests.jsonl`.

| | Qwen4 Ora 3.5bpw, `high` | Glimmer `UD-Q4_K_XL`, `xhigh` | Glimmer `Q8_0`, `xhigh` |
| --- | ---: | ---: | ---: |
| Decode, all short prompts | 206 tok/s | 65 tok/s | 45 tok/s |
| Range of round means | 197.9–225.2 | 62.1–68.3 | 44.9–47.5 |
| Decode: prose / code / JSON | 152 / 223 / 233 | 73 / 59 / 72 | 53 / 41 / 54 |
| Decode: file edit / math / SQL | 186 / 263 / 200 | 58 / 68 / 55 | 40 / 47 / 38 |
| Reasoning tokens per short prompt | 998 | 2,201 | 2,253 |
| Seconds per short answer | 8.8 s | 43.7 s | 60.8 s |
| Decode after the 9K / 36K-source prompt | 155 / 162 | 64 / 64 | 46 / 49 |
| Time to first token, 9K / 36K source | 2.5 s / 10.1 s | 10.7 s / 41.7 s | 11.0 s / 43.0 s |
| Draft tokens per verify cycle, short / long prompts | 4.18 / 3.21 | 4.96 / 5.31 | 5.27 / 5.71 |

Short-prompt decode here is 20% lower than in the greedy table below for Qwen4 and `UD-Q4_K_XL`, and 12% lower for `Q8_0`. The ratios between the models change by 2 points at most. `UD-Q4_K_XL` runs at 32% of Qwen4's rate here and 31% greedy, and `Q8_0` at 22% and 20%. The outputs here are 4 to 7 times longer, 1.8K to 2.8K tokens against about 400. Qwen4's draft also yields fewer tokens a cycle here, 4.18 against 4.70. The cause of Glimmer's drop is not established, because its draft yield moved by 3% or less. After the long prompts Glimmer decodes faster here than greedy, 64 against 45 tok/s at 4 bits after the 36K-source prompt. Those outputs are 1.4K to 2.2K tokens here, mostly reasoning, while the greedy ones stopped at the 256-token cap. On those requests its draft yield rose from 3.6 to 5.3 tokens a cycle at 4 bits and from 3.8 to 5.7 at 8 bits. Qwen4's stayed at 3.2, and its decode after the long prompts did not change.

The second table is the greedy baseline, from `bench/bench.py run --rounds 3 --tuning`: greedy with thinking off over three rounds, with each Glimmer quant run twice, once with splash's defaults (bf16 activations) and once with `--activations auto`. Glimmer has no thinking-off mode. Its chat template takes `low`, `medium`, `high` or `xhigh`, so splash renders a request at `low` and opens the answer before any reasoning.

| | Qwen4 Ora 3.5bpw | Glimmer `UD-Q4_K_XL` | Glimmer `Q8_0` | `UD-Q4_K_XL`, `--activations auto` | `Q8_0`, `--activations auto` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode, all short prompts | 259 tok/s | 82 tok/s | 51 tok/s | 82 tok/s | 51 tok/s |
| Range of round means | 255.3–265.0 | 76.6–82.4 | 50.0–51.9 | 80.5–82.7 | 50.6–51.5 |
| Decode: prose / code / JSON | 145 / 257 / 259 | 47 / 81 / 76 | 27 / 50 / 50 | 47 / 84 / 74 | 29 / 52 / 50 |
| Decode: file edit / math / SQL | 354 / 306 / 240 | 113 / 85 / 86 | 72 / 58 / 49 | 115 / 85 / 86 | 72 / 56 / 48 |
| Decode after the 9K / 36K-source prompt | 153 / 161 | 45 / 45 | 32 / 31 | 47 / 52 | 32 / 30 |
| Cold prefill, 9K / 36K source | 3,224 / 3,043 tok/s | 681 / 653 tok/s | 667 / 636 tok/s | 696 / 684 tok/s | 759 / 722 tok/s |
| Time to first token, 9K / 36K source | 2.4 s / 9.8 s | 10.7 s / 41.9 s | 10.9 s / 43.0 s | 10.4 s / 40.0 s | 9.6 s / 37.9 s |
| Draft tokens per verify cycle, short prompts | 4.70 | 5.12 | 5.12 | 5.13 | 5.13 |
| Engine footprint, idle after load | 29 GiB | 21 GiB | 35 GiB | 21 GiB | 34 GiB |
| Download, model, vision projector and draft | 28.7 GB | 25.1 GB | 39.0 GB | same files | same files |

Glimmer's decode tracks the size of its weights: `Q8_0` holds 1.9 times the bytes of `UD-Q4_K_XL` and decodes 1.6 times slower. Its prefill does not: the two quants prefill within 3% of each other although their weights differ 1.9 times, which points to compute as the limit. The draft probably carries most of Glimmer's decode speed, at 5.12 tokens a verify cycle; without speculation, 51 tok/s at 8 bits would mean reading about 30 GB of weights 51 times a second. splash has no option to turn the draft off, so this was not measured.

`--activations auto` makes `Q8_0` prefill 14% faster (636 to 722 tok/s on the 36K-source prompt, with round ranges of 626–638 and 718–722 that do not overlap), which cuts time to first token from 43.0 s to 37.9 s. It does not change `Q8_0` decode. For `UD-Q4_K_XL` it makes 36K-source prefill 5% faster (653 to 684 tok/s, round ranges 625–659 and 681–692) and leaves short-prompt decode within noise. Its rise from 45 to 52 tok/s after the 36K-source prompt is not consistent across rounds (44.9 to 51.9 tok/s with `auto`, 43.9 to 48.3 without). splash's start log shows why: on `Q8_0`, `auto` used int8 in prefill chunks of more than 64 rows and in attention queries over long histories, and on `UD-Q4_K_XL`, a K-quant, only in the attention queries.

These numbers have limits:

- The two families use different tokenizers. Glimmer reads the long prompts as 7.3K and 27.4K tokens, Qwen4 as 7.7K and 29.8K, so on this source a Glimmer token carries 6 to 9% more text and its tok/s understate its text rate by that much.
- Both runs are on one Mac. Sampled, short-prompt decode moved between rounds by 14% for Qwen4, 10% for `UD-Q4_K_XL` and 6% for `Q8_0`. Greedy, it moved by 8% for `UD-Q4_K_XL` and by 2 to 4% for the others. A VM and a vector database stayed resident through both runs, and a type checker's language server through the greedy run, all idle. 7.3 to 7.7 GB of the 8 GB swap file was in use.
- Seconds per answer depend on the effort. `swift-ask` sends `high` to every model by default, which for Glimmer is one level below its card's `xhigh` and was not measured.
- The build is a source build at the splash 1.9.0 release commit, not the packaged 1.9.0 binary. On splash 1.8.2 in a single round of the same benchmark, Qwen4 decoded the short prompts at 245 tok/s and prefilled the 36K-source prompt at 2,337 tok/s.
- Greedy, Qwen4 decoded the short prompts at 259 tok/s here and at 191 tok/s in [Against Unsloth's `UD-Q4_K_M`](#against-unsloths-ud-q4_k_m), and after the long prompts at 153 and 161 tok/s here against 245 and 232 there. That run used splash 1.8.0, a different script that took the median over requests, and long prompts of 8.9K and 36K tokens against 7.7K and 29.8K here, and Qwen4's requests there ran under a median 1-minute load of 20 (8 to 32). The load likely explains part of the short-prompt gap; the cause of the long-prompt gap is not established. Compare numbers within one table, not across the two.
- Only speed was measured, not accuracy.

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
bench/bench.py run --rounds 5 --recommended --max-tokens 16384 --long-max-tokens 8192 --timeout 1800
bench/bench.py report bench/results/DATE                     # reprint and save report.md
```

`--splash PATH` runs a source checkout's `./splash` instead of the one on `PATH`, for example a pull request's build; the report records the checkout's commit. Compare models on the same splash build, since splash releases change speed too. Each request is greedy with thinking off. `--recommended` instead sends each model's `effort` from `bench/models.json`, its model card's default: `high` for Qwen4 and `xhigh` for Glimmer. It sends no sampling fields, so splash applies the family's published sampling. Its report adds reasoning tokens and seconds per short answer, and counts answers that the token cap cut off, which the larger caps in the command above avoid. The short prompts are prose, code, JSON, a file edit, math, and SQL, capped at 512 tokens. The long prompts are this Python's standard-library source, sized for an estimated 9K and 36K tokens (Qwen4 reads them as 7.7K and 29.8K tokens, Glimmer as 7.3K and 27.4K), each behind a fresh nonce so no prefix cache holds them. Rates come from the server's own `timings`, and the report gives the median over rounds of each round's mean, plus the draft's tokens per cycle and acceptance. Results go to `bench/results/`, which git ignores, and `run` refuses an `--out` directory that already holds files. `--keep-going` moves on when a model fails and tries it again in the next round; the report leaves out the unfinished round and says how many the model finished, and the run exits with status 1. The report also counts requests that returned no decode rate or no answer. Quit other heavy work first: in [Against Unsloth's `UD-Q4_K_M`](#against-unsloths-ud-q4_k_m), measured on a loaded Mac, the baseline moved 20% between rounds.

## Startup

The first start downloads the model into the Hugging Face Hub cache, so the ready wait is 60 minutes. With cached weights, the 3.5bpw build reached Ready in about 35 seconds on its first load on 2026-12-12; later starts depend on whether the weights are still in the file cache. splash releases the weights after 10 idle minutes, or after `--idle-release` if set, and reloads them on the next request.

## Structure

- `agents/swift.md` is the Claude Code subagent definition.
- `swift-ask` is the client and launcher. Python standard library only.
- `install.sh` links the Swift launcher and agent definition into place.
- `assets/swift-architecture.png` illustrates the request and startup flow.
- `bench/` holds the speed benchmark: `bench.py`, the models it serves (`models.json`), and its prompts (`prompts.json`).
- `tests/` holds the unit tests, run with `python3 -m unittest discover -s tests`. CI runs them, and runs the pre-commit hooks (private-key detection, ruff, ty, markdownlint) over all files; `prek run --all-files` does the same locally. The gitleaks hook checks staged changes on commit, and the Secret scan workflow scans the commits of each pull request and each push to `main`.

## Limits

Text and images only. The local model has no tools, file access, or memory of earlier calls. Include file contents, constraints, and the expected output format in each task. Allow extra time for the first download and cold starts.
