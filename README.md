# Swift Agent

A Claude Code subagent that runs local models on Apple Silicon. The `swift` agent uses [splash](https://github.com/incoai/splash), with Unsloth's [Qwen4-35B-A3B GGUF (`UD-Q4_K_M`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) as its default model. It can also select other compatible models, including [Qwen4-35B-A3B MLX 4-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit), PrismML's [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), and ukisai's [Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF) and [Swift Bonsai 2](https://huggingface.co/ukisai/Swift-Bonsai-2-GGUF). The server starts itself on the first request.

## Quick start

Requires Python 3 and splash 1.7.6 or later (`brew upgrade incoai/tap/splash` on an older install). [splash requires an M3 or newer Mac with macOS 26.4 or later](https://github.com/incoai/splash#quick-start); Qwen4-35B-A3B `UD-Q4_K_M` requires at least 24 GB of unified memory and downloads about 37 GB on its first request (weights, vision projector, and the DFlash2 draft: Inco's as of splash 1.8.0, RadixArk's before). Run the first request in a terminal so the initial download does not hit Claude Code's 10-minute Bash timeout. Ternary Bonsai 2.5 downloads about 12 GB total (7.3 GB weights) and Swift 1.5 downloads about 17.4 GB of weights.

```bash
brew install python incoai/tap/splash
git clone https://github.com/michael-denyer/swift-agent.git
./swift-agent/install.sh
```

Make sure `~/.local/bin` is on your `PATH`, then try:

```bash
swift-ask --no-think "What is 17 * 23? Reply with the number only."
```

In Claude Code, ask for the `swift` agent by name, or say "use the local model". The installer links `swift-ask` into `~/.local/bin/` and `agents/swift.md` into `~/.claude/agents/`. Swift's first request downloads the selected model from Hugging Face; later requests use the cached weights.

## How it works

![Claude Code's main session calls the swift subagent, which runs swift-ask. swift-ask checks GET /ready on 127.0.0.1:8000 and starts splash serve if it is down. splash runs Swift 1.5 Q4_K_M GGUF on Apple Silicon.](assets/swift-architecture.png)

The graphic shows Swift 1.5; the flow is the same for every model. `SWIFT_MODEL` changes the model served by splash.

The subagent relays the task to `swift-ask` and returns the local model's answer. The model sees only the prompt it receives, so the subagent includes the context it needs.

`swift-ask` decides what to do from `GET /ready` and its pidfile:

| Ready | Pidfile process | Action |
|---|---|---|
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

The prompt comes from `--prompt-file PATH` (a regular, non-symlink file), a positional argument, or stdin when neither is given. Only the answer goes to stdout; timing and errors go to stderr. The model's thinking is dropped from the output. The default effort is `high` (Qwen4's standard reasoning level; Qwen4 takes `low`, `high`, and `xhigh`, and splash maps `medium` to `high`, `minimal` to `low`, and `max` to `xhigh`), and the default token budget is 32768, including thinking. `--thinking-budget N` caps thinking tokens before splash closes the think block so the model still writes its answer. `--no-think` disables thinking and applies Qwen4's published non-thinking sampling (`temperature=0.7`, `top_p=0.8`, `presence_penalty=1.5`); thinking requests use splash's Qwen defaults (`temperature=1.0`, `top_p=0.95`, `top_k=20`).

`--image PATH` attaches an image file to the prompt, and it can be repeated. `swift-ask` reads each file before it starts the server and stops with an error when a file is missing or its extension is not an image type. splash loads the model's vision projector at start: Qwen4-35B-A3B, Bonsai 2.5, and Swift 1.5 all have one. With the projector, an idle Bonsai 2.5 server allocated about 11.7 GB, against 10.3 GB without it.

```bash
swift-ask --no-think --image invoice.png "What is the invoice number and the total due?"
```

A server started with `--language-only`, as earlier versions of this launcher did, answers image requests with `HTTP 400: image input is not supported: this model is serving without vision`. Run `swift-ask --stop` once, and the next request starts a server with vision.

| Variable | Default | Purpose |
|---|---|---|
| `SWIFT_HOME` | `~/.local/share/swift` | Logs, pidfile, start lock. |
| `SWIFT_MODEL` | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | The model splash serves, as `splash serve --model` takes it. |
| `SWIFT_PORT` | `8000` | Server port on `127.0.0.1`, splash's default. |
| `SWIFT_SERVE_ARGS` | *(unset)* | Extra shell-quoted flags appended to `splash serve`, e.g. `--ple-memory off --idle-release 30m --offline` on 64 GB+ Macs once weights are cached. `--offline` also stops splash from fetching new drafts and model revisions; see [Keeping Qwen4 current](#keeping-qwen4-current). |

The launcher checks `GET /ready`, reads the model id from `GET /v1/models`, and sends requests to `POST /v1/chat/completions` without streaming.

## Choose a model

| Model | Agent and launcher | Selection |
|---|---|---|
| Qwen4-35B-A3B GGUF | `swift` / `swift-ask` | Default: `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`. |
| Qwen4-35B-A3B MLX | `swift` / `swift-ask` | Set `SWIFT_MODEL=mlx-community/Qwen4-35B-A3B-4bit`. |
| Ternary Bonsai 2.5 27B | `swift` / `swift-ask` | Set `SWIFT_MODEL=prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0`. |
| Swift 1.5 | `swift` / `swift-ask` | Set `SWIFT_MODEL=ukisai/Swift-1.5-Qwen3.8-27B-GGUF:Q4_K_M`. |
| Swift Bonsai 2 | `swift` / `swift-ask` | Set `SWIFT_MODEL=ukisai/Swift-Bonsai-2-GGUF:PQ2_0`. |

### Qwen4-35B-A3B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a mixture-of-experts vision-language model with 3B of its 35B parameters active per token, a native 1M-token context window (1,048,576 tokens), and a Per-Layer Embedding (PLE) n-gram table of 20B parameters. splash 1.7.6 added it. The default is Unsloth's `UD-Q4_K_M` GGUF: two shards and the `mmproj-BF16` vision projector, 36.1 GB, which splash serves with a DFlash2 draft (0.8 GB) it selects on its own. As of splash 1.8.0 that draft is Inco's `incoai/Qwen4-35B-A3B-DFlash2`, fine-tuned from RadixArk's draft on long contexts; before that it was `RadixArk/Qwen4-35B-A3B-Dflash2`. splash keeps the routed experts in memory and streams the 11 GB n-gram table from the SSD. On a 24 GB Mac it streams the experts too, and decodes more slowly. By default `--ple-memory`, `--expert-memory`, and `--sparse-kv-memory` are all `auto`.

`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` is Splash 1.7.6's top suggested model (~37 GB total download, minimum 24 GB unified memory); `mlx-community/Qwen4-35B-A3B-4bit` is an alternative (~33 GB download). Qwen4's chat template supports `low`, `high`, and `xhigh` reasoning efforts (plus `--no-think`); `high` is Qwen4's default for general tasks.

Measured with splash 1.7.6 on an M5 Pro (20 GPU cores, 64 GB) on 2026-12-04, at temperature 0 with thinking off, one run each:

| | Qwen4 `UD-Q4_K_M` | Bonsai 2.5 `PQ2_0` |
|---|---:|---:|
| HumanEval pass@1, 164 problems | 155 | 154 |
| GSM8K, 200 sampled problems | 196 | 195 |
| Single-request decode, 512 tokens | 96–143 tok/s | 61–93 tok/s |
| 4-request combined decode | 217 tok/s | 159 tok/s |
| Cold prefill, 9.7K and 37.6K tokens | 1,695–1,843 tok/s | 378–465 tok/s |
| Engine memory, idle after load | 25 GB | 10 GB |

The quality differences are within run-to-run noise: splash notes that greedy output can vary between runs, and both benchmarks sit near their ceiling. Other work kept the Mac's load average between 6 and 9 during the speed runs of both models, so the rates are likely below what an idle Mac reaches.

Measured with splash 1.8.0 on an M5 Pro (20 GPU cores, 64 GB) on 2026-12-09, with `--ple-memory off --idle-release 30m --offline`, thinking off, and requests sent with `temperature: 0`. The prompts were six short ones (prose, code, JSON, a file edit, math, SQL; 62 to 515 tokens long, output capped at 512 tokens) and two long ones (8.9K and 36K tokens of Python standard-library source). Each prompt began with a tag unique to its pass, and `cached_tokens` was 0 in all 252 requests. The math prompt stopped before the cap in 9 of the 198 measured requests (463 to 509 tokens). Medians over three server starts, with 9 requests per short prompt and 6 per long one:

| | `UD-Q4_K_M` with Inco's draft |
|---|---:|
| Decode: prose / code / JSON | 104 / 164 / 165 tok/s |
| Decode: file edit / math / SQL | 161 / 186 / 153 tok/s |
| Decode after an 8.9K / 36K-token prompt | 179 / 178 tok/s |
| Cold prefill, 8.9K / 36K tokens | 1,891 / 2,024 tok/s |
| Time to first token, 8.9K / 36K tokens | 4.7 s / 17.8 s |
| Ready with cached weights, five starts | about 7 to 17 s (20 s on the first start after the update) |

Within one decode cell the slowest request was up to 20% below the median (prose, 83 to 109 tok/s). The spread was wider on the 36K prompt: its slowest cold prefill was 1,500 tok/s (26% below the median) and its slowest time to first token was 24.0 s (35% above). Three identical `temperature: 0` requests on one server returned three different texts, so the runs were not repeatable and the decode rates mix engine speed with differences in the text generated.

Against splash 1.7.7 (the copy inside Splash.app, whose engine is a different binary from 1.8.0's) with RadixArk's draft, on the same weights and flags, decode speed showed no clear difference. The runs were in rotated order over three rounds. The paired ratio of 1.8.0 with Inco's draft to 1.7.7 had a median of 1.05 on short prompts (range 0.80 to 1.19) and 1.05 on long ones (0.91 to 1.22), but the ratio of mean decode rates in each round, on short prompts, was 0.97, 1.08 and 1.07. The 1.8.0 engine with RadixArk's draft against 1.7.7 had a median of 1.02 (0.75 to 1.19), and the per-round ratio was 0.86, 1.04 and 1.07. Inco's draft against RadixArk's on 1.8.0 had a median of 1.05 on short prompts (0.89 to 1.34), and the per-round ratio was 1.13, 1.03 and 1.00. Tokens per cycle with Inco's draft against RadixArk's on 1.8.0 were 4.9 against 4.7 on short prompts and 5.8 against 5.4 on long ones. One arm's mean moved by up to 32% between rounds (123, 150 and 162 tok/s for 1.8.0 with RadixArk's draft), more than any of these gaps. Left alone, the 1.7.7 copy loaded Inco's draft once it was cached, so RadixArk's was pinned with `--draft-model`. The release notes' 16.5% (replayed agent turns, 1.7.8, a 48 GB M5 Pro) was not reproduced with these prompts, and this test cannot say whether it holds for theirs. Prefill and time to first token showed no consistent difference between versions.

On 2026-12-04 splash's downloader stalled twice partway through this model. If it stops making progress, `hf download unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf mmproj-BF16.gguf` fills the same Hugging Face cache, and splash reuses the files.

### Keeping Qwen4 current

`--offline` stops splash from contacting the Hugging Face Hub, so a server started with it never picks up a new draft or a new Unsloth revision. After upgrading splash, or when Unsloth publishes a new revision, run one start without `--offline` on a spare port, and press Ctrl+C once it prints Ready:

```bash
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --ple-memory off --port 8123
```

splash reuses the unchanged tensors of the cached file. On 2026-12-09 it fetched 0.61 GB to update `UD-Q4_K_M` shard 1 (23.66 GB) after Unsloth replaced the model's MTP layer, plus 0.79 GB for Inco's draft. The previous revision's files stay in the Hugging Face cache; here that was about 22 GiB until the old shard was deleted.

### Ternary Bonsai 2.5 27B

[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) is PrismML's ternary build of Qwen3.8-27B. On splash 1.7.3, use its `PQ2_0` GGUF (7.3 GB), which splash serves with the `incoai/Qwen3.8-27B-DFlash2` draft it selects on its own. splash refuses the repository's `Q2_0` file at load, has no `PTQ1_0` support, and runs the `PQ2_0-mtp` file no faster than `PQ2_0`.

Measured with splash 1.7.3 on an M5 Pro (20 GPU cores, 64 GB) on 2026-11-26, against Swift 1.5 `Q4_K_M` on the same Mac, at temperature 0 and with thinking off unless stated:

| | Bonsai 2.5 `PQ2_0` | Swift 1.5 `Q4_K_M` |
|---|---:|---:|
| HumanEval pass@1, 164 problems | 157 | 154–156 |
| GSM8K, 200 sampled problems | 190–193 | 192–193 |
| Single-request decode, fresh server | 64–145 tok/s | 45–87 tok/s |
| 4-request combined decode, fresh server | 168 tok/s | 114 tok/s |
| Cold prefill, 8.7K and 35K tokens | 455–523 tok/s | 600–693 tok/s |
| Engine memory, idle after load | 10–12 GB | 20–22 GB |

Bonsai 2.5 prefills more slowly because splash's Neural Engine FFN split requires unrotated quantized projections, so its prefill runs on the GPU alone. With `--disable-ane`, Swift 1.5 prefilled at 432–533 tok/s, level with Bonsai 2.5. Decode rates vary with content: code ran fastest and prose slowest for both models.

### Swift Bonsai 2

[Swift Bonsai 2](https://huggingface.co/ukisai/Swift-Bonsai-2-GGUF) is ukisai's ternary Swift model. Its `PQ2_0` GGUF is about 7.2 GB. [splash supports this ternary format](https://github.com/incoai/splash#quick-start); its supported formats do not include the `PTQ1_0` variant. The switch below was tested through inference on splash 1.3.1 on an M5 Pro on 2026-10-13.

From the shell with your current model configuration, stop its server **before** changing `SWIFT_MODEL`:

```bash
swift-ask --stop
export SWIFT_MODEL='ukisai/Swift-Bonsai-2-GGUF:PQ2_0'
swift-ask --no-think "What is 17 * 23? Reply with the number only."
```

To use that model from Claude Code, start a new Claude Code session from the same shell after exporting the variable, then ask for the `swift` agent. An already running Claude Code session will not inherit a later shell export.

`SWIFT_MODEL` selects what splash starts. It does not replace a server already answering on `SWIFT_PORT`: the launcher reuses that server and its reported model id. To return to the default, run `swift-ask --stop` while the override is still set, then `unset SWIFT_MODEL` before the next request.

```bash
swift-ask --stop
unset SWIFT_MODEL
swift-ask --no-think "What is 17 * 23? Reply with the number only."
swift-ask --status
```

Both directions were verified: the arithmetic request returned `391`, and `--status` identified the selected model each time. Both models also returned `46` for `12 + 34` with `--effort medium`, exercising reasoning as well as `--no-think`.

### Other ukisai models

Set `SWIFT_MODEL` to the Hugging Face `ukisai/REPO:VARIANT` accepted by `splash serve --model`. Choose a model architecture and quantization from [splash's supported formats](https://github.com/incoai/splash/blob/main/DEVELOPMENT.md#gguf-targets); a ukisai model name alone does not establish compatibility. For example, the [Swift 1.5 GGUF repository](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/tree/main) also provides `Q5_K_M`:

```bash
swift-ask --stop
export SWIFT_MODEL='ukisai/Swift-1.5-Qwen3.8-27B-GGUF:Q5_K_M'
swift-ask --effort medium "Explain this code: ..."
```

That variant needs more disk and memory than the default. Use a distinct `SWIFT_HOME` **and** `SWIFT_PORT` for each server if you keep several models running, and pass the same settings to its requests, `--status`, and `--stop` commands.

## Model and performance

Swift 1.5 uses ukisai's GGUF release because splash 1.3.1 stopped loading Splash packages ([incoai/splash#335](https://github.com/incoai/splash/pull/335)). The MLX release `ukisai/Swift-1.5-4bit-MLX` returned mixed-script output on splash 1.3.1, with or without `--disable-ane`, measured on an M5 Pro on 2026-10-13. This repository uses the GGUF release. Its weights are under the swift-open-license-1.0 carried by the model repository.

The first start downloads the selected model bundle into the Hugging Face Hub cache — about 37 GB for the default Qwen4-35B-A3B `UD-Q4_K_M` (weights, vision projector, and DFlash2 draft), about 12 GB total (7.3 GB weights) for Bonsai 2.5, and 17.4 GB of weights for Swift 1.5 — so the ready wait is 60 minutes. Cached startup time varies with loading and Neural Engine calibration. With cached weights, Qwen4 reached Ready in 10 to 20 seconds on an M5 Pro on 2026-12-04. Bonsai 2.5 reached Ready in 8 to 17 seconds and Swift 1.5 in 11 to 13 seconds on an M5 Pro on 2026-11-26. splash releases the weights after 10 idle minutes and reloads them on the next request.

### Inference and switching validation

Measured on 2026-10-13 with splash 1.3.1 on an M5 Pro with 20 GPU cores. Each model was warmed with arithmetic checks, then ran three prose requests with thinking disabled, 46 input tokens, no cached prompt tokens, and output capped at 256 tokens. Values are medians; downloads and startup are excluded.

| Model | End-to-end output tok/s | Generated-token rate, tok/s | Time to first token |
|---|---:|---:|---:|
| Swift 1.5 Q4_K_M | 13.6 | 14.1 | 682 ms |
| Swift Bonsai 2 PQ2_0 | 28.1 | 29.5 | 279 ms |

End-to-end rate is completion tokens divided by request wall time. Generated-token rate and time to first token come from splash's response `timings`; the generated-token rate excludes the first emitted block. Each request used this prompt, changing the run number from 1 to 3:

```bash
swift-ask --no-think --max-tokens 256 \
  "Run 1. Explain how photosynthesis works to a curious adult. Write at least 400 words of clear connected prose, with no headings or bullet points."
```

The token cap intentionally truncates the prose for comparable output lengths. These measurements describe this short-prompt workload, not model quality or long-context performance. An earlier 98-token Swift 1.5 answer reached about 58 tok/s on a different prompt; that one-off result is not a directly comparable baseline.

The Swift 1.5 launcher configuration was preserved for that run: `Q4_K_M`, `--language-only --no-webui`, and the existing splash Neural Engine calibration (FFN share 0.38 for chunks of at least 520 rows). Swift Bonsai 2 used the GPU FFN path because splash's Neural Engine split requires unrotated quantized projections. The test ended with Swift 1.5 running again.

## Structure

- `agents/swift.md` is the Claude Code subagent definition.
- `swift-ask` is the client and launcher. Python standard library only.
- `install.sh` links the Swift launcher and agent definition into place.
- `assets/swift-architecture.png` illustrates the request and startup flow.

## Limits

Text and images only. The local model has no tools, file access, or memory of earlier calls. Include file contents, constraints, and the expected output format in each task. Allow extra time for the first download and cold starts.
