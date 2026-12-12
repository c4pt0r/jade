# jade server

An OpenAI-compatible HTTP server for the jade engine (`jade --serve`). It is plain Python (stdlib HTTP server,
`jinja2` and `tokenizers`; `torch`, `safetensors`, `Pillow` and `numpy` for the optional image input) from
`$JADE_ROOT/.venv`, which `../setup.sh` creates (`../requirements.txt`, `../requirements-vision.txt`).

    ../run.sh                    # what users run: 127.0.0.1:8087, checks the setup first (--vision for images)
    ./run.sh                     # the bare server: 127.0.0.1:8088, engine $JADE_ROOT/jade --serve

## API
- `POST /v1/chat/completions`, streaming (SSE) or not.
  - Messages: `system`, `developer` (rendered as system), `user`, `assistant` (with `tool_calls` and
    `reasoning_content`, or `reasoning`, replayed) and `tool`.
  - Content is a string or text parts, and image parts with image input on (below). Video and audio parts, and
    image parts with image input off, get a 400.
  - `tools` and `tool_choice`: `auto`, `none`, `required` or a named function.
  - `reasoning_effort`: `none`/`minimal` turn thinking off, `low` is low, `medium`/`high` are high, `xhigh`/`max`
    are xhigh. The template knows xhigh, high, low and off. `enable_thinking: false`, `chat_template_kwargs`
    (`enable_thinking`, `thinking`, `reasoning_effort`, `preserve_thinking`) and `reasoning: {effort, enabled}`
    work too.
  - `max_tokens` / `max_completion_tokens`, cut to the room the context leaves. With neither, the rest of the
    context. A prompt that leaves no room is a 400.
  - `stop` (up to 4 strings, matched on the answer text), and `temperature`, `top_p`, `top_k`, `seed`, which go to
    the engine. Defaults are generation_config.json's (1.0 / 0.95 / 20), or `JADE_TEMPERATURE`, `JADE_TOP_P`
    and `JADE_TOP_K`.
  - `stream_options.include_usage` ends the stream with OpenAI's usage-only chunk. Without it the finish chunk carries
    `usage`.
  - Refused with a 400 rather than ignored: `n` ≠ 1, `logprobs`, and `response_format` other than text.
- Output:
  - The thinking streams as `reasoning_content` deltas, and the answer as `content`.
  - Tool calls stream as `tool_calls` deltas: the id and name first, then the arguments' JSON piece by piece.
  - `finish_reason` is `stop`, `length` (the token cap or the context) or `tool_calls`.
  - `usage` has `prompt_tokens`, `completion_tokens` and `prompt_tokens_details.cached_tokens` (the prompt tokens
    the engine restored from a checkpoint).
- `GET /v1/models`: one model, `Qwen4-35B-A3B` (`JADE_MODEL_ID`).
- `GET /health`: 200 with `max_ctx` and the queue length when the engine is up, else 503 (loading, or the
  engine's last exit).

For pi, a provider with `api: openai-completions`, `baseUrl: http://127.0.0.1:8087/v1` and model id `Qwen4-35B-A3B`
(the README has the full entry). pi sends `max_tokens`, `reasoning_effort` (through its `thinkingLevelMap`),
`stream_options.include_usage` and replays `reasoning_content`, all handled above.

## How it works
- **Prompt** (`chat.py`): the messages are rendered with the official template (`ref/chat_template.jinja`).
  - The template's own comment says its flat string, re-tokenized, does not give the model's training ids. Qwen's
    encoder (`qwen4_encoding.py`) renders the same text as segments, and each segment is tokenized on its own.
  - The server checks that the encoder's text equals the template's, and tokenizes by the segments. The ids then
    match `apply_chat_template(tokenize=True)`.
  - Control-token text inside messages (`<|im_end|>`, `<think>`, `<tool_call>`, ...) stays text, so a message
    cannot inject a turn.
  - If the two renderings ever differ, the template's string is tokenized whole, with that text still kept as text,
    and a warning is logged.
- **Prefix stability**: the engine restores a checkpoint when the new prompt strictly extends an earlier one.
  - Each turn's prompt ends with `<|im_start|>assistant\n<think>`, and the next turn's history renders that turn
    from the same bytes, so the ids are a prefix. A test checks this over several pi-style turns.
  - Tools listed in another order are put back in the order first seen.
  - Changing `reasoning_effort` mid-conversation changes the first system line, so that turn reads the whole prompt
    again.
  - Across sessions: every request names the end of its system turns (system prompt, tools, effort line) as a shared
    prefix (`ck=` in the engine protocol), and before it the longest common part with one of the last 8 different
    system prefixes it saw (pi's differ in the working directory near their end), each from 256 tokens on. The
    engine keeps checkpoints there, so a new pi session prefills only its own message (~4.2K-token first turn:
    ~130 ms cold, ~20 ms from the shared prefix). The other effort's prefix is a separate checkpoint, used only while
    the cache still holds its tokens.
- **Reply** (`qwen4_text.py`): ids are decoded incrementally, and `<think>`, `</think>`, `<tool_call>` and
  `</tool_call>` are read by token id. The same characters written as ordinary text are text.
  - Calls are `<function=NAME><parameter=P>…` blocks. Each parameter is decoded by its schema: kept as a string
    where the schema allows one, otherwise JSON-decoded.
  - A call the model writes inside its thinking still counts.
- **Forced calls**:
  - With thinking off, the call's opening (`<tool_call>\n<function=NAME>\n`) ends the prompt.
  - With thinking on, the first run stops at `</think>` (a stop id). The server then appends `</think>` and the
    opening, and a second run continues from there. Its prompt extends the first, so the checkpoint covers it.
- **Engine** (`engine.py`): one child process. The environment passes through, so `QWEN4_*` settings reach it.
  - Requests take turns in arrival order. A client that leaves while queued never reaches the engine.
  - A client that disconnects, or a stop string that matches, sends `C id=`. The request is then drained to its `E`
    line.
  - Streams send an SSE comment after 10 s with nothing else to send, so idle clients don't time out.
  - If the engine exits, the request it held fails (a 503, or an error event in the stream), and the engine is
    started again. The backoff doubles while it keeps dying within a minute.

## Image input (optional)
The full configuration and the encoder's parameters: ../docs/VISION.md.

Off by default: the server then loads no vision weights and no torch, and image parts are a 400. `JADE_VISION=1` (or
`--vision`; `../run.sh --vision`) turns it on. The tower runs on a second GPU if the server sees one (50–150 ms an
image on an RTX 3090), else on the CPU (about 1.5 s for a 500-token screenshot); text never needs a second GPU.
- `image_url` parts (`{"type": "image_url", "image_url": {"url": ...}}`; also `input_image` and `image`) in any
  message, as `data:image/...;base64,` URLs (PNG, JPEG, WebP, GIF, ...) or http(s) URLs fetched by the server.
- `vision.py` is the vision tower (HF's Qwen4MoeVisionModel, checked against it) in PyTorch, with the
  official preprocessing: the image resized to multiples of 32 between 65536 and 16777216 pixels, one prompt token
  per 32x32 pixels. A 1280x720 screenshot is 880 tokens, a 4K one 8160.
- The template writes `<|vision_start|><|image_pad|><|vision_end|>` per image; the server expands the pad to the
  image's rows and hands the engine their embeddings in a file (`img=`, docs/serve-protocol.md).
- Rows are cached by image content (a chat resends its images every turn), and the engine's checkpoints compare
  images by content, so later turns of a chat with images reuse the prefix as text chats do.
- Weights: `$JADE_DATA/vision/visual.safetensors`, the `model.visual.*` tensors of Qwen/Qwen4-35B-A3B (`tools/fetch_vision.py` fetches them by
  HTTP range requests from the official shards; about 0.9 GB).
- pi: the provider's model entry needs `"input": ["text", "image"]` for pi to send images.

| variable | default | |
|---|---|---|
| `JADE_VISION` | 0 | 1: image input on |
| `JADE_VISION_DEVICE` | the last CUDA device with two or more, else `cpu` | torch numbering (fastest first: with a 5090 and a 3090, `cuda:1` is the 3090) |
| `JADE_VISION_WEIGHTS` | `$JADE_DATA/vision/visual.safetensors` | |
| `JADE_VISION_DTYPE` | bf16 | as the reference runs; `fp32` is closer to exact and 4-6x slower |
| `JADE_IMAGE_MAX_PIXELS` | 16777216 | the processor's longest_edge; lower it to spend fewer tokens on big images |
| `JADE_IMAGE_MAX_BYTES` | 33554432 | an image's encoded size, at most |
| `JADE_VISION_CACHE_MB` | 1024 | rows kept for repeated images |

## Settings (environment)
| variable | default | |
|---|---|---|
| `JADE_HOST`, `JADE_PORT` | 127.0.0.1, 8088 (8087 with `../run.sh` and the unit) | also `--host`, `--port` |
| `JADE_ENGINE_CMD` | `$JADE_ROOT/jade --serve` | shell-quoted command line |
| `JADE_ROOT` | the parent of this directory | |
| `JADE_PYTHON` | `$JADE_ROOT/.venv/bin/python`, else `python3` | the interpreter `run.sh` uses |
| `JADE_REF` | `$JADE_ROOT/ref` | template, tokenizer, generation_config |
| `JADE_READY_TIMEOUT` | 600 | seconds a request waits for a loading engine |
| `JADE_MODEL_ID` | Qwen4-35B-A3B | |

Every setting is read as `JADE_<NAME>`, else the deprecated `MINILLM_<NAME>` (accepted for one release, with a warning
in the log; `config.py`). The full list, with the engine's `QWEN4_*` variables, is in ../docs/ENV.md.

## Metrics
`GET /metrics` serves Prometheus text: `jade_info`, `jade_engine_up`, `jade_engine_starts_total`,
`jade_queue_waiting`, `jade_max_context_tokens`, `jade_requests_total{finish,outcome}`, `jade_prompt_tokens_total`,
`jade_prompt_cached_tokens_total`, `jade_completion_tokens_total`, `jade_prefill_seconds_total`,
`jade_generation_seconds_total`, the histograms `jade_prefill_seconds`, `jade_request_duration_seconds`,
`jade_prompt_tokens`, `jade_decode_tokens_per_second`, and the gauges `jade_last_decode_tokens_per_second`,
`jade_last_prefill_tokens_per_second`, `jade_last_prompt_tokens`. The Grafana dashboard is
../deploy/grafana-jade.json.

## Tests
    python -m unittest discover -s tests       # or: make -C .. test

- `tests/test_parsers.py` covers the parser and prompt units:
  - the reply parser, fed real token ids one at a time: reasoning and content, typed and JSON parameters, two calls,
    a call inside the thinking, a cut-off call, and tags spelled as text;
  - stop strings;
  - effort mapping, prefix stability across turns, tool order, injected control tokens, and template/encoder
    agreement;
  - image parts: placeholders expanded per image in order, refused when image input is off;
  - context clipping, sampling validation, forced calls and refused options.
- `tests/test_e2e.py` runs the server over HTTP against `mock_engine.py`, a no-GPU engine that speaks v1:
  - streaming and non-streaming replies, tool calls, `max_tokens`, stop strings with their cancel, sampling
    passthrough, and effort in the prompt;
  - errors, checkpoint reuse reported as `cached_tokens`, and forced calls with and without thinking;
  - cancel on disconnect, the queue, and an engine crash with its restart.
- `tests/test_config.py` covers the settings lookup (JADE_* names, the deprecated MINILLM_* fallbacks).
- `tests/smoke_real.py` runs against a live server with the real engine (see its docstring for the GPU-locked
  command).

## Credits
- `qwen4_text.py` and the response shapes in `server.py` are derived from Basalt v0.7.1's `serve/` (frontend.py,
  models/qwen4.py, util/text.py, api/openai.py). MIT License, Copyright (c) 2026 Jesús Gulfo.
- `qwen4_encoding.py` is Qwen's `encoding_qwen4.py`, Apache License 2.0, as vendored by Basalt.
