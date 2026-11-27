# Qwen3-TTS on colibri — complete guide

This is the canonical guide for the optional speech feature: what changed, how
it works, how to install it, every knob, every endpoint, all three voice modes,
the verification results and the known limits.

[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) is Apache-2.0 (Qwen team /
Alibaba Cloud). Its 0.6B/1.7B models generate speech with named voices,
voice design from a text description and voice cloning from a short clip.
It is a different architecture from qwen36 (a Talker LM over 12 Hz RVQ codes,
an MTP code predictor and a 24 kHz codec decoder), so it is **not** loaded by
the chat engine. colibri runs it as a separate optional TTS engine behind the
same gateway, through one of two interchangeable backends.

---

## 1. What changed

| file | change |
|---|---|
| `c/tts_engine.py` | **New.** Standard-library-only TTS adapter: request validation, backend selection, native runner invocation, Python `qwen-tts` invocation, WAV/PCM encoding, named errors. |
| `c/openai_server.py` | `POST /v1/audio/speech` route and binary-response helper; CORS exposes `x-colibri-tts-backend`. Auth and Host guards apply. TTS bypasses chat model validation. |
| `c/coli` | New `coli tts` subcommand: one-shot synthesis from an argument or stdin, with `--voice`, `--language`, `--instruct`, `--format` and `--out`. |
| `c/tests/test_tts_api.py` | **New.** 9 tests with a stub native runner: validation, argv, runner failures, PCM conversion, HTTP 200/400/503. |
| `docs/QWEN3_TTS.md` | **New.** This guide. |
| `docs/api.md` | Documents `/v1/audio/speech`; clarifies chat `modalities`, audio input vs output. |
| `README.md` | Feature summary and documentation-table link. |
| `CHANGELOG.md` | `[Unreleased]` entry for the feature. |
| `pyproject.toml` | Optional dependency group `tts = ["qwen-tts"]`. |
| `THIRD_PARTY_NOTICES.md` | Attribution for Qwen3-TTS (Apache-2.0) and qwentts.cpp (MIT); both are fetched, not vendored. |

Feature summary:

- OpenAI-shaped speech endpoint on `coli serve` / `coli web`, returning WAV or
  raw PCM16, with named HTTP errors instead of silent failures.
- `coli tts` for local one-shot synthesis without a running server.
- Native backend: any command-line runner speaking the qwen-tts protocol;
  default `qwen-tts` from the MIT GGML/GGUF port qwentts.cpp. No torch.
- Python backend: the upstream `qwen-tts` package (torch required).
- Lazy loading: no model or heavy dependency is touched until a TTS request.
- With no TTS configured, the endpoint answers 503 `tts_not_configured`;
  colibri never fabricates audio.
- Voice design, named speakers and voice cloning all work through the same
  endpoint; voice identity is chosen by the **talker GGUF loaded**.

---

## 2. Quick start ("hot use")

Prerequisites: a built native runner and two GGUF files (sections 3–4).
The commands below use the paths from this machine's verified setup; replace
them with your own if you copied the files elsewhere.

```sh
export COLI_TTS_BACKEND=native
export COLI_TTS_RUNNER=/root/.hermes/cache/scratch/qwentts.cpp/build/qwen-tts
export COLI_TTS_MODEL=/root/.hermes/cache/scratch/tts-models/qwen-talker-0.6b-base-Q8_0.gguf
export COLI_TTS_CODEC=/root/.hermes/cache/scratch/tts-models/qwen-tokenizer-12hz-Q8_0.gguf
export COLI_TTS_DEVICE=CPU

cd /root/colibri/c
./coli tts "Hello from colibri." -o hello.wav
```

With `coli serve` already running, the same engine answers HTTP:

```sh
curl -s localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"Hello from colibri.","language":"English"}' \
  -o hello.wav
```

`model: "tts-1"` is accepted as-is: speech does not check the chat model id.

---

## 3. Install the native backend (recommended)

[qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) is an MIT-licensed
C++17/GGML port of Qwen3-TTS 12 Hz. Its `qwen-tts` tool reads text on stdin and
writes a 24 kHz mono WAV to stdout; colibri starts one process per request and
pipes both ends. GGML handles CPU, CUDA, Metal and Vulkan. No Python packages
are needed for this path.

```sh
git clone --recurse-submodules https://github.com/ServeurpersoCom/qwentts.cpp.git
cd qwentts.cpp
./buildcpu.sh          # or ./buildcuda.sh / ./buildvulkan.sh
# binaries land in build/: qwen-tts, qwen-codec, tts-server, quantize, test-abi-c
```

Two GGUFs load together: a talker and the shared codec. All combinations of
size (`0.6b`, `1.7b`), mode (`base`, `customvoice`, `voicedesign`) and quant
(`Q8_0`, `Q4_K_M`, `BF16`, `F32`) are published in this HF repo:

```sh
curl -L -o models/qwen-talker-0.6b-base-Q8_0.gguf \
  https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-base-Q8_0.gguf
curl -L -o models/qwen-tokenizer-12hz-Q8_0.gguf \
  https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-Q8_0.gguf
```

Measured sizes: 0.6B Q8_0 talker ~947 MB, 1.7B Q8_0 ~2.0 GB, codec Q8_0
278 MB. Q4_K_M is smaller; BF16/F32 are closer to the reference release.

colibri invokes the runner as:

```
$RUNNER --model TALKER.gguf --codec CODEC.gguf -o - --format wav16 \
        [--lang L] [--speaker S] [--instruct I] [--device D] \
        [--seed N] [--temp T] [--ref-wav W] [--ref-text F]
```

The text is written to stdin. The command is `shlex.split` (no shell), so
`COLI_TTS_RUNNER` may itself be a command with arguments.

---

## 4. Install the Python backend

The upstream package works too; it needs torch (the gateway itself does not).
Qwen recommend Python 3.12 in a fresh environment:

```sh
pip install -U qwen-tts          # or: pip install -e '.[tts]' from the colibri checkout
export COLI_TTS_BACKEND=python
export COLI_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice   # or a local dir
# optional: COLI_TTS_MODE, COLI_TTS_SPEAKER, COLI_TTS_INSTRUCT, COLI_TTS_DEVICE
```

Weights are fetched by the package on first use. `COLI_TTS_DEVICE` sets
`device_map` (`cuda:0` when CUDA is available, else `cpu`); dtype is bfloat16
on CUDA and float32 on CPU. The adapter calls `generate_custom_voice`,
`generate_voice_design` or `generate_voice_clone` and writes the returned
waveform as PCM16 WAV using only the standard library (`wave`/`array`), so
`soundfile` is not needed.

---

## 5. CLI: `coli tts`

```
usage: coli tts [-h] [--out OUT] [--voice VOICE] [--language LANGUAGE]
                [--instruct INSTRUCT] [--format {wav,pcm}]
                [prompt ...]
```

| flag | meaning |
|---|---|
| `prompt` | words to speak; when omitted, text is read from stdin |
| `--out`, `-o` | output path (default: raw bytes to stdout) |
| `--voice` | speaker name; native names are lowercase (`vivian`, `ryan`), Python names capitalized (`Vivian`, `Ryan`) |
| `--language`, `--lang` | `Auto` or one of the 10 supported languages |
| `--instruct` | style/voice description; required by VoiceDesign |
| `--format` | `wav` (default) or `pcm` (raw 16-bit mono) |

Examples:

```sh
echo "Read this from stdin" | ./coli tts -o stdin.wav
./coli tts "Speak this sentence" --voice vivian --lang English -o named.wav
./coli tts "A calm voice" --instruct "male, young adult, moderate pitch" -o designed.wav
```

Errors print as `tts (<code>): <message>` and exit non-zero. The CLI does not
expose reference-audio flags; use the HTTP endpoint for cloning.

---

## 6. HTTP: `POST /v1/audio/speech`

Request body (JSON):

| field | type | meaning |
|---|---|---|
| `input` | string | required, 1–8192 characters, valid Unicode |
| `model` | string | accepted and ignored (`tts-1`, any id) |
| `voice` | string | native: `--speaker` (CustomVoice only); Python: `speaker` |
| `language` | string | `Auto` or one of the model's languages |
| `instruct` | string | voice/style description; required with VoiceDesign |
| `response_format` | string | `wav` (default) or `pcm` |
| `seed` | integer | native sampling seed, −2³¹…2³¹−1 |
| `temperature` | number | native sampling temperature, 0–2 |
| `ref_audio` | string | server-side path to a reference WAV (cloning) |
| `ref_text` | string | native: path to a transcript **file**; Python: transcript **string** |

Reply: binary audio, `Content-Type: audio/wav` or `audio/pcm`,
`x-colibri-tts-backend: native|python`, plus the usual `x-request-id` /
`x-typesafe-request-id`. Synthesis never consumes a chat scheduler slot or KV
state.

Error codes (JSON `error.code`, HTTP status):

| code | status | meaning |
|---|---|---|
| `invalid_value` | 400 | bad `input`, format, type, seed, temperature or field combination |
| `tts_refs_disabled` | 403 | cloning fields used without `COLI_TTS_ALLOW_REFS=1` |
| `tts_bad_config` | 503 | explicit backend selected but runner/model/codec missing or malformed |
| `tts_not_configured` | 503 | `auto` with nothing configured; no fake audio |
| `tts_runner_missing` | 503 | configured runner executable not found |
| `tts_runner_error` | 503 | runner could not be started |
| `tts_dependency_missing` | 503 | Python backend needs `qwen-tts` and torch |
| `tts_model_error` | 503 | Python checkpoint failed to load |
| `tts_runner_failed` | 502 | runner exited non-zero; last 600 bytes of stderr included |
| `tts_bad_audio` | 502 | runner output was not a mono 16-bit WAV |
| `tts_failed` | 502 | Python synthesis raised an exception |
| `tts_timeout` | 504 | runner exceeded `COLI_TTS_TIMEOUT` |

Example:

```sh
curl -s localhost:8000/v1/audio/speech \
  -H 'Authorization: Bearer ***' -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"Hello.","response_format":"wav"}' -o out.wav
```

---

## 7. Voices: named, designed, cloned

The voice is determined by the **talker GGUF you load**:

1. **Named voice — CustomVoice.** Load `qwen-talker-*-customvoice-*.gguf`,
   pass `voice`/`--voice`. Native speaker names are lowercase:
   `vivian`, `serena`, `uncle_fu`, `dylan` (Beijing), `eric` (Sichuan),
   `ryan`, `aiden`, `ono_anna`, `sohee`. Python uses the capitalized model-card
   names. Any speaker can speak any supported language, but quality is best
   in its native language.

2. **Designed voice from a prompt — VoiceDesign, 1.7B only.** Load
   `qwen-talker-1.7b-voicedesign-*.gguf`, put the description in
   `instruct`/`--instruct`; no `voice` is used. Describe timbre, age, pitch,
   accent and mood in plain language. The same field works over HTTP.

3. **Cloned voice from an example — Base.** Load `qwen-talker-*-base-*.gguf`,
   set `COLI_TTS_ALLOW_REFS=1`, and send `ref_audio` (a path on the host).
   A few seconds of clean speech suffice. Adding `ref_text` (native: path to a
   transcript file; Python: transcript string) enables the higher-fidelity
   in-context path. qwentts.cpp also supports precomputed `--ref-spk` /
   `--ref-rvq` latents from `qwen-codec`; the gateway does not expose those yet.

To make a designed voice reusable: synthesize a short line with VoiceDesign,
save the clip, then use it as `ref_audio` with a Base talker. That avoids
re-running voice design for every line.

Tested commands and outputs:

| mode | command shape | result |
|---|---|---|
| named | `coli tts ... --voice vivian` with 0.6B CustomVoice | 3.84 s WAV, RMS 2564 |
| designed | `coli tts ... --instruct "male, young adult, moderate pitch..."` with 1.7B VoiceDesign | 2.56 s WAV, RMS 2385 |
| cloned | HTTP with `ref_audio` + `ref_text` files, 0.6B Base | 3.68 s WAV, RMS 833 |

---

## 8. Configuration reference

| variable | default | meaning |
|---|---|---|
| `COLI_TTS_BACKEND` | `auto` | `auto`, `native` or `python` |
| `COLI_TTS_RUNNER` | `qwen-tts` | native command, `shlex`-split; may include arguments |
| `COLI_TTS_MODEL` | none | talker GGUF (native) or HF id/local dir (python) |
| `COLI_TTS_CODEC` | none | codec GGUF (native only) |
| `COLI_TTS_DEVICE` | best available | native `--device`; Python `device_map` |
| `COLI_TTS_LANG` | none | default language when omitted |
| `COLI_TTS_SPEAKER` | none (Python: `Vivian`) | default speaker when omitted |
| `COLI_TTS_INSTRUCT` | none | default style instruction when omitted |
| `COLI_TTS_MODE` | `custom_voice` | Python only: `custom_voice` or `voice_design` |
| `COLI_TTS_TIMEOUT` | `900` | native runner timeout, seconds; clamped to 3600 |
| `COLI_TTS_ALLOW_REFS` | unset | `1` permits client-supplied `ref_audio`/`ref_text` paths |

`auto` chooses native when both model and codec are set, Python when only a
model is set, and 503 `tts_not_configured` with neither. Mode mismatches
(`--speaker` on a Base talker, `--instruct` on Base, no `--speaker` on
CustomVoice, no `--instruct` on VoiceDesign) are rejected by qwen-tts itself
and surfaced as a 502 with the runner's message.

---

## 9. Implementation notes

- `validate()` enforces the request contract before any subprocess or download.
- `backend()` resolves the configured engine without importing either backend.
- `_native()` builds an argv list (never a shell string), writes text to stdin,
  captures stdout/stderr, and maps `FileNotFoundError`/`TimeoutExpired` to
  named errors.
- `normalize_wav()` rewrites the RIFF/data sizes. qwen-tts's `-o -` streaming
  header contains `0x7fffffff`; without this, `wave.getnframes()` reports
  gigabytes of audio that do not exist. PCM samples are untouched.
- `pcm_from_wav()` strips the container for `response_format: "pcm"`, requiring
  mono 16-bit input.
- `_python()` lazily imports torch/`qwen_tts`, chooses dtype from the device,
  dispatches to the three generation methods, and encodes PCM16 WAV in-process.
- `APIHandler.audio_speech()` converts `TTSError` into `APIError` (OpenAI error
  envelope), checks for a disconnected client, then writes binary bytes with
  CORS and request-id headers.
- The route is handled **before** `check_model()`, so a speech client's
  `tts-1` model id cannot 404 against the served chat model. It is not in
  `TEXT_ENDPOINTS`/`GENERATING_ENDPOINTS`, so image/decision-model guards do
  not apply.

---

## 10. Security

- Host-header guard, API-key auth and CORS policy are exactly those of every
  other gateway endpoint.
- The native command is `shlex.split`, executed with a list of arguments:
  request fields become argv values, not shell syntax.
- Reference paths are client-controlled only after the operator sets
  `COLI_TTS_ALLOW_REFS=1`; paths are never echoed back.
- Text is capped at 8192 characters and the HTTP body at the gateway's 4 MiB.
- No dependency is downloaded implicitly. A misconfigured server answers 503;
  it does not start fetching a multi-gigabyte checkpoint.

---

## 11. Limits and known gaps

- Gateway synthesis is one-shot, not streaming. The whole WAV is returned in
  one response. qwentts.cpp's `tts-server` can stream; colibri uses the
  one-shot tool instead. Use that server directly if latency matters.
- Each request loads the native model again (slow relative to a resident
  server). Simultaneous requests each start their own runner; nothing
  serializes them.
- No voice registry: cloning only accepts paths already on the host, and
  precomputed `.spk`/`.rvq` latents are not exposed by the gateway.
- `modalities: ["audio"]` on chat/completions is still refused. Speech is a
  separate endpoint, not a chat output modality.
- Audio *input* (Inkling's DMel/WAV path) is unrelated to this feature.
- The Python backend was implemented but not exercised in this environment
  (torch is not installed here); the native backend was fully verified.
- Scratch paths under `/root/.hermes/cache/scratch` may be pruned after 24 h
  idle. Copy models and binaries somewhere durable for long-term use.

---

## 12. Verification performed

| check | result |
|---|---|
| `PYTHONPATH=.. python3 -m unittest test_tts_api.py -v` | 9/9 OK |
| `PYTHONPATH=.. python3 -m unittest test_openai_server.py` | 484/484 OK (1 skipped) |
| `python3 -m py_compile coli tts_engine.py openai_server.py` | clean |
| `git diff --check` | clean |
| qwentts.cpp CPU build | exit 0; `qwen-tts`, `qwen-codec`, `tts-server`, `quantize`, `test-abi-c` built |
| Base model over HTTP | 200, `audio/wav`, 24 kHz, 2.64 s, RMS 1354 |
| Named voice (CustomVoice 0.6B) | 3.84 s WAV, RMS 2564 |
| Designed voice (VoiceDesign 1.7B) | 2.56 s WAV, RMS 2385 |
| Cloned voice (Base + reference files) | 3.68 s WAV, RMS 833 |

Generated samples for listening:
`/root/.hermes/cache/scratch/tts_http_e2e.wav`,
`/tmp/tts_customvoice.wav`, `/tmp/tts_voicedesign.wav`,
`/root/.hermes/cache/scratch/tts_clone_e2e.wav`.

---

## 13. Troubleshooting

| symptom | cause / fix |
|---|---|
| `tts_not_configured` | Set `COLI_TTS_MODEL` and `COLI_TTS_CODEC`, or use `COLI_TTS_BACKEND=python` with a model id. |
| `tts_runner_missing` | `COLI_TTS_RUNNER` points to a nonexistent binary; use an absolute path. |
| `tts_runner_failed` + mode message | Wrong talker for the flags: CustomVoice needs `--speaker`, VoiceDesign needs `--instruct`, Base rejects both. |
| `tts_runner_failed` + truncated GGUF | Re-download; header size mismatch means the file is incomplete. |
| `tts_bad_audio` | Runner must output mono 16-bit WAV (`--format wav16`). |
| `tts_timeout` | 1.7B on CPU is slow; raise `COLI_TTS_TIMEOUT` or use a GPU/Q4_K_M. |
| `tts_refs_disabled` | Set `COLI_TTS_ALLOW_REFS=1` on the server for cloning. |
| `tts_dependency_missing` | `pip install qwen-tts` (and torch) for the Python backend. |
| WAV reports gigabytes of frames | Should not happen with this adapter; `normalize_wav()` fixes streaming headers. Report a regression if seen. |

---

## 14. Licences

Qwen3-TTS code and weights: Apache-2.0
(https://github.com/QwenLM/Qwen3-TTS); this repository's `LICENSE` contains
that text. qwentts.cpp: MIT (https://github.com/ServeurpersoCom/qwentts.cpp),
with its GGML fork under GGML's licence. colibri shells out to these projects;
no upstream code or weights are vendored here. See `THIRD_PARTY_NOTICES.md`.
