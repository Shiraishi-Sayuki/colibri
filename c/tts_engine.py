#!/usr/bin/env python3
"""Qwen3-TTS behind colibri's gateway.

Two optional backends, both lazy: nothing here is imported by a normal
`coli serve` beyond this module itself, and no dependency is required until
someone actually posts to /v1/audio/speech.

  native  a C/C++ runner, by default qwen-tts from qwentts.cpp (GGML/GGUF):
          `COLI_TTS_RUNNER --model talker.gguf --codec codec.gguf -o -`
          reads the text on stdin and writes a WAV on stdout. colibri starts
          one process per request: slow to load, but no server to manage and
          the same binary/weights the upstream project validates.

  python  the `qwen-tts` package from QwenLM/Qwen3-TTS. Requires torch and
          the model weights (downloaded once by the package).

Configuration (all environment variables):

  COLI_TTS_BACKEND   auto (default), native, or python
  COLI_TTS_RUNNER    native command, shlex-split (default: qwen-tts)
  COLI_TTS_MODEL     talker GGUF (native) or HF id/local dir (python)
  COLI_TTS_CODEC     tokenizer GGUF (native only)
  COLI_TTS_DEVICE    compute device for the native runner (optional)

`auto` picks native when both model and codec are set, python when only a
model is set. With neither it answers 503 rather than silently downloading
a multi-gigabyte checkpoint or pretending to have synthesized something.

Voice cloning is opt-in per process with COLI_TTS_ALLOW_REFS=1: a client
should not be able to name arbitrary paths on the host for the runner.
"""

from __future__ import annotations

import array
import io
import os
import shlex
import subprocess
import wave

MAX_TEXT = 8192
MAX_TIMEOUT = 3600
FORMATS = ("wav", "pcm")


class TTSError(Exception):
    """A named, HTTP-mappable TTS failure."""

    def __init__(self, message, status=503, code="tts_unavailable", param=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.param = param


def _env(name, default=""):
    return os.environ.get(name, default)


def _number(body, key, kind, low, high, param):
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, kind):
        raise TTSError(f"`{key}` must be a number.", 400, "invalid_value", param)
    if not low <= value <= high:
        raise TTSError(f"`{key}` must be between {low} and {high}.",
                       400, "invalid_value", param)
    return value


def validate(body):
    """Return the normalized request, or raise TTSError with a 400."""
    if not isinstance(body, dict):
        raise TTSError("Request body must be a JSON object.", 400, "invalid_value")
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        raise TTSError("`input` must be a non-empty string.", 400, "invalid_value", "input")
    if len(text) > MAX_TEXT:
        raise TTSError(f"`input` must be at most {MAX_TEXT} characters.",
                       400, "invalid_value", "input")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise TTSError("`input` is not valid Unicode.", 400, "invalid_value", "input") from None
    fmt = body.get("response_format", "wav")
    if fmt not in FORMATS:
        raise TTSError("`response_format` must be `wav` or `pcm`.",
                       400, "invalid_value", "response_format")
    out: dict = {"text": text, "format": fmt}
    for key in ("voice", "language", "instruct", "ref_audio", "ref_text"):
        value = body.get(key)
        if value is not None and not isinstance(value, str):
            raise TTSError(f"`{key}` must be a string.", 400, "invalid_value", key)
        out[key] = value
    out["seed"] = _number(body, "seed", int, -2**31, 2**31 - 1, "seed")
    out["temperature"] = _number(body, "temperature", (int, float), 0, 2, "temperature")
    return out


def backend():
    """Which backend is configured, without loading either one."""
    choice = _env("COLI_TTS_BACKEND", "auto").strip().lower() or "auto"
    if choice not in ("auto", "native", "python"):
        raise TTSError("COLI_TTS_BACKEND must be `auto`, `native` or `python`.",
                       503, "tts_bad_config")
    model = _env("COLI_TTS_MODEL").strip()
    if choice == "native":
        return "native"
    if choice == "python":
        return "python"
    if model and _env("COLI_TTS_CODEC").strip():
        return "native"
    if model:
        return "python"
    raise TTSError(
        "TTS is not configured. Set COLI_TTS_MODEL plus COLI_TTS_CODEC and install "
        "qwentts.cpp for the native engine, or set COLI_TTS_MODEL to a Qwen3-TTS "
        "checkpoint after `pip install qwen-tts`.", 503, "tts_not_configured")


def _pcm16(data, rate):
    """Mono float32 samples -> PCM16 WAV bytes (stdlib only)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(rate))
        pcm = array.array("h", (max(-32768, min(32767, int(s * 32767))) for s in data))
        if sys_byteorder() != "little":
            pcm.byteswap()
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def sys_byteorder():
    import sys
    return sys.byteorder


def normalize_wav(data):
    """Rewrite a WAV header with real sizes.

    qwentts.cpp's `-o -` streams, so its header carries 0x7fffffff as the
    RIFF/data length. Clients reading `wave.getnframes()` then see gigabytes
    of audio that do not exist. Re-encode the container, leaving PCM alone.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as src:
            channels, width, rate = src.getnchannels(), src.getsampwidth(), src.getframerate()
            frames = src.readframes(src.getnframes())
        if not width or not channels:
            raise wave.Error("invalid WAV format")
    except (wave.Error, EOFError, ValueError):
        raise TTSError("The TTS runner did not return a valid WAV file.",
                       502, "tts_bad_audio") from None
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(width)
        dst.setframerate(rate)
        dst.writeframes(frames)
    return out.getvalue()


def pcm_from_wav(data):
    """Strip the container from a WAV, keeping 16-bit mono PCM."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise TTSError("The TTS runner must return mono 16-bit WAV.",
                               502, "tts_bad_audio")
            return wav.readframes(wav.getnframes())
    except (wave.Error, EOFError, ValueError):
        raise TTSError("The TTS runner did not return a valid WAV file.",
                       502, "tts_bad_audio") from None


def _native(req):
    runner = _env("COLI_TTS_RUNNER", "qwen-tts").strip()
    model, codec = _env("COLI_TTS_MODEL").strip(), _env("COLI_TTS_CODEC").strip()
    if not runner or not model or not codec:
        raise TTSError("The native TTS backend needs COLI_TTS_RUNNER, "
                       "COLI_TTS_MODEL and COLI_TTS_CODEC.", 503, "tts_bad_config")
    try:
        argv = shlex.split(runner)
    except ValueError as error:
        raise TTSError(f"COLI_TTS_RUNNER is not a valid command: {error}",
                       503, "tts_bad_config") from None
    if not argv:
        raise TTSError("COLI_TTS_RUNNER is empty.", 503, "tts_bad_config")
    argv += ["--model", model, "--codec", codec, "-o", "-", "--format", "wav16"]
    lang = req["language"] or _env("COLI_TTS_LANG")
    if lang:
        argv += ["--lang", lang]
    speaker = req["voice"] or _env("COLI_TTS_SPEAKER")
    if speaker:
        argv += ["--speaker", speaker]
    instruct = req["instruct"] or _env("COLI_TTS_INSTRUCT")
    if instruct:
        argv += ["--instruct", instruct]
    device = _env("COLI_TTS_DEVICE").strip()
    if device:
        argv += ["--device", device]
    if req["seed"] is not None:
        argv += ["--seed", str(req["seed"])]
    if req["temperature"] is not None:
        argv += ["--temp", str(req["temperature"])]
    if req["ref_audio"] or req["ref_text"]:
        if not req["ref_audio"]:
            raise TTSError("`ref_audio` is required with `ref_text`.",
                           400, "invalid_value", "ref_audio")
        argv += ["--ref-wav", req["ref_audio"]]
        if req["ref_text"]:
            argv += ["--ref-text", req["ref_text"]]
    try:
        timeout = int(_env("COLI_TTS_TIMEOUT", "900"))
    except ValueError:
        timeout = 900
    try:
        done = subprocess.run(argv, input=req["text"].encode("utf-8"),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=min(max(1, timeout), MAX_TIMEOUT), check=False)
    except FileNotFoundError:
        raise TTSError(f"TTS runner not found: {argv[0]}.", 503, "tts_runner_missing") from None
    except subprocess.TimeoutExpired:
        raise TTSError("The TTS runner timed out.", 504, "tts_timeout") from None
    except OSError as error:
        raise TTSError(f"Cannot start the TTS runner: {error}", 503, "tts_runner_error") from None
    if done.returncode:
        detail = done.stderr.decode("utf-8", "replace").strip()[-600:]
        raise TTSError(f"The TTS runner exited with {done.returncode}: {detail}",
                       502, "tts_runner_failed")
    if not done.stdout.startswith(b"RIFF") or done.stdout[8:12] != b"WAVE":
        raise TTSError("The TTS runner did not return a WAV file.", 502, "tts_bad_audio")
    return normalize_wav(done.stdout)


def _python(req):
    model = _env("COLI_TTS_MODEL").strip()
    if not model:
        raise TTSError("COLI_TTS_MODEL must name a Qwen3-TTS checkpoint.",
                       503, "tts_bad_config")
    try:
        import torch
        from qwen_tts import Qwen3TTSModel
    except ImportError as error:
        raise TTSError(f"The python TTS backend needs `pip install qwen-tts` "
                       f"and torch ({error}).", 503, "tts_dependency_missing") from None
    device = _env("COLI_TTS_DEVICE").strip() or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    try:
        engine = Qwen3TTSModel.from_pretrained(model, device_map=device, dtype=dtype)
    except Exception as error:
        raise TTSError(f"Cannot load the Qwen3-TTS checkpoint: {error}",
                       503, "tts_model_error") from None
    lang = req["language"] or "Auto"
    voice = req["voice"] or _env("COLI_TTS_SPEAKER") or "Vivian"
    instruct = req["instruct"] or _env("COLI_TTS_INSTRUCT") or None
    try:
        if req["ref_audio"]:
            wavs, rate = engine.generate_voice_clone(
                text=req["text"], language=lang, ref_audio=req["ref_audio"],
                ref_text=req["ref_text"] or None)
        elif _env("COLI_TTS_MODE") == "voice_design":
            wavs, rate = engine.generate_voice_design(
                text=req["text"], language=lang, instruct=instruct or "A clear, neutral voice.")
        else:
            wavs, rate = engine.generate_custom_voice(
                text=req["text"], language=lang, speaker=voice, instruct=instruct)
    except Exception as error:
        raise TTSError(f"Qwen3-TTS synthesis failed: {error}", 502, "tts_failed") from None
    return _pcm16(wavs[0], rate)


def synthesize(body):
    """Return (audio_bytes, format, backend_name)."""
    req = validate(body)
    if (req["ref_audio"] or req["ref_text"]) and _env("COLI_TTS_ALLOW_REFS") != "1":
        raise TTSError("Voice cloning needs COLI_TTS_ALLOW_REFS=1 on the server.",
                       403, "tts_refs_disabled", "ref_audio")
    which = backend()
    wav = _native(req) if which == "native" else _python(req)
    return (pcm_from_wav(wav) if req["format"] == "pcm" else wav), req["format"], which
