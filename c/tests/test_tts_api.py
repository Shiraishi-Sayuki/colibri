"""Qwen3-TTS gateway path, with a stub native runner (no model download needed)."""
import array
import io
import json
import os
import stat
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

import tts_engine
from test_openai_server import ScriptedEngine, _error_body, _spawn_test_server

_RUNNER = r'''#!/usr/bin/env python3
import array, json, os, sys, wave
text = sys.stdin.read()
with open(os.environ["COLI_TTS_FAKE_LOG"], "w") as f:
    json.dump({"argv": sys.argv[1:], "text": text}, f)
if os.environ.get("COLI_TTS_FAKE_FAIL"):
    sys.stderr.write("no codec weights\n")
    sys.exit(3)
buf = __import__("io").BytesIO()
with wave.open(buf, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(24000)
    w.writeframes(array.array("h", [0] * 240).tobytes())
raw = bytearray(buf.getvalue())
# qwentts.cpp's stdout mode uses a streaming placeholder length; mimic it.
raw[4:8] = (0x7fffffff).to_bytes(4, "little")
raw[40:44] = (0x7fffffff).to_bytes(4, "little")
sys.stdout.buffer.write(raw)
'''

_UNSET = {k: "" for k in ("COLI_TTS_MODEL", "COLI_TTS_CODEC", "COLI_TTS_BACKEND")}
_FAKE = None


def _fake_env():
    """Build the stub runner once; both test classes use it in any order."""
    global _FAKE
    if _FAKE is None:
        tmp = tempfile.TemporaryDirectory()
        directory = Path(tmp.name)
        runner = directory / "fake-qwen-tts.py"
        runner.write_text(_RUNNER, encoding="utf-8")
        runner.chmod(runner.stat().st_mode | stat.S_IEXEC)
        env = {"COLI_TTS_BACKEND": "native",
               "COLI_TTS_MODEL": "/models/talker-Q8_0.gguf",
               "COLI_TTS_CODEC": "/models/codec-Q8_0.gguf",
               "COLI_TTS_RUNNER": f"{sys.executable} {runner}",
               "COLI_TTS_FAKE_LOG": str(directory / "call.json")}
        _FAKE = (tmp, directory / "call.json", env)
    return _FAKE[2]


def _log():
    assert _FAKE is not None
    return json.loads(_FAKE[1].read_text())


class TTSNativeTest(unittest.TestCase):
    def test_auto_requires_a_configured_engine(self):
        with patch.dict(os.environ, _UNSET):
            with self.assertRaises(tts_engine.TTSError) as caught:
                tts_engine.synthesize({"input": "hello"})
        self.assertEqual(caught.exception.code, "tts_not_configured")
        self.assertEqual(caught.exception.status, 503)

    def test_validation(self):
        with patch.dict(os.environ, _fake_env()):
            for body in ({"input": "  "}, {"input": "hi", "response_format": "mp3"},
                         {"input": "hi", "voice": 7}):
                with self.subTest(body=body), self.assertRaises(tts_engine.TTSError) as caught:
                    tts_engine.synthesize(body)
                self.assertEqual(caught.exception.status, 400)

    def test_runner_receives_text_and_voice_flags(self):
        with patch.dict(os.environ, _fake_env()):
            audio, fmt, which = tts_engine.synthesize(
                {"input": "hello colibri", "voice": "Ryan", "language": "English",
                 "temperature": 0.5, "seed": 42})
        self.assertEqual((fmt, which), ("wav", "native"))
        self.assertEqual(audio[:4], b"RIFF")
        with wave.open(io.BytesIO(audio), "rb") as wav:
            self.assertEqual(wav.getframerate(), 24000)
            self.assertEqual(wav.getnframes(), 240)  # placeholder header normalized
        call = _log()
        self.assertEqual(call["text"], "hello colibri")
        for flag in ("--model", "--codec", "-o", "--speaker", "--lang", "--temp", "--seed"):
            self.assertIn(flag, call["argv"])
        self.assertIn("Ryan", call["argv"])

    def test_pcm_response_strips_the_container(self):
        with patch.dict(os.environ, _fake_env()):
            audio, fmt, _ = tts_engine.synthesize({"input": "hi", "response_format": "pcm"})
        self.assertEqual(fmt, "pcm")
        self.assertEqual(len(audio), 240 * 2)
        self.assertNotEqual(audio[:4], b"RIFF")

    def test_runner_failure_is_named(self):
        env = dict(_fake_env(), COLI_TTS_FAKE_FAIL="1")
        with patch.dict(os.environ, env), self.assertRaises(tts_engine.TTSError) as caught:
            tts_engine.synthesize({"input": "hi"})
        self.assertEqual(caught.exception.code, "tts_runner_failed")
        self.assertIn("no codec weights", str(caught.exception))

    def test_voice_clone_paths_need_opt_in(self):
        with patch.dict(os.environ, _fake_env()), \
                self.assertRaises(tts_engine.TTSError) as caught:
            tts_engine.synthesize({"input": "hi", "ref_audio": "/tmp/ref.wav"})
        self.assertEqual(caught.exception.status, 403)


class TTSGatewayTest(unittest.TestCase):
    def setUp(self):
        self.base = _spawn_test_server(self, ScriptedEngine())

    def post(self, body):
        return urlopen(Request(self.base + "/v1/audio/speech",
                               data=json.dumps(body).encode(),
                               headers={"Authorization": "Bearer secret",
                                        "Content-Type": "application/json"}), timeout=5)

    def test_http_endpoint_returns_audio_and_accepts_tts_model_id(self):
        with patch.dict(os.environ, _fake_env()):
            response = self.post({"model": "tts-1", "input": "hello over HTTP"})
        self.assertEqual(response.status, 200)
        self.assertEqual(response.headers["Content-Type"], "audio/wav")
        self.assertEqual(response.headers["x-colibri-tts-backend"], "native")
        body = response.read()
        self.assertEqual(body[:4], b"RIFF")
        self.assertEqual(body[8:12], b"WAVE")
        self.assertEqual(_log()["text"], "hello over HTTP")

    def test_http_validation_error_is_a_named_400(self):
        with patch.dict(os.environ, _fake_env()):
            status, error = _error_body(self, lambda: self.post({"input": ""}))
        self.assertEqual(status, 400)
        self.assertEqual(error["code"], "invalid_value")
        self.assertEqual(error["param"], "input")

    def test_unconfigured_server_answers_503_not_404(self):
        with patch.dict(os.environ, _UNSET):
            status, error = _error_body(self, lambda: self.post({"input": "hi"}))
        self.assertEqual(status, 503)
        self.assertEqual(error["code"], "tts_not_configured")


if __name__ == "__main__":
    unittest.main()
