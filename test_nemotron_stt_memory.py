"""Focused tests for STT memory bounds (no GPU model load)."""

from __future__ import annotations

import importlib.util
import queue
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

import numpy as np

_SERVER = Path(__file__).resolve().parent / "nemotron-stt-server.py"
_spec = importlib.util.spec_from_file_location("nemotron_stt_server", _SERVER)
assert _spec and _spec.loader
srv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srv)


class _PreviewEngine:
    def __init__(self):
        self.calls: list[int] = []

    def reset_vad(self) -> None:
        pass

    def vad_prob(self, _frame):
        return 0.0

    def transcribe(self, audio, language="en", lookahead=13):
        self.calls.append(len(audio))
        return "hi"

    def release_cuda_cache(self) -> None:
        pass


class PreviewWindowTests(unittest.TestCase):
    def test_preview_window_caps_audio_length(self):
        engine = _PreviewEngine()
        session = srv.StreamSession(
            engine,
            queue.Queue(),
            preview_interval=0.0,
        )
        session.closed.set()
        with session.buf_lock:
            session.in_speech = True
            session.speech_chunks = [np.ones(srv.SAMPLE_RATE, dtype=np.float32) for _ in range(10)]
            session.speech_samples = sum(len(c) for c in session.speech_chunks)
        window = session._preview_audio_window()
        self.assertLessEqual(len(window), srv.PREVIEW_WINDOW_SAMPLES)
        self.assertGreater(len(window), srv.PREVIEW_WINDOW_SAMPLES // 2)
        session.close()

    def test_preview_loop_transcribe_stays_within_window(self):
        engine = _PreviewEngine()
        session = srv.StreamSession(
            engine,
            queue.Queue(),
            preview_interval=0.0,
        )
        with session.buf_lock:
            session.in_speech = True
            session.speech_chunks = [np.ones(srv.SAMPLE_RATE, dtype=np.float32) for _ in range(10)]
            session.speech_samples = sum(len(c) for c in session.speech_chunks)
            session.last_preview_samples = 0
            session.last_preview_time = 0.0

        def spin_preview():
            with mock.patch.object(srv.time, "sleep", lambda _: None):
                session._preview_loop()

        t = threading.Thread(target=spin_preview, daemon=True)
        t.start()
        deadline = time.monotonic() + 2.0
        while not engine.calls and time.monotonic() < deadline:
            time.sleep(0.02)
        session.close()
        t.join(timeout=2.0)
        self.assertTrue(engine.calls)
        for sample_count in engine.calls:
            self.assertLessEqual(sample_count, srv.PREVIEW_WINDOW_SAMPLES)


class FlushResetTests(unittest.TestCase):
    def test_flush_clears_session_buffers(self):
        engine = MagicMock()
        engine.reset_vad = MagicMock()
        engine.release_cuda_cache = MagicMock()
        engine.transcribe.return_value = ""
        out = queue.Queue()
        session = srv.StreamSession(engine, out, preview_interval=0.0)
        session.session_text_parts.append("hello")
        session.session_segments.append({"text": " hello"})
        with session.buf_lock:
            session.speech_chunks = [np.ones(128, dtype=np.float32)]
            session.pcm_residual = bytearray(b"\x01\x02")
        session.flush()
        self.assertEqual(session.session_text_parts, [])
        self.assertEqual(session.session_segments, [])
        self.assertEqual(session.speech_chunks, [])
        self.assertEqual(len(session.pcm_residual), 0)
        self.assertFalse(session.closed.is_set())
        session.close()

    def test_flush_resets_after_transcribe_failure(self):
        engine = MagicMock()
        engine.reset_vad = MagicMock()
        engine.release_cuda_cache = MagicMock()
        engine.transcribe.side_effect = RuntimeError("gpu fault")
        session = srv.StreamSession(engine, queue.Queue(), preview_interval=0.0)
        session.session_text_parts.append("partial")
        with session.buf_lock:
            session.speech_chunks = [np.ones(srv.SAMPLE_RATE, dtype=np.float32)]
            session.pcm_residual = bytearray(b"xy")
        with self.assertRaises(RuntimeError):
            session.flush()
        self.assertEqual(session.session_text_parts, [])
        self.assertEqual(session.speech_chunks, [])
        self.assertEqual(len(session.pcm_residual), 0)
        session.close()


if __name__ == "__main__":
    unittest.main()