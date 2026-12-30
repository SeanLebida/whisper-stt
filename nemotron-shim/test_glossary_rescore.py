"""Unit tests for glossary_rescore (no GPU weights; mocked backend)."""

from __future__ import annotations

import numpy as np

from faster_whisper import Segment, Word
from glossary_rescore import (
    MAX_RESCORE_AUDIO_SAMPLES,
    MockRescoreBackend,
    SKIP_RESCORE_IF_RSS_MB,
    SubprocessWhisperBackend,
    _SliceResult,
    _WORKER_MAX_TRANSCRIBE_CALLS,
    _bound_rescore_audio,
    _process_rss_mb,
    _should_upgrade,
    apply_glossary_rescore,
    letter_core,
)

_TINY = "/home/vic/.cache/whisper/tiny.en.pt"
_SMALL = "/home/vic/.cache/whisper/small.en.pt"


def _seg(text: str, words=None):
    dur = 2.0
    return Segment(
        id=0,
        seek=0,
        start=0.0,
        end=dur,
        text=text,
        tokens=[],
        temperature=0.0,
        avg_logprob=0.0,
        compression_ratio=0.0,
        no_speech_prob=0.0,
        words=words,
    )


def _words(tokens):
    n = len(tokens)
    step = 2.0 / n
    out = []
    for i, tok in enumerate(tokens):
        prefix = "" if i == 0 else " "
        out.append(
            Word(
                start=i * step,
                end=(i + 1) * step,
                word=prefix + tok,
                probability=1.0,
            )
        )
    return out


def test_full_utterance_eos_upgrades_to_eous_at_aligned_position():
    glossary = ["EOUS"]
    audio = np.zeros(32000, dtype=np.float32)
    nemotron = (
        " This will be testing the accuracy. Of the pronunciation of EOS design."
    )
    relisten = (
        "This will be testing the accuracy. Of the pronunciation of EOUS design."
    )
    backend = MockRescoreBackend(
        decide=lambda _p, _q: _SliceResult("", -1.0),
        utterance_text=relisten,
        utterance_lp=-0.3,
    )
    seg = _seg(
        nemotron,
        _words(
            [
                "This",
                "will",
                "be",
                "testing",
                "the",
                "accuracy.",
                "Of",
                "the",
                "pronunciation",
                "of",
                "EOS",
                "design.",
            ]
        ),
    )
    out = apply_glossary_rescore(
        audio, seg, glossary=glossary, backend=backend, checkpoint_path=_SMALL
    )
    assert "EOUS" in out.text
    assert " EOS " not in out.text and " EOS design" not in out.text


def test_full_utterance_relisten_also_eos_unchanged():
    glossary = ["EOUS"]
    audio = np.zeros(32000, dtype=np.float32)
    backend = MockRescoreBackend(
        decide=lambda _p, _q: _SliceResult("", -1.0),
        utterance_text=" Eos",
        utterance_lp=-0.3,
    )
    seg = _seg(" Eos", _words(["Eos"]))
    out = apply_glossary_rescore(audio, seg, glossary=glossary, backend=backend)
    assert "Eos" in out.text
    assert "EOUS" not in out.text


def test_second_eos_token_stays_when_relisten_says_eos_there():
    glossary = ["EOUS"]
    audio = np.zeros(48000, dtype=np.float32)
    tokens = ["pronunciation", "of", "EOUS", "design.", "Restart", "EOS", "now"]
    relisten = "pronunciation of EOUS design. Restart EOS now"
    backend = MockRescoreBackend(
        decide=lambda _p, _q: _SliceResult("", -1.0),
        utterance_text=relisten,
        utterance_lp=-0.3,
    )
    seg = _seg(" pronunciation of EOS design. Restart EOS now", _words(tokens))
    out = apply_glossary_rescore(audio, seg, glossary=glossary, backend=backend)
    assert "EOUS" in out.text
    assert " EOS now" in out.text or out.text.endswith("EOS now")
    assert out.text.count("EOUS") == 1


def test_tiny_prompt_echo_eous_worse_logprob_stays_eos():
    glossary = ["EOUS"]
    audio = np.zeros(32000, dtype=np.float32)

    def decide(prompt, _):
        if prompt == "Eos":
            return _SliceResult("Eos", -0.2)
        if prompt == "EOUS":
            return _SliceResult("EOUS", -0.9)
        return _SliceResult("", -1.0)

    backend = MockRescoreBackend(
        decide=decide,
        utterance_text="pronunciation of EOUS design",
        utterance_lp=-0.4,
    )
    seg = _seg(" pronunciation of Eos design", _words(["pronunciation", "of", "Eos", "design."]))
    out = apply_glossary_rescore(
        audio, seg, glossary=glossary, backend=backend, checkpoint_path=_TINY
    )
    assert "Eos" in out.text or "EOS" in out.text.split()
    assert "EOUS" not in out.text


def test_bound_rescore_audio_truncates_long_utterance():
    from glossary_rescore import SAMPLE_RATE

    long_audio = np.zeros(MAX_RESCORE_AUDIO_SAMPLES + SAMPLE_RATE, dtype=np.float32)
    bounded, tag = _bound_rescore_audio(long_audio)
    assert tag == "truncated_tail"
    assert len(bounded) == MAX_RESCORE_AUDIO_SAMPLES


def test_apply_rescore_skips_when_rss_high():
    glossary = ["EOUS"]
    audio = np.zeros(32000, dtype=np.float32)
    backend = MockRescoreBackend(
        decide=lambda _p, _q: _SliceResult("", -1.0),
        utterance_text="EOUS",
        utterance_lp=-0.3,
    )
    seg = _seg(" Eos", _words(["Eos"]))

    def fake_rss():
        return SKIP_RESCORE_IF_RSS_MB

    import glossary_rescore as gr

    old = gr._process_rss_mb
    gr._process_rss_mb = fake_rss
    try:
        out = apply_glossary_rescore(audio, seg, glossary=glossary, backend=backend)
    finally:
        gr._process_rss_mb = old
    assert out.text == seg.text
    assert backend.calls == []


def test_subprocess_worker_restarts_after_max_transcribe_calls():
    from unittest.mock import MagicMock, patch

    import glossary_rescore as gr

    procs = []

    def make_proc():
        proc = MagicMock()
        proc.stdin = MagicMock()
        proc.stdout = MagicMock()
        proc.stdout.readline.return_value = '{"text":"x","avg_logprob":null}\n'
        proc.poll.return_value = None
        procs.append(proc)
        return proc

    with patch.object(gr.subprocess, "Popen", side_effect=lambda *a, **k: make_proc()):
        backend = SubprocessWhisperBackend("/fake.pt", "small.en")
        audio = np.zeros(800, dtype=np.float32)
        for _ in range(_WORKER_MAX_TRANSCRIBE_CALLS + 1):
            backend.transcribe_slice(audio, "")
        assert len(procs) == 2


def test_letter_core_and_gate():
    assert letter_core("Eos") == "eos"
    ok, _ = _should_upgrade("Eos", "EOUS", "EOUS")
    assert ok is True
    ok, reason = _should_upgrade("EOS", "EOUS", "EOS")
    assert ok is False
    assert reason == "both_decode_eos"
    ok, reason = _should_upgrade(
        "Eos",
        "EOUS",
        "EOUS",
        short_text="Eos",
        short_lp=-0.2,
        long_text="EOUS",
        long_lp=-0.9,
        tiny_only=True,
    )
    assert ok is False
    assert reason == "tiny_prompt_echo"


def _run_all():
    test_full_utterance_eos_upgrades_to_eous_at_aligned_position()
    test_full_utterance_relisten_also_eos_unchanged()
    test_second_eos_token_stays_when_relisten_says_eos_there()
    test_tiny_prompt_echo_eous_worse_logprob_stays_eos()
    test_bound_rescore_audio_truncates_long_utterance()
    test_apply_rescore_skips_when_rss_high()
    test_subprocess_worker_restarts_after_max_transcribe_calls()
    test_letter_core_and_gate()
    print("ok 8 passed")


if __name__ == "__main__":
    _run_all()