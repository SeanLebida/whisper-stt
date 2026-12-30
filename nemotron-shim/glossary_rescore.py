"""Glossary-guided rescore of Nemotron tokens using local openai-whisper on audio."""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

_log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_AUDIO_MS = 100
MAX_RESCORES_PER_UTTERANCE = 3
# Bound relisten payload and skip when the server process is already memory-heavy.
MAX_RESCORE_AUDIO_SEC = 45.0
MAX_RESCORE_AUDIO_SAMPLES = int(MAX_RESCORE_AUDIO_SEC * SAMPLE_RATE)
SKIP_RESCORE_IF_RSS_MB = 4 * 1024
# Restart the long-lived whisper worker after this many relisten calls.
_WORKER_MAX_TRANSCRIBE_CALLS = 400
_PROMPT_ECHO_LOGPROB_GAP = 0.5
_DEFAULT_GLOSSARY = os.path.expanduser("~/.config/whisper-overlay/glossary.txt")
_WHISPER_CACHE = os.path.expanduser("~/.cache/whisper")
_SYSTEM_PYTHON = "/usr/bin/python3"
_CHECKPOINT_PREFERENCE = ("small.en", "base.en", "tiny.en", "tiny")


def letter_core(surface: str) -> str:
    return "".join(ch for ch in surface if ch.isalpha()).lower()


def glossary_fold(core: str) -> str:
    """EOUS-style fold: terminal ``ous`` -> ``os`` (hearing-guard parity)."""
    if core.endswith("ous") and len(core) > 3:
        return core[:-3] + "os"
    return core


def load_glossary(path: Optional[str] = None) -> List[str]:
    glossary_path = path or os.environ.get("WHISPER_OVERLAY_GLOSSARY") or _DEFAULT_GLOSSARY
    if not os.path.isfile(glossary_path):
        return []
    terms: List[str] = []
    with open(glossary_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            terms.append(line)
    return terms


def _token_surfaces(segment) -> List[Tuple[str, str]]:
    """Return (display, strip_leading) word surfaces from segment."""
    if segment.words:
        out: List[Tuple[str, str]] = []
        for w in segment.words:
            raw = w.word
            stripped = raw.lstrip()
            out.append((raw, stripped))
        return out
    text = (segment.text or "").strip()
    if not text:
        return []
    parts = text.split()
    return [(p, p) for p in parts]


def _glossary_match(term: str, token_core: str) -> bool:
    term_core = letter_core(term)
    if not token_core or not term_core:
        return False
    if token_core == term_core:
        return False
    folded = glossary_fold(term_core)
    if token_core == folded:
        return True
    if term_core.startswith(token_core) and len(term_core) > len(token_core):
        return True
    if folded.startswith(token_core) and len(folded) > len(token_core):
        return True
    return False


def _pick_glossary_term(token_stripped: str, glossary: Sequence[str]) -> Optional[str]:
    token_core = letter_core(token_stripped)
    if not token_core:
        return None
    best: Optional[str] = None
    best_len = -1
    for term in glossary:
        if not _glossary_match(term, token_core):
            continue
        clen = len(letter_core(term))
        if clen > best_len:
            best = term
            best_len = clen
    return best


def _align_relisten_to_tokens(
    token_stripped: Sequence[str],
    relisten_text: str,
) -> List[Optional[str]]:
    """Map each Nemotron token index to a relisten word (or None)."""
    relisten_words = relisten_text.split()
    if not token_stripped:
        return []
    if len(token_stripped) == len(relisten_words):
        return list(relisten_words)
    matcher = SequenceMatcher(
        None,
        [letter_core(t) for t in token_stripped],
        [letter_core(w) for w in relisten_words],
    )
    aligned: List[Optional[str]] = [None] * len(token_stripped)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k, j in enumerate(range(j1, j2)):
                aligned[i1 + k] = relisten_words[j]
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for k, j in enumerate(range(j1, j2)):
                aligned[i1 + k] = relisten_words[j]
    return aligned


class RescoreBackend(Protocol):
    def transcribe_slice(
        self, audio: np.ndarray, initial_prompt: str, language: str = "en"
    ) -> Tuple[str, Optional[float]]: ...


@dataclass
class _SliceResult:
    text: str
    avg_logprob: Optional[float]


class MockRescoreBackend:
    """Test double: maps prompt -> (text, logprob) for full-utterance relisten."""

    def __init__(
        self,
        decide: Callable[[str, str], _SliceResult],
        utterance_text: Optional[str] = None,
        utterance_lp: Optional[float] = None,
    ):
        self._decide = decide
        self._utterance_text = utterance_text
        self._utterance_lp = utterance_lp
        self.calls: List[Tuple[str, str]] = []

    def transcribe_slice(
        self, audio: np.ndarray, initial_prompt: str, language: str = "en"
    ) -> Tuple[str, Optional[float]]:
        self.calls.append((initial_prompt, initial_prompt))
        if self._utterance_text is not None and initial_prompt == "":
            return self._utterance_text, self._utterance_lp
        r = self._decide(initial_prompt, initial_prompt)
        return r.text, r.avg_logprob


def _resolve_checkpoint() -> Optional[str]:
    for name in _CHECKPOINT_PREFERENCE:
        path = os.path.join(_WHISPER_CACHE, f"{name}.pt")
        if os.path.isfile(path):
            return path
    return None


def _checkpoint_is_tiny_only(checkpoint: Optional[str]) -> bool:
    if not checkpoint:
        return False
    base = os.path.basename(checkpoint)
    return base in ("tiny.en.pt", "tiny.pt")


class InlineWhisperBackend:
    """openai-whisper in-process when importable (never via faster_whisper shim)."""

    def __init__(self, checkpoint_path: str, model_name: str):
        import whisper  # type: ignore

        self._model = whisper.load_model(model_name, download_root=_WHISPER_CACHE)
        self._checkpoint_path = checkpoint_path
        self._model_name = model_name

    def transcribe_slice(
        self, audio: np.ndarray, initial_prompt: str, language: str = "en"
    ) -> Tuple[str, Optional[float]]:
        import whisper  # type: ignore

        if len(audio) == 0:
            return "", None
        result = self._model.transcribe(
            audio,
            language=language,
            initial_prompt=initial_prompt,
            fp16=False,
            verbose=False,
        )
        text = (result.get("text") or "").strip()
        avg = None
        segs = result.get("segments") or []
        if segs:
            probs = [s.get("avg_logprob") for s in segs if s.get("avg_logprob") is not None]
            if probs:
                avg = float(sum(probs) / len(probs))
        return text, avg


def _subprocess_worker_env() -> dict:
    """Worker uses system openai-whisper; drop nemotron shim from PYTHONPATH."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return env


class SubprocessWhisperBackend:
    """Long-lived /usr/bin/python3 worker; model loads once per worker process."""

    def __init__(self, checkpoint_path: str, model_name: str):
        self._lock = threading.Lock()
        self._checkpoint_path = checkpoint_path
        self._model_name = model_name
        self._transcribe_calls = 0
        self._proc: Optional[subprocess.Popen] = None
        self._start_worker()

    def _worker_script(self) -> str:
        shim_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(shim_dir, "glossary_rescore.py")

    def _start_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self.close()
        self._proc = subprocess.Popen(
            [
                _SYSTEM_PYTHON,
                self._worker_script(),
                "--worker",
                "--model",
                self._model_name,
                "--download-root",
                _WHISPER_CACHE,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=_subprocess_worker_env(),
        )
        self._transcribe_calls = 0

    def _maybe_restart_worker(self) -> None:
        if self._transcribe_calls >= _WORKER_MAX_TRANSCRIBE_CALLS:
            _log.info("glossary rescore restarting worker after %d calls", self._transcribe_calls)
            self._start_worker()

    def transcribe_slice(
        self, audio: np.ndarray, initial_prompt: str, language: str = "en"
    ) -> Tuple[str, Optional[float]]:
        if len(audio) == 0:
            return "", None
        if len(audio) > MAX_RESCORE_AUDIO_SAMPLES:
            audio = audio[-MAX_RESCORE_AUDIO_SAMPLES:].copy()
        payload = {
            "audio_b64": base64.b64encode(audio.astype(np.float32).tobytes()).decode("ascii"),
            "initial_prompt": initial_prompt,
            "language": language,
        }
        with self._lock:
            self._maybe_restart_worker()
            proc = self._proc
            assert proc and proc.stdin and proc.stdout
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            except OSError as exc:
                _log.warning("glossary rescore worker I/O failed: %s", exc)
                return "", None
            self._transcribe_calls += 1
        if not line:
            _log.warning("glossary rescore worker returned empty line (exited=%s)", proc.poll())
            return "", None
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            _log.warning("glossary rescore worker returned invalid JSON")
            return "", None
        return data.get("text", ""), data.get("avg_logprob")

    def close(self):
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write('{"cmd":"quit"}\n')
                    proc.stdin.flush()
            except OSError:
                pass
            proc.terminate()
        self._proc = None


_backend_lock = threading.Lock()
_backend_instance: Optional[RescoreBackend] = None
_backend_checkpoint: Optional[str] = None


def _checkpoint_to_name(path: str) -> str:
    base = os.path.basename(path)
    if base.endswith(".pt"):
        return base[:-3]
    return "small.en"


def _try_inline_whisper(checkpoint: str) -> Optional[RescoreBackend]:
    shim_root = os.path.dirname(os.path.abspath(__file__))
    filtered = [p for p in sys.path if os.path.abspath(p) != shim_root]
    old_path = sys.path[:]
    try:
        sys.path[:] = filtered
        sys.modules.pop("whisper", None)
        import whisper  # type: ignore

        name = _checkpoint_to_name(checkpoint)
        return InlineWhisperBackend(checkpoint, name)
    except Exception as exc:
        _log.warning("glossary rescore inline whisper unavailable: %s", exc)
        return None
    finally:
        sys.path[:] = old_path


def get_rescore_backend() -> Optional[RescoreBackend]:
    global _backend_instance, _backend_checkpoint
    with _backend_lock:
        if _backend_instance is not None:
            return _backend_instance
        checkpoint = _resolve_checkpoint()
        _backend_checkpoint = checkpoint
        if not checkpoint:
            _log.info("glossary rescore skip: no local whisper checkpoint")
            return None
        if os.path.isfile(_SYSTEM_PYTHON):
            try:
                _backend_instance = SubprocessWhisperBackend(
                    checkpoint, _checkpoint_to_name(checkpoint)
                )
                _log.info(
                    "glossary rescore backend worker %s",
                    _checkpoint_to_name(checkpoint),
                )
                return _backend_instance
            except Exception:
                _log.warning("glossary rescore worker failed to start", exc_info=True)
        inline = _try_inline_whisper(checkpoint)
        if inline is not None:
            _backend_instance = inline
            _log.info(
                "glossary rescore backend inline whisper %s",
                _checkpoint_to_name(checkpoint),
            )
            return _backend_instance
        _log.info("glossary rescore skip: no whisper import and worker unavailable")
        return None


def get_loaded_checkpoint_path() -> Optional[str]:
    with _backend_lock:
        return _backend_checkpoint


def _process_rss_mb() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError):
        pass
    return 0


def _bound_rescore_audio(audio: np.ndarray) -> Tuple[np.ndarray, str]:
    """Return audio capped for relisten and a skip/truncate reason tag."""
    n = len(audio)
    if n <= MAX_RESCORE_AUDIO_SAMPLES:
        return audio, "ok"
    _log.info(
        "glossary rescore truncate audio_ms=%d to %.0fs tail window",
        int(n / SAMPLE_RATE * 1000),
        MAX_RESCORE_AUDIO_SEC,
    )
    return audio[-MAX_RESCORE_AUDIO_SAMPLES:].copy(), "truncated_tail"


def _should_upgrade(
    short_surface: str,
    glossary_term: str,
    aligned_relisten_word: str,
    short_text: Optional[str] = None,
    short_lp: Optional[float] = None,
    long_text: Optional[str] = None,
    long_lp: Optional[float] = None,
    *,
    tiny_only: bool = False,
) -> Tuple[bool, str]:
    """Return (upgrade?, reject_reason_or_ok)."""
    term_core = letter_core(glossary_term)
    short_core = letter_core(short_surface)
    relisten_core = letter_core(aligned_relisten_word)

    if short_core == relisten_core:
        return False, "both_decode_eos"

    if relisten_core != term_core:
        return False, "relisten_core_mismatch"

    if short_core == term_core:
        return False, "nemotron_already_glossary"

    if tiny_only and short_text is not None and long_text is not None:
        long_core = letter_core(long_text)
        if long_core == term_core and short_lp is not None and long_lp is not None:
            if long_lp < short_lp - _PROMPT_ECHO_LOGPROB_GAP:
                return False, "tiny_prompt_echo"

    return True, "upgrade"


def _log_attempt(
    *,
    token: str,
    audio_ms: int,
    short_text: str,
    long_text: str,
    short_lp: Optional[float],
    long_lp: Optional[float],
    reject_reason: str,
) -> None:
    _log.info(
        "glossary rescore token=%r audio_ms=%d short=%r long=%r short_lp=%s long_lp=%s %s",
        token,
        audio_ms,
        short_text,
        long_text,
        short_lp,
        long_lp,
        reject_reason,
    )


def apply_glossary_rescore(
    audio: np.ndarray,
    segment,
    *,
    glossary: Optional[Sequence[str]] = None,
    backend: Optional[RescoreBackend] = None,
    language: str = "en",
    checkpoint_path: Optional[str] = None,
):
    """Return a new segment with glossary-driven token upgrades after one full relisten."""
    audio_ms = int(len(audio) / SAMPLE_RATE * 1000)
    terms = list(glossary) if glossary is not None else load_glossary()
    if not terms:
        _log.info(
            "glossary rescore skip token=%r audio_ms=%d short=%r long=%r short_lp=%s long_lp=%s missing_glossary",
            "",
            audio_ms,
            "",
            "",
            None,
            None,
        )
        return segment

    surfaces = _token_surfaces(segment)
    if not surfaces:
        _log.info(
            "glossary rescore skip token=%r audio_ms=%d short=%r long=%r short_lp=%s long_lp=%s no_tokens",
            "",
            audio_ms,
            "",
            "",
            None,
            None,
        )
        return segment

    if backend is None:
        backend = get_rescore_backend()
    if backend is None:
        return segment

    if audio_ms < MIN_AUDIO_MS:
        _log.info(
            "glossary rescore skip token=%r audio_ms=%d short=%r long=%r short_lp=%s long_lp=%s audio_too_short",
            "",
            audio_ms,
            "",
            "",
            None,
            None,
        )
        return segment

    rss_mb = _process_rss_mb()
    if rss_mb >= SKIP_RESCORE_IF_RSS_MB:
        _log.info(
            "glossary rescore skip token=%r audio_ms=%d short=%r long=%r short_lp=%s long_lp=%s rss_mb=%d",
            "",
            audio_ms,
            "",
            "",
            None,
            None,
            rss_mb,
        )
        return segment

    ckpt = checkpoint_path if checkpoint_path is not None else get_loaded_checkpoint_path()
    tiny_only = _checkpoint_is_tiny_only(ckpt)

    full, _bound_tag = _bound_rescore_audio(np.asarray(audio, dtype=np.float32))
    try:
        relisten_text, relisten_lp = backend.transcribe_slice(full, "", language=language)
    except Exception as exc:
        _log.warning("glossary rescore full relisten failed: %s", exc, exc_info=True)
        return segment

    stripped_tokens = [s[1] for s in surfaces]
    aligned = _align_relisten_to_tokens(stripped_tokens, relisten_text)

    words_mut = list(segment.words) if segment.words else None
    rescored = 0

    for idx, (_, stripped) in enumerate(surfaces):
        if rescored >= MAX_RESCORES_PER_UTTERANCE:
            break
        glossary_term = _pick_glossary_term(stripped, terms)
        if not glossary_term:
            continue

        aligned_word = aligned[idx] if idx < len(aligned) else None
        if not aligned_word:
            _log_attempt(
                token=stripped,
                audio_ms=audio_ms,
                short_text=stripped,
                long_text=relisten_text,
                short_lp=relisten_lp,
                long_lp=None,
                reject_reason="no_aligned_word",
            )
            continue

        short_text: Optional[str] = None
        short_lp: Optional[float] = None
        long_text: Optional[str] = None
        long_lp: Optional[float] = None

        if tiny_only:
            short_text, short_lp = backend.transcribe_slice(full, stripped, language=language)
            long_text, long_lp = backend.transcribe_slice(full, glossary_term, language=language)

        ok, reason = _should_upgrade(
            stripped,
            glossary_term,
            aligned_word,
            short_text=short_text,
            short_lp=short_lp,
            long_text=long_text,
            long_lp=long_lp,
            tiny_only=tiny_only,
        )

        _log_attempt(
            token=stripped,
            audio_ms=audio_ms,
            short_text=short_text if short_text is not None else stripped,
            long_text=aligned_word if not tiny_only else (long_text or aligned_word),
            short_lp=short_lp if short_lp is not None else relisten_lp,
            long_lp=long_lp,
            reject_reason=reason if not ok else "upgraded",
        )

        if not ok:
            continue

        prefix = ""
        if words_mut and idx < len(words_mut):
            raw = words_mut[idx].word
            prefix = raw[: len(raw) - len(raw.lstrip())]
        new_surface = prefix + glossary_term
        if words_mut and idx < len(words_mut):
            w = words_mut[idx]
            words_mut[idx] = w._replace(word=new_surface)
        else:
            surfaces[idx] = (new_surface.lstrip(), glossary_term)
        rescored += 1

    if words_mut is not None:
        new_text = "".join(w.word for w in words_mut)
        if not new_text.startswith(" "):
            new_text = " " + new_text.strip()
        return segment._replace(text=new_text, words=words_mut)

    parts = [s[1] for s in surfaces]
    new_text = " " + " ".join(parts)
    return segment._replace(text=new_text, words=segment.words)


def _worker_loop(model_name: str, download_root: str) -> None:
    try:
        import whisper  # type: ignore

        model = whisper.load_model(model_name, download_root=download_root)
    except Exception:
        logging.getLogger(__name__).warning("glossary rescore worker model load failed", exc_info=True)
        raise
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            logging.getLogger(__name__).warning("glossary rescore worker bad JSON request")
            continue
        if req.get("cmd") == "quit":
            break
        try:
            audio = np.frombuffer(
                base64.b64decode(req["audio_b64"]), dtype=np.float32
            )
            prompt = req.get("initial_prompt", "")
            lang = req.get("language", "en")
            result = model.transcribe(
                audio,
                language=lang,
                initial_prompt=prompt,
                fp16=False,
                verbose=False,
            )
            text = (result.get("text") or "").strip()
            avg = None
            segs = result.get("segments") or []
            if segs:
                probs = [s.get("avg_logprob") for s in segs if s.get("avg_logprob") is not None]
                if probs:
                    avg = float(sum(probs) / len(probs))
            sys.stdout.write(json.dumps({"text": text, "avg_logprob": avg}) + "\n")
            sys.stdout.flush()
        except Exception:
            logging.getLogger(__name__).warning("glossary rescore worker transcribe failed", exc_info=True)
            sys.stdout.write(json.dumps({"text": "", "avg_logprob": None}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--download-root", default=_WHISPER_CACHE)
    args = parser.parse_args()
    if args.worker:
        _worker_loop(args.model, args.download_root)
    else:
        parser.print_help()