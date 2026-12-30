#!/usr/bin/env python3
"""Native single-process Nemotron 3.5 ASR server for vic-studio.

Replaces RealtimeSTT + faster_whisper shim with one clean process holding a
single GPU model (~1,512 MiB VRAM) that serves:
  1. TCP :7007 (whisper-overlay live streaming & status protocol)
  2. Unix socket $XDG_RUNTIME_DIR/nemotron-asr.sock (VoiceNotes file transcription
     and hud-stt-heal CUDA health probes)
"""

import argparse
import collections
import json
import logging
import os
import queue
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
from typing import List, NamedTuple, Optional

import numpy as np
import torch
from transformers import AutoProcessor
from transformers.models.nemotron3_5_asr import Nemotron3_5AsrForRNNT

# Reuse glossary rescoring directly without any faster_whisper shim.
_SHIM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nemotron-shim")
if _SHIM_DIR not in sys.path:
    sys.path.insert(0, _SHIM_DIR)
from glossary_rescore import apply_glossary_rescore  # noqa: E402

DEFAULT_MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
MAX_MESSAGE_BYTES = 8 * 1024 * 1024
VALID_LOOKAHEADS = (0, 3, 6, 13)
SAMPLE_RATE = 16000
SILERO_FRAME_SAMPLES = 512  # 32 ms at 16 kHz
# Rolling preview window — do not retranscribe the full growing utterance each tick.
PREVIEW_WINDOW_SEC = 4.0
PREVIEW_WINDOW_SAMPLES = int(PREVIEW_WINDOW_SEC * SAMPLE_RATE)


class Word(NamedTuple):
    start: float
    end: float
    word: str
    probability: float


class Segment(NamedTuple):
    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: List[int]
    temperature: float
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float
    words: Optional[List[Word]]


def default_socket_path() -> str:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return os.environ.get("NEMOTRON_ASR_SOCKET", os.path.join(runtime, "nemotron-asr.sock"))


def synthesize_words(text: str, duration: float, is_realtime: bool = False) -> List[Word]:
    tokens = text.split()
    if not tokens:
        return []
    step = duration / len(tokens)
    words = []
    n = len(tokens)
    for i, token in enumerate(tokens):
        if is_realtime:
            dist = n - 1 - i
            if dist == 0:
                prob = 0.20
            elif dist == 1:
                prob = 0.42
            elif dist == 2:
                prob = 0.68
            else:
                prob = min(0.95, 0.85 + (dist - 3) * 0.02)
        else:
            prob = 1.0
        words.append(Word(
            start=round(i * step, 3),
            end=round((i + 1) * step, 3),
            word=(token if i == 0 else " " + token),
            probability=prob,
        ))
    return words


def make_segment(audio: np.ndarray, text: str, duration: float, is_realtime: bool, language: str) -> Segment:
    words = synthesize_words(text, duration, is_realtime=is_realtime)
    seg = Segment(
        id=0,
        seek=0,
        start=0.0,
        end=duration,
        text=" " + text,
        tokens=[],
        temperature=0.0,
        avg_logprob=0.0,
        compression_ratio=0.0,
        no_speech_prob=0.0,
        words=words,
    )
    if not is_realtime:
        try:
            seg = apply_glossary_rescore(audio, seg, language=language or "en")
        except Exception:
            logging.warning("glossary rescore failed; keeping Nemotron text", exc_info=True)
    return seg


def send_tcp_message(sock: socket.socket, message: dict) -> None:
    payload = json.dumps(message).encode("utf-8")
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def recv_tcp_message(sock: socket.socket):
    length_bytes = recv_exact(sock, 4)
    if not length_bytes:
        return None
    message_length = struct.unpack("!I", length_bytes)[0]
    is_audio = (message_length & 0x80000000) != 0
    message_length &= ~0x80000000
    if message_length > MAX_MESSAGE_BYTES:
        raise ValueError(f"message length {message_length} exceeds {MAX_MESSAGE_BYTES}")
    message_bytes = recv_exact(sock, message_length)
    if message_bytes is None:
        return None
    if is_audio:
        return message_bytes
    return json.loads(message_bytes.decode("utf-8"))


class NemotronEngine:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "cuda:0"):
        if device.startswith("cuda") and not torch.cuda.is_available():
            logging.warning("CUDA unavailable; falling back to CPU float32")
            device = "cpu"
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model_id = model_id
        self.lock = threading.Lock()
        self._last_lookahead = None

        logging.info("Loading Nemotron ASR %s on %s (%s)", model_id, self.device, self.dtype)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Nemotron3_5AsrForRNNT.from_pretrained(
            model_id, dtype=self.dtype
        ).to(self.device).eval()

        hub_dir = os.path.expanduser("~/.cache/torch/hub/snakers4_silero-vad_master")
        if os.path.isdir(hub_dir):
            self.vad_model, _ = torch.hub.load(hub_dir, "silero_vad", source="local", onnx=False)
        else:
            self.vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", onnx=False)
        self.vad_model.to("cpu").eval()
        self.vad_lock = threading.Lock()
        logging.info("Nemotron ASR + CPU Silero VAD ready on %s", self.device)

    def vad_prob(self, frame_f32: np.ndarray) -> float:
        with self.vad_lock:
            tensor = torch.from_numpy(frame_f32)
            with torch.no_grad():
                return float(self.vad_model(tensor, SAMPLE_RATE).item())

    def reset_vad(self) -> None:
        with self.vad_lock:
            self.vad_model.reset_states()

    def transcribe(self, audio: np.ndarray, language: str = "en", lookahead: int = 13) -> str:
        if lookahead not in VALID_LOOKAHEADS:
            lookahead = 13
        with self.lock:
            text = ""
            inputs = None
            out = None
            try:
                if self._last_lookahead != lookahead:
                    self.processor.set_num_lookahead_tokens(lookahead)
                    self._last_lookahead = lookahead
                inputs = self.processor(
                    audio=audio,
                    sampling_rate=SAMPLE_RATE,
                    language=language or "en",
                    return_tensors="pt",
                ).to(self.device, self.dtype)
                with torch.no_grad():
                    out = self.model.generate(**inputs)
                decoded = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
                text = (decoded[0] if decoded else "").strip()
            finally:
                if self.device.startswith("cuda"):
                    if inputs is not None:
                        del inputs
                    if out is not None:
                        del out
                    torch.cuda.empty_cache()
            return text

    def release_cuda_cache(self) -> None:
        with self.lock:
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()

    def health_check(self) -> dict:
        probe_audio = np.zeros(4000, dtype=np.float32)
        _ = self.transcribe(probe_audio, language="en", lookahead=3)
        return {"ok": True, "device": self.device, "model": self.model_id}


def send_unix_json(conn, obj: dict) -> None:
    payload = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("!I", len(payload)) + payload)


class UnixASRHandler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            hdr_len_b = recv_exact(self.connection, 4)
            if not hdr_len_b:
                return
            hdr_len = struct.unpack("!I", hdr_len_b)[0]
            if hdr_len > MAX_MESSAGE_BYTES:
                raise ValueError(f"header length {hdr_len} exceeds {MAX_MESSAGE_BYTES}")
            header = json.loads(recv_exact(self.connection, hdr_len).decode("utf-8"))
            pcm_len = struct.unpack("!I", recv_exact(self.connection, 4))[0]
            if pcm_len > MAX_MESSAGE_BYTES:
                raise ValueError(f"pcm length {pcm_len} exceeds {MAX_MESSAGE_BYTES}")
            pcm_bytes = recv_exact(self.connection, pcm_len) if pcm_len > 0 else b""

            op = header.get("op", "transcribe")
            engine: NemotronEngine = self.server.engine
            if op == "health":
                send_unix_json(self.connection, engine.health_check())
                return
            if op != "transcribe":
                send_unix_json(self.connection, {"ok": False, "error": f"unknown op: {op}"})
                return

            audio = np.frombuffer(pcm_bytes, dtype=np.float32)
            if audio.size == 0:
                send_unix_json(self.connection, {"ok": True, "text": ""})
                return

            language = header.get("language") or "en"
            lookahead = int(header.get("lookahead", 13))
            text = engine.transcribe(audio, language=language, lookahead=lookahead)
            if text and header.get("glossary", True):
                seg = make_segment(audio, text, len(audio) / SAMPLE_RATE, is_realtime=False, language=language)
                text = seg.text.strip()
            send_unix_json(self.connection, {"ok": True, "text": text})
        except Exception as exc:
            logging.exception("Unix socket request failed")
            try:
                send_unix_json(self.connection, {"ok": False, "error": str(exc)})
            except Exception:
                pass


class ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class StreamSession:
    def __init__(
        self,
        engine: NemotronEngine,
        out_queue: queue.Queue,
        language: str = "en",
        vad_threshold: float = 0.4,
        silence_sec: float = 0.7,
        preview_interval: float = 0.25,
    ):
        self.engine = engine
        self.out_queue = out_queue
        self.language = language
        self.vad_threshold = vad_threshold
        self.silence_frames_needed = max(1, int(round(silence_sec * SAMPLE_RATE / SILERO_FRAME_SAMPLES)))
        self.preview_interval = preview_interval

        self.buf_lock = threading.Lock()
        self.pcm_residual = bytearray()
        self.pre_speech = collections.deque(maxlen=12)
        self.speech_chunks: List[np.ndarray] = []
        self.speech_samples = 0
        self.in_speech = False
        self.silence_frames = 0
        self.last_preview_samples = 0
        self.last_preview_time = 0.0

        self.session_text_parts: List[str] = []
        self.session_segments: List[dict] = []
        self.closed = threading.Event()
        self.engine.reset_vad()

        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()

    def feed_pcm_s16le(self, data: bytes) -> None:
        self.pcm_residual.extend(data)
        frame_bytes = SILERO_FRAME_SAMPLES * 2
        offset = 0
        n = len(self.pcm_residual)
        completed_audio = None

        while offset + frame_bytes <= n:
            raw = bytes(self.pcm_residual[offset:offset + frame_bytes])
            offset += frame_bytes
            frame_f32 = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            prob = self.engine.vad_prob(frame_f32)
            is_voice = prob >= self.vad_threshold

            with self.buf_lock:
                if not self.in_speech:
                    self.pre_speech.append(frame_f32)
                    if is_voice:
                        self.in_speech = True
                        self.silence_frames = 0
                        self.speech_chunks = list(self.pre_speech)
                        self.speech_samples = sum(len(c) for c in self.speech_chunks)
                        self.pre_speech.clear()
                else:
                    self.speech_chunks.append(frame_f32)
                    self.speech_samples += len(frame_f32)
                    if is_voice:
                        self.silence_frames = 0
                    else:
                        self.silence_frames += 1
                        if self.silence_frames >= self.silence_frames_needed:
                            completed_audio = np.concatenate(self.speech_chunks)
                            self.speech_chunks = []
                            self.speech_samples = 0
                            self.in_speech = False
                            self.silence_frames = 0
                            self.last_preview_samples = 0

            if completed_audio is not None:
                self._emit_utterance(completed_audio)
                completed_audio = None

        if offset > 0:
            del self.pcm_residual[:offset]

    def _preview_audio_window(self) -> np.ndarray:
        """Concatenate only the trailing preview window from live speech chunks."""
        with self.buf_lock:
            if not self.speech_chunks:
                return np.array([], dtype=np.float32)
            if self.speech_samples <= PREVIEW_WINDOW_SAMPLES:
                return np.concatenate(self.speech_chunks)
            need = PREVIEW_WINDOW_SAMPLES
            tail: List[np.ndarray] = []
            for chunk in reversed(self.speech_chunks):
                if need <= 0:
                    break
                if len(chunk) <= need:
                    tail.append(chunk)
                    need -= len(chunk)
                else:
                    tail.append(chunk[-need:])
                    need = 0
                    break
            tail.reverse()
            return np.concatenate(tail) if tail else np.array([], dtype=np.float32)

    def _reset_session_buffers(self) -> None:
        with self.buf_lock:
            self.speech_chunks = []
            self.speech_samples = 0
            self.in_speech = False
            self.silence_frames = 0
            self.pre_speech.clear()
            self.pcm_residual.clear()
            self.last_preview_samples = 0
            self.last_preview_time = 0.0
        self.session_text_parts.clear()
        self.session_segments.clear()
        self.engine.reset_vad()

    def _preview_loop(self) -> None:
        while not self.closed.is_set():
            time.sleep(0.05)
            now = time.monotonic()
            with self.buf_lock:
                if (
                    not self.in_speech
                    or self.speech_samples < int(0.25 * SAMPLE_RATE)
                    or self.speech_samples == self.last_preview_samples
                    or (now - self.last_preview_time) < self.preview_interval
                ):
                    continue
                self.last_preview_samples = self.speech_samples
                self.last_preview_time = now
            audio = self._preview_audio_window()
            if len(audio) < int(0.25 * SAMPLE_RATE):
                continue

            try:
                text = self.engine.transcribe(audio, language=self.language, lookahead=3)
            except Exception:
                logging.exception("Preview transcription failed")
                continue
            finally:
                self.engine.release_cuda_cache()
            if text and not self.closed.is_set():
                seg = make_segment(audio, text, len(audio) / SAMPLE_RATE, is_realtime=True, language=self.language)
                self.out_queue.put(dict(kind="realtime", text=seg.text.strip(), segments=[seg._asdict()]))
            del audio

    def _emit_utterance(self, audio: np.ndarray) -> None:
        if len(audio) < int(0.15 * SAMPLE_RATE):
            return
        try:
            text = self.engine.transcribe(audio, language=self.language, lookahead=13)
        finally:
            self.engine.release_cuda_cache()
        if not text:
            return
        seg = make_segment(audio, text, len(audio) / SAMPLE_RATE, is_realtime=False, language=self.language)
        final_text = seg.text.strip()
        if not final_text:
            return
        seg_dict = seg._asdict()
        self.session_text_parts.append(final_text)
        self.session_segments.append(seg_dict)
        self.out_queue.put(dict(kind="utterance", text=final_text, segments=[seg_dict]))
        del audio

    def flush(self) -> None:
        try:
            remaining = None
            with self.buf_lock:
                if self.speech_chunks:
                    remaining = np.concatenate(self.speech_chunks)
            if remaining is not None and len(remaining) >= int(0.15 * SAMPLE_RATE):
                try:
                    text = self.engine.transcribe(remaining, language=self.language, lookahead=13)
                finally:
                    self.engine.release_cuda_cache()
                if text:
                    seg = make_segment(
                        remaining,
                        text,
                        len(remaining) / SAMPLE_RATE,
                        is_realtime=False,
                        language=self.language,
                    )
                    final_text = seg.text.strip()
                    if final_text:
                        self.session_text_parts.append(final_text)
                        self.session_segments.append(seg._asdict())
                del remaining

            if self.session_text_parts:
                full_text = " ".join(self.session_text_parts)
                segments_snapshot = list(self.session_segments)
                self.out_queue.put(dict(kind="result", text=full_text, segments=segments_snapshot))
            else:
                self.out_queue.put(dict(kind="flush_done", text="", segments=[]))
        finally:
            self._reset_session_buffers()

    def close(self) -> None:
        self.closed.set()
        self.preview_thread.join(timeout=1.0)


class Client:
    def __init__(self, tag, conn):
        self.tag = tag
        self.conn = conn
        self.mode = None
        self.is_true_client = False
        self.waiting = False
        self.queue = queue.Queue()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7007)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    engine = NemotronEngine(model_id=args.model, device=args.device)

    sock_path = default_socket_path()
    os.makedirs(os.path.dirname(sock_path), exist_ok=True)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    unix_server = ThreadingUnixServer(sock_path, UnixASRHandler)
    unix_server.engine = engine
    os.chmod(sock_path, 0o600)
    threading.Thread(target=unix_server.serve_forever, daemon=True).start()
    logging.info("Unix ASR socket listening on %s", sock_path)

    clients = {}
    clients_lock = threading.Lock()
    session_lock = threading.Lock()

    def refresh_status(target=None):
        with clients_lock:
            n_clients = sum(1 for c in clients.values() if c.is_true_client)
            n_waiting = sum(1 for c in clients.values() if c.is_true_client and c.waiting)
            status = {"clients": n_clients, "waiting": n_waiting}
            targets = [target] if target is not None else [c for c in clients.values() if c.mode == "status"]
        for c in targets:
            c.queue.put(status)

    def handle_tcp_client(conn, addr):
        tag = f"{addr[0]}:{addr[1]}"
        client = Client(tag, conn)
        with clients_lock:
            clients[addr] = client
        try:
            init = recv_tcp_message(conn)
            if not isinstance(init, dict) or "mode" not in init:
                return
            client.mode = init["mode"]
            client.is_true_client = (init["mode"] == "stream")
            logging.info("%s connected mode=%s", tag, client.mode)

            if client.mode == "status":
                refresh_status(client)
                while True:
                    status = client.queue.get()
                    if status is None:
                        return
                    send_tcp_message(conn, status)
                    client.queue.task_done()
            else:
                client.waiting = True
                refresh_status()
                send_tcp_message(conn, {"status": "waiting for lock"})

                with session_lock:
                    client.waiting = False
                    refresh_status()
                    send_tcp_message(conn, {"status": "lock acquired"})
                    session = StreamSession(engine, client.queue, language=args.language)

                    def sender():
                        try:
                            while True:
                                msg = client.queue.get()
                                if msg is None:
                                    return
                                send_tcp_message(conn, msg)
                                client.queue.task_done()
                        except (OSError, ConnectionError):
                            pass

                    t = threading.Thread(target=sender, daemon=True)
                    t.start()
                    try:
                        while True:
                            msg = recv_tcp_message(conn)
                            if msg is None:
                                break
                            if isinstance(msg, bytes):
                                session.feed_pcm_s16le(msg)
                            elif isinstance(msg, dict) and msg.get("action") == "flush":
                                logging.info("%s flush requested", tag)
                                session.flush()
                    except (OSError, ConnectionError):
                        pass
                    finally:
                        session.close()
                        client.queue.put(None)
                        t.join(timeout=2.0)
        except Exception:
            logging.exception("%s client handler error", tag)
        finally:
            with clients_lock:
                clients.pop(addr, None)
            refresh_status()
            try:
                conn.close()
            except OSError:
                pass

    stop_event = threading.Event()
    tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tcp_sock.bind((args.host, args.port))
    tcp_sock.listen()
    tcp_sock.settimeout(1.0)
    logging.info("TCP :%d listening on %s", args.port, args.host)

    def _shutdown(signum, _frame):
        logging.info("Signal %s received, shutting down", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        while not stop_event.is_set():
            try:
                conn, addr = tcp_sock.accept()
            except socket.timeout:
                continue
            conn.setblocking(True)
            threading.Thread(target=handle_tcp_client, args=(conn, addr), daemon=True).start()
    finally:
        tcp_sock.close()
        unix_server.shutdown()
        unix_server.server_close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)


if __name__ == "__main__":
    main()
