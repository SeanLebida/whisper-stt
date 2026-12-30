# whisper-stt

Native Nemotron 3.5 streaming ASR for local dictation on vic-studio.

## Runtime layout

Production install stays at **`/home/vic/.local/share/whisper-stt`** (this repo is source; copy or sync there after land).

- **Python env:** `venv-nemo/` next to the server (not in git). Create with Python 3.12+, then install deps with PyTorch’s CUDA 13.0 wheel index (a plain `pip install -r requirements.txt` without it will not resolve `torch==2.13.0+cu130`):

  ```fish
  python3.12 -m venv venv-nemo
  venv-nemo/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
  ```

  Glossary relisten uses **system** `/usr/bin/python3` plus checkpoints under `~/.cache/whisper` (also not in git).
- **Server:** `nemotron-stt-server.py` on **127.0.0.1:7007** and the Nemotron Unix socket (`$XDG_RUNTIME_DIR/nemotron-asr.sock`).
- **Client:** [whisper-overlay](https://github.com/SeanLebida/whisper-overlay) (separate repo).

`RealtimeSTT/` is not part of this server; the live stack replaced RealtimeSTT + the faster-whisper shim with a single-process Nemotron server. `sounds/*.wav` in the live tree are overlay chimes, not used by the server, and are omitted here.

## Tests

```fish
cd /home/vic/.local/share/whisper-stt  # or this checkout
venv-nemo/bin/python test_nemotron_stt_memory.py
venv-nemo/bin/python nemotron-shim/test_glossary_rescore.py
```

## Systemd

User unit `whisper-stt-server.service` and memory drop-in `whisper-stt-server.service.d/50-memory.conf` are tracked in **dotfiles**, not this repo. The unit’s `ExecStart` invokes `venv-nemo/bin/python` explicitly (the script shebang is portable `env python3` only).