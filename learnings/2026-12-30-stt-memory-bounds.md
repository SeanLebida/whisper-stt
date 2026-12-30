# STT memory bounds (preview window, flush reset, rescore cap)

## What changed
- Live Nemotron server (`nemotron-stt-server.py`): rolling 4s preview window, CUDA cache release after transcribe, flush resets session buffers without tearing down the TCP session.
- `nemotron-shim/glossary_rescore.py`: skip relisten when process RSS ≥ 4 GiB, tail-truncate relisten audio to 45s, restart Whisper subprocess worker every 400 rescoring calls.
- User unit drop-in `~/.config/systemd/user/whisper-stt-server.service.d/50-memory.conf`: **MemoryHigh=6G**, **MemoryMax=8G**, **MemorySwapMax=1536M** (raised from MemoryHigh=4G / MemoryMax=6G so warm ~4 GiB baseline is not on the high mark).
- Tests: `test_nemotron_stt_memory.py`, extended `nemotron-shim/test_glossary_rescore.py`.

## Why it mattered
- Preview transcribed the entire growing utterance every ~250 ms and glossary rescore shipped full-utterance audio to a long-lived worker, driving multi‑GB RAM and swap during long dictations (incident peaks ~9–10 GiB RAM plus heavy swap).

## Gotchas / pitfalls
- Rescore skip uses **process RSS**, not cgroup MemoryCurrent; raising MemoryHigh does not change the 4 GiB RSS skip threshold.
- Memory limits apply after `systemctl --user daemon-reload`; a service restart is only required if the running cgroup still shows old limits.
- The running server serves whatever Python is on disk until `whisper-stt-server.service` is restarted.

## Verification
- `venv-nemo/bin/python test_nemotron_stt_memory.py` and `venv-nemo/bin/python nemotron-shim/test_glossary_rescore.py` from the install tree.
- Confirm warm MemoryCurrent ~4 GiB sits below MemoryHigh=6G after reload.