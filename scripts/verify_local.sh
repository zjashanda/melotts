#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
rm -rf outputs/verify_zh outputs/verify_en
./tts --language ZH --speaker ZH --text texts/aoke.txt --limit 1 --out-dir outputs/verify_zh --concurrency 1 --speed 1.08 --volume 1.0
./tts --language EN --speaker EN-US --text texts/yingwen.txt --limit 1 --out-dir outputs/verify_en --concurrency 1 --speed 1.0 --volume 1.0
.venv/bin/python - <<'PY'
import wave
from pathlib import Path
for path in [Path('outputs/verify_zh/001.wav'), Path('outputs/verify_en/001.wav')]:
    with wave.open(str(path), 'rb') as wav:
        spec = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
    if spec != (16000, 1, 2):
        raise SystemExit(f'{path} has wrong wav spec: {spec}')
    print(f'OK {path}: sample_rate=16000 channels=1 sample_width=2')
PY
