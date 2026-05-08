---
name: melotts
description: Self-contained local MeloTTS text-to-speech synthesis for Chinese Mandarin and English. Use when Codex needs to synthesize TTS audio from text files using the bundled melotts directory, run local CPU inference without downloading models, choose Chinese or English speakers, set speed/volume/concurrency, verify 16kHz mono 16-bit WAV outputs, or help package/publish this offline TTS bundle via git.
---

# MeloTTS

## Core Rules

- Work from the skill directory: `cd <path-to-melotts>`.
- Use the bundled command `./tts`; do not call remote Hugging Face/S3 downloads.
- Outputs must remain WAV PCM: `16000Hz`, mono, `16-bit`.
- Use local models only: `models/ZH` and `models/EN`.
- Use the bundled Python environment: `.venv/bin/python` via `./tts`.

## Quick Commands

Chinese, recommended default:

```bash
./tts --language ZH --speaker ZH --text texts/test.txt --out-dir outputs/test_zh --concurrency 8 --speed 1.08 --volume 1.0
```

English single speaker:

```bash
./tts --language EN --speaker EN-US --text texts/yingwen.txt --out-dir outputs/yingwen_EN-US --concurrency 1 --speed 1.0 --volume 1.0
```

English all speakers:

```bash
./tts --language EN --speaker all --text texts/yingwen.txt --out-dir outputs/yingwen --concurrency 1 --speed 1.0
```

Quick validation after cloning or moving the folder:

```bash
scripts/verify_local.sh
```

## Parameters

- `--text`: input text file; one non-empty line becomes one WAV.
- `--out-dir`: output directory.
- `--language`: `ZH` or `EN`.
- `--speaker`: `ZH` for Chinese; English supports `EN-US`, `EN-BR`, `EN_INDIA`, `EN-AU`, `EN-Default`, or `all`.
- `--concurrency`: parallel workers. For this i5-1340P CPU, use `8` for stable Chinese batch synthesis; `9` is fastest but higher pressure; avoid `10`.
- `--speed`: speech rate. Previously accepted Chinese samples used `1.08`; English used `1.0`.
- `--volume`: post-synthesis gain. Use `1.0` by default; try `1.1` or `1.15` if output is too quiet.
- `--limit`: synthesize only first N non-empty lines for testing.

## Git Publishing Notes

This skill intentionally bundles `.venv` and local model checkpoints so users can run after clone without environment setup. It is Linux x86_64 / Python 3.12 oriented.

If publishing to GitHub or any host with a 100MB file limit, use Git LFS. Large files include:

- `models/ZH/checkpoint.pth`
- `models/EN/checkpoint.pth`
- `.venv/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so`
- `.venv/lib/python3.12/site-packages/llvmlite/binding/libllvmlite.so`

The included `.gitattributes` tracks model checkpoints and large shared libraries with LFS. Do not remove it if pushing to GitHub.

## Troubleshooting

- If `./tts` fails after moving the folder, run `./tts --help` first; the wrapper resolves paths relative to the current skill directory.
- If English G2P complains about NLTK data, confirm `nltk_data/` exists in this directory.
- If a batch heats the CPU or memory pressure is high, reduce `--concurrency` to `6` or `7`.
- If outputs need inspection, read each `stats.json` under the output directory.
