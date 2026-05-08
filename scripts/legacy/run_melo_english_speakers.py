#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import time
import wave
from pathlib import Path

import soundfile as sf
from melo.api import TTS


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def add_punc(text: str) -> str:
    return text if text[-1:] in ".!?;:," else text + "."


def convert_16k_mono_s16(src: Path, dst: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            str(dst),
        ],
        check=True,
    )


def verify_wav(path: Path) -> dict:
    with wave.open(str(path), "rb") as wav:
        return {
            "sample_rate": wav.getframerate(),
            "channels": wav.getnchannels(),
            "sample_width": wav.getsampwidth(),
            "frames": wav.getnframes(),
            "duration": wav.getnframes() / wav.getframerate(),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="yingwen.txt")
    parser.add_argument("--out-prefix", default="bstemp/melo_tts_yingwen")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--noise-scale", type=float, default=0.45)
    parser.add_argument("--noise-scale-w", type=float, default=0.6)
    parser.add_argument("--sdp-ratio", type=float, default=0.2)
    parser.add_argument("--use-bert", action="store_true")
    parser.add_argument("--use-hf", action="store_true", help="Download English checkpoint from Hugging Face instead of the upstream S3 mirror.")
    args = parser.parse_args()

    lines = read_lines(Path(args.text))
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    load_start = time.perf_counter()
    model = TTS(language="EN", device="cpu", use_hf=args.use_hf)
    if not args.use_bert:
        model.hps.data.disable_bert = True
    load_sec = time.perf_counter() - load_start
    speakers = list(model.hps.data.spk2id.keys())

    summary = {
        "engine": "MeloTTS",
        "language": "EN",
        "text": args.text,
        "line_count": len(lines),
        "speakers": speakers,
        "target_audio": {"sample_rate": 16000, "channels": 1, "sample_width": 2},
        "source_sample_rate": int(model.hps.data.sampling_rate),
        "use_bert": bool(args.use_bert),
        "use_hf": bool(args.use_hf),
        "load_sec": load_sec,
        "started_at": started_at,
        "speaker_stats": [],
    }

    print(f"loaded EN model in {load_sec:.2f}s, speakers={speakers}, lines={len(lines)}", flush=True)
    grand_wall = 0.0
    grand_audio = 0.0

    for speaker in speakers:
        speaker_id = int(model.hps.data.spk2id[speaker])
        out_dir = Path(f"{args.out_prefix}_{speaker}")
        raw_dir = out_dir / "_raw"
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)

        speaker_stat = {
            "speaker": speaker,
            "speaker_id": speaker_id,
            "out_dir": str(out_dir),
            "items": [],
            "total_synth_sec": 0.0,
            "total_audio_sec": 0.0,
        }
        print(f"speaker {speaker} -> {out_dir}", flush=True)

        for index, line in enumerate(lines, 1):
            tts_text = add_punc(line)
            raw = raw_dir / f"{index:03d}.wav"
            wav_path = out_dir / f"{index:03d}.wav"
            mp3_path = out_dir / f"{index:03d}.mp3"

            item_start = time.perf_counter()
            audio = model.tts_to_file(
                tts_text,
                speaker_id,
                output_path=None,
                sdp_ratio=args.sdp_ratio,
                noise_scale=args.noise_scale,
                noise_scale_w=args.noise_scale_w,
                speed=args.speed,
                quiet=True,
            )
            sf.write(str(raw), audio, int(model.hps.data.sampling_rate), subtype="PCM_16")
            convert_16k_mono_s16(raw, wav_path)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(wav_path),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "128k",
                    str(mp3_path),
                ],
                check=True,
            )
            wall = time.perf_counter() - item_start
            info = verify_wav(wav_path)
            item = {
                "index": index,
                "input_text": line,
                "tts_text": tts_text,
                "wav": str(wav_path),
                "mp3": str(mp3_path),
                "raw_wav": str(raw),
                "synth_sec": wall,
                **info,
                "rtf": wall / info["duration"] if info["duration"] else None,
            }
            speaker_stat["items"].append(item)
            speaker_stat["total_synth_sec"] += wall
            speaker_stat["total_audio_sec"] += info["duration"]
            grand_wall += wall
            grand_audio += info["duration"]

            if index == 1 or index == len(lines) or index % 10 == 0:
                print(
                    f"{speaker} [{index}/{len(lines)}] wall={wall:.2f}s audio={info['duration']:.2f}s wav={wav_path}",
                    flush=True,
                )

            speaker_stat["avg_rtf"] = (
                speaker_stat["total_synth_sec"] / speaker_stat["total_audio_sec"]
                if speaker_stat["total_audio_sec"]
                else None
            )
            (out_dir / "stats.json").write_text(json.dumps(speaker_stat, ensure_ascii=False, indent=2), encoding="utf-8")

        summary["speaker_stats"].append(
            {k: v for k, v in speaker_stat.items() if k != "items"}
        )
        summary["total_synth_sec"] = grand_wall
        summary["total_audio_sec"] = grand_audio
        summary["avg_rtf"] = grand_wall / grand_audio if grand_audio else None
        summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        Path(f"{args.out_prefix}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ["load_sec", "total_synth_sec", "total_audio_sec", "avg_rtf"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
