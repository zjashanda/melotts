#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "MeloTTS"
MODELS = ROOT / "models"
NLTK_DATA = ROOT / "nltk_data"

os.environ.setdefault("NLTK_DATA", str(NLTK_DATA))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(VENDOR))


def read_lines(path: Path, limit: int = 0) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[:limit] if limit > 0 else lines


def add_punc(text: str, language: str) -> str:
    if text[-1:] in "。？！,.!?，、；;:":
        return text
    return text + ("。" if language == "ZH" else ".")


def local_model_paths(language: str) -> tuple[Path, Path]:
    model_dir = MODELS / language
    config = model_dir / "config.json"
    ckpt = model_dir / "checkpoint.pth"
    if not config.exists() or not ckpt.exists():
        raise FileNotFoundError(f"Missing local model files under {model_dir}")
    return config, ckpt


def load_speaker_names(language: str) -> list[str]:
    config, _ = local_model_paths(language)
    data = json.loads(config.read_text(encoding="utf-8"))
    return list(data["data"]["spk2id"].keys())


def resample_to_16k(audio, source_sr: int, volume: float):
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source_sr != 16000:
        duration = len(audio) / float(source_sr)
        target_len = max(1, int(round(duration * 16000)))
        src_x = np.linspace(0.0, duration, num=len(audio), endpoint=False)
        dst_x = np.linspace(0.0, duration, num=target_len, endpoint=False)
        audio = np.interp(dst_x, src_x, audio).astype(np.float32)
    if volume != 1.0:
        audio = audio * float(volume)
    return np.clip(audio, -0.999, 0.999)


def write_target_wav(path: Path, audio, source_sr: int, volume: float) -> None:
    import numpy as np

    target = resample_to_16k(audio, source_sr, volume)
    pcm = (target * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm.tobytes())


def verify_wav(path: Path) -> dict:
    with wave.open(str(path), "rb") as wav:
        return {
            "sample_rate": wav.getframerate(),
            "channels": wav.getnchannels(),
            "sample_width": wav.getsampwidth(),
            "frames": wav.getnframes(),
            "duration": wav.getnframes() / wav.getframerate(),
        }


def build_model(language: str, threads: int):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    import torch
    from melo.api import TTS

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    config, ckpt = local_model_paths(language)
    model = TTS(
        language=language,
        device="cpu",
        use_hf=False,
        config_path=str(config),
        ckpt_path=str(ckpt),
    )
    if language == "ZH":
        model.language = "ZH"
    model.hps.data.disable_bert = True
    return model


def worker_main(
    worker_id: int,
    task_q: mp.Queue,
    result_q: mp.Queue,
    ready_q: mp.Queue,
    language: str,
    speaker: str,
    out_dir: str,
    threads: int,
    speed: float,
    volume: float,
    noise_scale: float,
    noise_scale_w: float,
    sdp_ratio: float,
) -> None:
    started = time.perf_counter()
    try:
        model = build_model(language, threads)
        speaker_id = int(model.hps.data.spk2id[speaker])
        source_sr = int(model.hps.data.sampling_rate)
        ready_q.put({"worker_id": worker_id, "ok": True, "load_sec": time.perf_counter() - started})
        while True:
            item = task_q.get()
            if item is None:
                break
            index, text = item
            tts_text = add_punc(text, language)
            wav_path = Path(out_dir) / f"{index:03d}.wav"
            item_started = time.perf_counter()
            try:
                audio = model.tts_to_file(
                    tts_text,
                    speaker_id,
                    output_path=None,
                    sdp_ratio=sdp_ratio,
                    noise_scale=noise_scale,
                    noise_scale_w=noise_scale_w,
                    speed=speed,
                    quiet=True,
                )
                write_target_wav(wav_path, audio, source_sr, volume)
                info = verify_wav(wav_path)
                result_q.put(
                    {
                        "ok": True,
                        "worker_id": worker_id,
                        "index": index,
                        "input_text": text,
                        "tts_text": tts_text,
                        "wav": str(wav_path),
                        "synth_sec": time.perf_counter() - item_started,
                        **info,
                    }
                )
            except Exception as exc:
                result_q.put({"ok": False, "worker_id": worker_id, "index": index, "error": repr(exc)})
                break
    except Exception as exc:
        ready_q.put({"worker_id": worker_id, "ok": False, "error": repr(exc), "load_sec": time.perf_counter() - started})


def synth_one_speaker(args: argparse.Namespace, speaker: str, out_dir: Path) -> dict:
    lines = read_lines(Path(args.text), args.limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()

    concurrency = max(1, int(args.concurrency))
    threads = max(1, int(args.threads_per_worker))
    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue()
    result_q: mp.Queue = ctx.Queue()
    ready_q: mp.Queue = ctx.Queue()
    workers = []
    started = time.perf_counter()

    for worker_id in range(concurrency):
        proc = ctx.Process(
            target=worker_main,
            args=(
                worker_id,
                task_q,
                result_q,
                ready_q,
                args.language,
                speaker,
                str(out_dir),
                threads,
                args.speed,
                args.volume,
                args.noise_scale,
                args.noise_scale_w,
                args.sdp_ratio,
            ),
        )
        proc.start()
        workers.append(proc)
        time.sleep(args.stagger_load_sec)

    ready = []
    while len(ready) < concurrency:
        msg = ready_q.get()
        ready.append(msg)
        if not msg.get("ok"):
            for proc in workers:
                if proc.is_alive():
                    proc.terminate()
            raise RuntimeError(f"Worker load failed: {msg}")

    synth_started = time.perf_counter()
    for index, text in enumerate(lines, 1):
        task_q.put((index, text))
    for _ in workers:
        task_q.put(None)

    items = []
    while len(items) < len(lines):
        try:
            msg = result_q.get(timeout=1.0)
        except queue.Empty:
            if all(not proc.is_alive() for proc in workers):
                break
            continue
        if not msg.get("ok"):
            for proc in workers:
                if proc.is_alive():
                    proc.terminate()
            raise RuntimeError(f"Worker task failed: {msg}")
        items.append(msg)
        if len(items) == 1 or len(items) == len(lines) or len(items) % 20 == 0:
            print(f"{speaker} {len(items)}/{len(lines)}", flush=True)

    for proc in workers:
        proc.join()

    items.sort(key=lambda item: item["index"])
    total_synth_sec = time.perf_counter() - synth_started
    total_audio_sec = sum(item["duration"] for item in items)
    stats = {
        "engine": "MeloTTS",
        "language": args.language,
        "speaker": speaker,
        "text": str(args.text),
        "out_dir": str(out_dir),
        "line_count": len(lines),
        "completed": len(items),
        "concurrency": concurrency,
        "threads_per_worker": threads,
        "speed": args.speed,
        "volume": args.volume,
        "noise_scale": args.noise_scale,
        "noise_scale_w": args.noise_scale_w,
        "sdp_ratio": args.sdp_ratio,
        "target_audio": {"sample_rate": 16000, "channels": 1, "sample_width": 2},
        "load_messages": ready,
        "run_wall_sec": time.perf_counter() - started,
        "synth_wall_sec": total_synth_sec,
        "total_audio_sec": total_audio_sec,
        "avg_wall_per_item_sec": total_synth_sec / len(items) if items else None,
        "rtf_wall": total_synth_sec / total_audio_sec if total_audio_sec else None,
        "items": items,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-contained MeloTTS synthesis from local models.")
    parser.add_argument("--text", required=True, help="Text file, one non-empty line per output WAV.")
    parser.add_argument("--limit", type=int, default=0, help="Only synthesize the first N non-empty lines; 0 means all.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--language", choices=["ZH", "EN"], default="ZH")
    parser.add_argument("--speaker", default="", help="Speaker name. Use 'all' for all EN speakers. ZH has only 'ZH'.")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--volume", type=float, default=1.0)
    parser.add_argument("--noise-scale", type=float, default=0.45)
    parser.add_argument("--noise-scale-w", type=float, default=0.6)
    parser.add_argument("--sdp-ratio", type=float, default=0.2)
    parser.add_argument("--stagger-load-sec", type=float, default=0.25)
    args = parser.parse_args()

    speakers = load_speaker_names(args.language)
    if args.speaker == "all":
        selected = speakers
    elif args.speaker:
        if args.speaker not in speakers:
            raise ValueError(f"Unknown speaker {args.speaker!r}; available: {speakers}")
        selected = [args.speaker]
    else:
        selected = ["ZH"] if args.language == "ZH" else [speakers[0]]

    out_base = Path(args.out_dir)
    all_stats = []
    for speaker in selected:
        out_dir = out_base if len(selected) == 1 else out_base.with_name(f"{out_base.name}_{speaker}")
        stats = synth_one_speaker(args, speaker, out_dir)
        all_stats.append({k: v for k, v in stats.items() if k != "items"})
        print(
            json.dumps(
                {
                    "speaker": speaker,
                    "completed": stats["completed"],
                    "synth_wall_sec": stats["synth_wall_sec"],
                    "avg_wall_per_item_sec": stats["avg_wall_per_item_sec"],
                    "rtf_wall": stats["rtf_wall"],
                    "out_dir": stats["out_dir"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    if len(all_stats) > 1:
        summary = {"runs": all_stats, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        out_base.parent.mkdir(parents=True, exist_ok=True)
        (out_base.with_name(f"{out_base.name}_summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
