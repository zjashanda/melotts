#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import subprocess
import time
import wave
from pathlib import Path


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def add_punc(text: str) -> str:
    return text if text[-1:] in "。？！,.!?，、；;" else text + "。"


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


def thermal_readings() -> dict[str, float]:
    readings: dict[str, float] = {}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            name = (zone / "type").read_text().strip()
            raw = int((zone / "temp").read_text().strip())
        except Exception:
            continue
        readings[f"{zone.name}:{name}"] = raw / 1000.0
    return readings


def important_temp_c(readings: dict[str, float]) -> float | None:
    preferred = [
        value
        for key, value in readings.items()
        if any(token in key for token in ("x86_pkg_temp", "TCPU", "acpitz"))
    ]
    values = preferred or list(readings.values())
    return max(values) if values else None


def wait_for_cooldown(target_c: float, timeout_sec: float) -> dict:
    start = time.perf_counter()
    last_temp = None
    while time.perf_counter() - start < timeout_sec:
        readings = thermal_readings()
        last_temp = important_temp_c(readings)
        if last_temp is None or last_temp <= target_c:
            return {"waited_sec": time.perf_counter() - start, "temp_c": last_temp}
        time.sleep(2.0)
    return {"waited_sec": time.perf_counter() - start, "temp_c": last_temp, "timeout": True}


def worker_main(
    worker_id: int,
    task_q: mp.Queue,
    result_q: mp.Queue,
    ready_q: mp.Queue,
    out_dir: str,
    threads_per_worker: int,
    speed: float,
    noise_scale: float,
    noise_scale_w: float,
    sdp_ratio: float,
) -> None:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads_per_worker)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    started = time.perf_counter()
    try:
        import soundfile as sf
        import torch
        from melo.api import TTS

        torch.set_num_threads(threads_per_worker)
        torch.set_num_interop_threads(1)

        model = TTS(language="ZH", device="cpu", use_hf=True)
        model.language = "ZH"
        model.hps.data.disable_bert = True
        speaker_id = int(model.hps.data.spk2id["ZH"])
        ready_q.put({"worker_id": worker_id, "ok": True, "load_sec": time.perf_counter() - started})

        raw_dir = Path(out_dir) / "_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        out_path = Path(out_dir)
        while True:
            item = task_q.get()
            if item is None:
                break
            index, text = item
            tts_text = add_punc(text)
            raw = raw_dir / f"{index:03d}.wav"
            wav_path = out_path / f"{index:03d}.wav"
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
                sf.write(str(raw), audio, int(model.hps.data.sampling_rate), subtype="PCM_16")
                convert_16k_mono_s16(raw, wav_path)
                try:
                    raw.unlink()
                except OSError:
                    pass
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
                result_q.put(
                    {
                        "ok": False,
                        "worker_id": worker_id,
                        "index": index,
                        "input_text": text,
                        "error": repr(exc),
                    }
                )
                break
    except Exception as exc:
        ready_q.put({"worker_id": worker_id, "ok": False, "error": repr(exc), "load_sec": time.perf_counter() - started})


def run_one(args: argparse.Namespace, concurrency: int, lines: list[str]) -> dict:
    import psutil

    out_dir = Path(args.out_prefix) / f"c{concurrency:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()
    raw_dir = out_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for old in raw_dir.glob("*.wav"):
        old.unlink()

    cooldown = wait_for_cooldown(args.cooldown_temp_c, args.cooldown_timeout_sec)
    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue()
    result_q: mp.Queue = ctx.Queue()
    ready_q: mp.Queue = ctx.Queue()
    workers: list[mp.Process] = []

    run_started = time.perf_counter()
    for worker_id in range(concurrency):
        proc = ctx.Process(
            target=worker_main,
            args=(
                worker_id,
                task_q,
                result_q,
                ready_q,
                str(out_dir),
                args.threads_per_worker,
                args.speed,
                args.noise_scale,
                args.noise_scale_w,
                args.sdp_ratio,
            ),
        )
        proc.start()
        workers.append(proc)
        time.sleep(args.stagger_load_sec)

    cpu_count = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    psutil.cpu_percent(interval=None)
    max_temp = important_temp_c(thermal_readings())
    max_cpu_percent = 0.0
    max_rss = 0
    samples = []
    ready = []
    abort_reason = None

    while len(ready) < concurrency and not abort_reason:
        try:
            msg = ready_q.get(timeout=1.0)
            ready.append(msg)
            if not msg.get("ok"):
                abort_reason = f"worker_load_failed:{msg}"
        except queue.Empty:
            pass
        readings = thermal_readings()
        temp = important_temp_c(readings)
        cpu_percent = psutil.cpu_percent(interval=None)
        rss = sum((psutil.Process(p.pid).memory_info().rss for p in workers if p.pid and p.is_alive()), 0)
        max_temp = max(max_temp or 0, temp or 0)
        max_cpu_percent = max(max_cpu_percent, cpu_percent)
        max_rss = max(max_rss, rss)
        samples.append({"phase": "load", "elapsed_sec": time.perf_counter() - run_started, "temp_c": temp, "cpu_percent": cpu_percent, "rss_bytes": rss})
        if temp is not None and temp >= args.max_temp_c:
            abort_reason = f"temperature {temp:.1f}C >= {args.max_temp_c:.1f}C while loading"

    synth_started = time.perf_counter()
    if not abort_reason:
        for index, text in enumerate(lines, 1):
            task_q.put((index, text))
        for _ in workers:
            task_q.put(None)

    results = []
    completed = 0
    while completed < len(lines) and not abort_reason:
        try:
            msg = result_q.get(timeout=1.0)
            if msg.get("ok"):
                results.append(msg)
                completed += 1
                if completed == 1 or completed == len(lines) or completed % 10 == 0:
                    print(f"c{concurrency:02d} {completed}/{len(lines)} temp={max_temp:.1f}C", flush=True)
            else:
                abort_reason = f"worker_task_failed:{msg}"
        except queue.Empty:
            pass

        readings = thermal_readings()
        temp = important_temp_c(readings)
        cpu_percent = psutil.cpu_percent(interval=None)
        rss = sum((psutil.Process(p.pid).memory_info().rss for p in workers if p.pid and p.is_alive()), 0)
        max_temp = max(max_temp or 0, temp or 0)
        max_cpu_percent = max(max_cpu_percent, cpu_percent)
        max_rss = max(max_rss, rss)
        samples.append({"phase": "synth", "elapsed_sec": time.perf_counter() - run_started, "temp_c": temp, "cpu_percent": cpu_percent, "rss_bytes": rss})
        if temp is not None and temp >= args.max_temp_c:
            abort_reason = f"temperature {temp:.1f}C >= {args.max_temp_c:.1f}C while synthesizing"
        if psutil.virtual_memory().available < args.min_available_mem_gb * 1024**3:
            abort_reason = f"available memory below {args.min_available_mem_gb:.1f}GB"

    if abort_reason:
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
        for proc in workers:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.kill()
    else:
        for proc in workers:
            proc.join()

    run_wall_sec = time.perf_counter() - run_started
    synth_wall_sec = time.perf_counter() - synth_started if not abort_reason else None
    total_audio_sec = sum(item["duration"] for item in results)
    total_item_synth_sec = sum(item["synth_sec"] for item in results)
    stats = {
        "concurrency": concurrency,
        "threads_per_worker": args.threads_per_worker,
        "line_count": len(lines),
        "completed": completed,
        "aborted": bool(abort_reason),
        "abort_reason": abort_reason,
        "out_dir": str(out_dir),
        "cooldown": cooldown,
        "ready": ready,
        "run_wall_sec": run_wall_sec,
        "synth_wall_sec": synth_wall_sec,
        "total_audio_sec": total_audio_sec,
        "total_item_synth_sec": total_item_synth_sec,
        "throughput_items_per_sec": completed / synth_wall_sec if synth_wall_sec and synth_wall_sec > 0 else None,
        "avg_wall_per_item_sec": synth_wall_sec / completed if synth_wall_sec and completed else None,
        "rtf_wall": synth_wall_sec / total_audio_sec if synth_wall_sec and total_audio_sec else None,
        "rtf_item_sum": total_item_synth_sec / total_audio_sec if total_audio_sec else None,
        "max_temp_c": max_temp,
        "max_cpu_percent": max_cpu_percent,
        "max_rss_gb": max_rss / 1024**3,
        "cpu_count_logical": cpu_count,
        "target_audio": {"sample_rate": 16000, "channels": 1, "sample_width": 2},
        "items": sorted(results, key=lambda item: item["index"]),
        "samples": samples,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="test.txt")
    parser.add_argument("--out-prefix", default="bstemp/melo_zh_concurrency_bench")
    parser.add_argument("--concurrency", default="2,3,4,5,6,7,8,9,10")
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--max-temp-c", type=float, default=98.0)
    parser.add_argument("--cooldown-temp-c", type=float, default=92.0)
    parser.add_argument("--cooldown-timeout-sec", type=float, default=60.0)
    parser.add_argument("--min-available-mem-gb", type=float, default=1.5)
    parser.add_argument("--stagger-load-sec", type=float, default=0.8)
    parser.add_argument("--speed", type=float, default=1.08)
    parser.add_argument("--noise-scale", type=float, default=0.45)
    parser.add_argument("--noise-scale-w", type=float, default=0.6)
    parser.add_argument("--sdp-ratio", type=float, default=0.2)
    args = parser.parse_args()

    lines = read_lines(Path(args.text))
    out_prefix = Path(args.out_prefix)
    out_prefix.mkdir(parents=True, exist_ok=True)
    all_stats = []
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    for concurrency in [int(part.strip()) for part in args.concurrency.split(",") if part.strip()]:
        print(f"=== concurrency {concurrency} ===", flush=True)
        stats = run_one(args, concurrency, lines)
        all_stats.append({k: v for k, v in stats.items() if k not in ("items", "samples")})
        summary = {"started_at": started_at, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": all_stats}
        (out_prefix / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "concurrency": stats["concurrency"],
                    "completed": stats["completed"],
                    "aborted": stats["aborted"],
                    "synth_wall_sec": stats["synth_wall_sec"],
                    "avg_wall_per_item_sec": stats["avg_wall_per_item_sec"],
                    "max_temp_c": stats["max_temp_c"],
                    "max_cpu_percent": stats["max_cpu_percent"],
                    "max_rss_gb": stats["max_rss_gb"],
                    "abort_reason": stats["abort_reason"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if stats["aborted"]:
            print("aborted; stop testing higher concurrency for safety", flush=True)
            break


if __name__ == "__main__":
    main()
