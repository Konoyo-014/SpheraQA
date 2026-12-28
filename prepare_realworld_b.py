#!/usr/bin/env python3
"""Download, slice, verify, and resample SpheraQA-RealWorld-B YouTube 360° FOA clips.

Public releases of SpheraQA do not redistribute third-party YouTube audio.
This script reproduces the exact 16 kHz 4-channel ACN/SN3D WAV files listed in
realworld_b_youtube_manifest.jsonl directly from their original YouTube sources.

Dependencies: yt-dlp, ffmpeg, ffprobe, numpy, scipy, soundfile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_audio_stream(path: Path) -> tuple[int, int]:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=channels,sample_rate", "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(proc.stdout).get("streams") or []
    if not streams:
        raise RuntimeError(f"No audio stream found in {path}")
    return int(streams[0]["channels"]), int(streams[0]["sample_rate"])


def download_source(youtube_url: str, raw_path: Path, cookies: Path | None) -> Path:
    if raw_path.is_file() and raw_path.stat().st_size > 0:
        return raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f", "bestaudio[audio_channels>=4]/bestaudio",
        "-o", str(raw_path),
        youtube_url,
    ]
    if cookies is not None:
        cmd.extend(["--cookies", str(cookies)])
    subprocess.run(cmd, check=True)
    ch, _ = probe_audio_stream(raw_path)
    if ch != 4:
        raise RuntimeError(f"Expected 4-channel Ambisonics audio for {youtube_url}, got {ch} channels")
    return raw_path


def slice_and_resample(raw_path: Path, start_sec: float, duration_sec: float, out_wav: Path, work_dir: Path) -> None:
    tmp_wav = work_dir / f"{out_wav.stem}.48k.wav"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", str(start_sec),
                "-i", str(raw_path),
                "-t", str(duration_sec),
                "-vn", "-c:a", "pcm_s16le",
                str(tmp_wav),
            ],
            check=True,
        )
        wav, sr = sf.read(tmp_wav, dtype="float32", always_2d=True)
        if wav.shape[1] != 4:
            raise RuntimeError(f"Sliced WAV must have 4 channels, got {wav.shape[1]} for {out_wav.name}")
        if sr != TARGET_SR:
            g = math.gcd(sr, TARGET_SR)
            wav = resample_poly(wav.astype(np.float64), TARGET_SR // g, sr // g, axis=0).astype(np.float32)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        part_wav = out_wav.with_suffix(".partial.wav")
        sf.write(part_wav, wav, TARGET_SR, subtype="FLOAT")
        part_wav.replace(out_wav)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("realworld_b_youtube_manifest.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent / ".cache_realworld_b")
    parser.add_argument("--cookies", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--keep-sources", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.open("r", encoding="utf-8") if line.strip()]
    out_root = args.output_dir.resolve()

    if args.verify_only:
        ok = 0
        mismatches = []
        for row in rows:
            p = out_root / row["audio_path"]
            if not p.is_file():
                mismatches.append((row["clip_id"], "missing"))
                continue
            info = sf.info(p)
            if info.samplerate != 16000 or info.channels != 4:
                mismatches.append((row["clip_id"], f"format:{info.samplerate}Hz/{info.channels}ch"))
                continue
            if row.get("sha256_16k") and sha256_file(p) != row["sha256_16k"]:
                mismatches.append((row["clip_id"], "sha256_mismatch"))
                continue
            ok += 1
        print(json.dumps({"verified": ok, "total": len(rows), "mismatches": mismatches[:20]}, indent=2))
        if mismatches:
            raise SystemExit(1)
        return

    by_video: dict[str, list[dict]] = {}
    for r in rows:
        by_video.setdefault(r["youtube_id"], []).append(r)

    work_dir = args.cache_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    def handle_video(vid: str, clips: list[dict]) -> tuple[str, int, str | None]:
        pending = [c for c in clips if not (out_root / c["audio_path"]).is_file()]
        if not pending:
            return vid, 0, None
        raw_path = work_dir / f"{vid}.webm"
        try:
            download_source(pending[0]["youtube_url"], raw_path, args.cookies)
            for c in pending:
                slice_and_resample(
                    raw_path,
                    float(c["start_sec"]),
                    float(c["slice_duration_sec"]),
                    out_root / c["audio_path"],
                    work_dir,
                )
            return vid, len(pending), None
        except Exception as exc:
            return vid, 0, f"{type(exc).__name__}: {exc}"
        finally:
            if not args.keep_sources and raw_path.exists():
                raw_path.unlink()

    done_clips = 0
    errors: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(handle_video, vid, clips) for vid, clips in sorted(by_video.items())]
        for fut in as_completed(futs):
            vid, n_ok, err = fut.result()
            done_clips += n_ok
            if err:
                errors.append({"youtube_id": vid, "error": err})
                print(json.dumps({"youtube_id": vid, "status": "failed", "error": err}), flush=True)

    print(json.dumps({"processed_clips": done_clips, "failed_videos": len(errors), "total_videos": len(by_video)}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
