from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Optional

from faster_whisper import WhisperModel


def format_srt_timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h = ms // 3_600_000
    ms %= 3_600_000
    m = ms // 60_000
    ms %= 60_000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments, srt_path: Path) -> int:
    lines = []
    idx = 0
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        idx += 1
        start = format_srt_timestamp(seg.start)
        end = format_srt_timestamp(seg.end)
        lines.append(str(idx))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return idx


def get_duration_ffprobe(media_path: Path) -> Optional[float]:
    """
    Try to get media duration via ffprobe (if installed).
    Returns seconds or None if ffprobe not available.
    """
    try:
        # ffprobe -v error -show_entries format=duration -of json input
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        dur = float(data["format"]["duration"])
        if dur > 0:
            return dur
    except Exception:
        return None
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fw-srt",
        description="Transcribe audio/video to .srt using faster-whisper (with progress bar).",
    )
    p.add_argument("input", help="Input media file path (audio or video).")
    p.add_argument("-o", "--output", help="Output .srt path. Default: <input>.srt")
    p.add_argument("-m", "--model", default="medium", help="Model name: tiny/base/small/medium/large-v3")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Device to use.")
    p.add_argument(
        "--compute-type",
        default="float16",
        help='e.g. float16, int8, int8_float16 (GPU), int8 (CPU)',
    )
    p.add_argument("--language", default="zh", help="Language code (zh/en) or 'auto' for auto-detect.")
    p.add_argument("--vad", action="store_true", default=True, help="Enable VAD filter (recommended).")
    p.add_argument("--no-vad", action="store_true", help="Enable VAD filter (recommended).")
    p.add_argument("--beam-size", type=int, default=5, help="Beam size for decoding.")
    p.add_argument("--best-of", type=int, default=5, help="Best-of for decoding.")
    p.add_argument("--initial-prompt", default=None, help="Optional initial prompt to guide transcription.")
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar.",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    out_path = Path(args.output) if args.output else in_path.with_suffix(".srt")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    language = None if args.language.lower() == "auto" else args.language

    # Try to get duration (for a meaningful progress bar)
    duration = get_duration_ffprobe(in_path)

    # Lazy import tqdm only when needed
    pbar = None
    if not args.no_progress:
        try:
            from tqdm import tqdm  # type: ignore
            pbar = tqdm(
                total=duration,  # can be None
                unit="sec",
                dynamic_ncols=True,
                desc="Transcribing",
            )
        except Exception:
            pbar = None  # fallback silently if tqdm missing

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    segments, info = model.transcribe(
        str(in_path),
        language=language,
        vad_filter=args.vad,
        beam_size=args.beam_size,
        best_of=args.best_of,
        initial_prompt=args.initial_prompt,
    )

    # Stream segments and update progress based on seg.end (audio timeline)
    seg_list = []
    last_end = 0.0
    try:
        for seg in segments:
            seg_list.append(seg)
            # Update progress bar: advance by delta end time
            if pbar is not None:
                end_t = float(seg.end)
                delta = max(0.0, end_t - last_end)
                last_end = end_t
                # If duration unknown, tqdm(total=None) will still show elapsed and iterations
                pbar.update(delta)
    finally:
        if pbar is not None:
            # If we know duration, ensure bar completes neatly
            if duration is not None and last_end < duration:
                pbar.update(max(0.0, duration - last_end))
            pbar.close()

    count = write_srt(seg_list, out_path)

    lang = getattr(info, "language", None)
    prob = getattr(info, "language_probability", None)
    if lang is not None and prob is not None:
        print(f"Detected language: {lang} (p={prob:.2f})")
    print(f"Segments written: {count}")
    print(f"Saved: {out_path.resolve()}")

    # Friendly note if duration missing
    if duration is None and not args.no_progress:
        print("Note: ffprobe not found (or duration unavailable), progress bar is approximate. Install FFmpeg to improve this.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
