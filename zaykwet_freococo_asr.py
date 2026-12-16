
import os
import re
import sys
import time
import tempfile
import subprocess
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "freococo-myanmar"


def parse_output(stdout, stderr, filename):
    transcripts = []

    for output in (stdout, stderr):
        for line in output.splitlines():
            line = line.strip()

            if line.lower().startswith("[skip]"):
                continue

            patterns = [
                rf"^\[{re.escape(filename)}\]\s*(.+)$",
                rf"^{re.escape(filename)}\s+(.+)$",
            ]

            for pattern in patterns:
                match = re.match(pattern, line)

                if match:
                    text = match.group(1).strip()

                    if text:
                        transcripts.append(text)

                    break

    # Prefer one transcript instead of combining
    # duplicate stdout and stderr output.
    if transcripts:
        return max(transcripts, key=len)

    return ""


def transcribe_chunk(audio_path):
    audio_path = Path(audio_path).resolve()

    process = subprocess.run(
        [
            sys.executable,
            "transcribe.py",
            str(audio_path),
            "--device",
            "cpu",
        ],
        cwd=str(MODEL_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
        },
    )

    if process.returncode != 0:
        raise RuntimeError(process.stderr)

    return parse_output(
        process.stdout,
        process.stderr,
        audio_path.name,
    )


def transcribe_long_audio(
    audio_path,
    chunk_seconds=12,
    overlap_seconds=2,
    progress_callback=None,
):
    if not 0 <= overlap_seconds < chunk_seconds:
        raise ValueError("Invalid chunk overlap")

    audio, sr = sf.read(
        audio_path,
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        raise ValueError("Expected 16000 Hz audio")

    duration = len(audio) / sr

    if duration == 0:
        raise ValueError("Empty audio")

    chunk_size = int(chunk_seconds * sr)
    hop_size = int(
        (chunk_seconds - overlap_seconds) * sr
    )

    starts = []
    start = 0

    while start < len(audio):
        starts.append(start)

        if start + chunk_size >= len(audio):
            break

        start += hop_size

    segments = []
    timer = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        for index, start in enumerate(starts):
            end = min(
                start + chunk_size,
                len(audio)
            )

            chunk = audio[start:end]

            chunk_path = tmp / (
                f"chunk_{index:04d}.wav"
            )

            sf.write(
                chunk_path,
                chunk,
                sr,
                subtype="PCM_16"
            )

            chunk_timer = time.perf_counter()

            text = transcribe_chunk(chunk_path)

            elapsed = (
                time.perf_counter() - chunk_timer
            )

            segment = {
                "index": index,
                "start_sec": start / sr,
                "end_sec": end / sr,
                "text": text,
                "processing_seconds": elapsed,
                "status": "ok" if text else "empty",
            }

            segments.append(segment)

            print(
                f"[{index + 1}/{len(starts)}] "
                f"{start / sr:.2f}s - "
                f"{end / sr:.2f}s: {text}",
                flush=True,
            )

            if progress_callback:
                progress_callback(
                    index + 1,
                    len(starts),
                    segment
                )

    processing = time.perf_counter() - timer

    return {
        "model": "freococo/myanmar_asr",
        "duration": duration,
        "processing_seconds": processing,
        "rtf": processing / duration,
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,
        "segments": segments,
        "transcript": "\n".join(
            s["text"] for s in segments
            if s["text"]
        ),
    }
