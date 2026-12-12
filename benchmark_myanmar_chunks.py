
import os
import time
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import soundfile as sf
import numpy as np

from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "whisper-myanmar-small"

AUDIO_PATH = BASE_DIR / "test_audio_clean.wav"

OUTPUT_PATH = BASE_DIR / "chunk_asr_results.txt"

CHUNK_SECONDS = 10
OVERLAP_SECONDS = 2
CPU_THREADS = 4


def normalize_text(text):

    return unicodedata.normalize(
        "NFC", text
    ).strip()


def main():

    if not AUDIO_PATH.exists():
        raise FileNotFoundError(AUDIO_PATH)

    audio, sample_rate = sf.read(
        str(AUDIO_PATH),
        dtype="float32",
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sample_rate != 16000:
        raise ValueError(
            "Audio must be 16000 Hz"
        )

    audio = np.ascontiguousarray(
        audio,
        dtype=np.float32,
    )

    duration = len(audio) / sample_rate

    print("=" * 60)
    print("ZayKwet AI - Chunk ASR Benchmark")
    print("=" * 60)

    print(f"Audio duration: {duration:.2f}s")
    print("Chunk size:", CHUNK_SECONDS)
    print("Overlap:", OVERLAP_SECONDS)

    load_start = time.perf_counter()

    model = WhisperModel(
        str(MODEL_PATH),
        device="cpu",
        compute_type="int8",
        cpu_threads=CPU_THREADS,
        num_workers=1,
        local_files_only=True,
    )

    print(
        f"Model loaded in "
        f"{time.perf_counter() - load_start:.2f}s"
    )

    chunk_size = CHUNK_SECONDS * sample_rate

    step_size = (
        CHUNK_SECONDS - OVERLAP_SECONDS
    ) * sample_rate

    start_time = time.perf_counter()

    results = []

    chunk_number = 0

    for start in range(0, len(audio), step_size):

        end = min(
            start + chunk_size,
            len(audio),
        )

        chunk = audio[start:end]

        if len(chunk) < sample_rate:
            break

        chunk_number += 1

        offset = start / sample_rate

        print("\n" + "-" * 60)

        print(
            f"CHUNK {chunk_number}: "
            f"{offset:.2f}s - "
            f"{end / sample_rate:.2f}s"
        )

        chunk_start = time.perf_counter()

        segments, info = model.transcribe(
            chunk,
            language="my",
            task="transcribe",
            beam_size=3,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            word_timestamps=False,
        )

        for segment in segments:

            text = normalize_text(segment.text)

            if not text:
                continue

            actual_start = (
                offset + segment.start
            )

            actual_end = (
                offset + segment.end
            )

            line = (
                f"[{actual_start:.2f}s - "
                f"{actual_end:.2f}s] {text}"
            )

            print(line)

            print(
                "Avg log probability:",
                round(segment.avg_logprob, 3),
            )

            results.append(line)

        print(
            f"Chunk processing time: "
            f"{time.perf_counter() - chunk_start:.2f}s"
        )

        if end >= len(audio):
            break

    elapsed = time.perf_counter() - start_time

    report = "\n".join([
        "ZayKwet AI - Chunk ASR Results",
        "",
        f"Audio duration: {duration:.2f}s",
        f"Total chunks: {chunk_number}",
        f"Inference time: {elapsed:.2f}s",
        f"RTF: {elapsed / duration:.3f}",
        "",
        *results,
    ])

    OUTPUT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    print(report)

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
