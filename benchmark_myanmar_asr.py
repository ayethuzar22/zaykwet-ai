
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "whisper-myanmar-small"
AUDIO_PATH = BASE_DIR / "test_audio.wav"
OUTPUT_PATH = BASE_DIR / "myanmar_transcript.txt"

CPU_THREADS = 4
BEAM_SIZE = 3


def main():

    print("=" * 60)
    print("ZayKwet AI - Local Myanmar ASR Benchmark")
    print("=" * 60)

    if not (MODEL_PATH / "model.bin").exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not AUDIO_PATH.exists():
        raise FileNotFoundError(
            f"Audio not found: {AUDIO_PATH}"
        )

    print("Model:", MODEL_PATH)
    print("Audio:", AUDIO_PATH)
    print("Device: CPU")
    print("Compute type: INT8")
    print("CPU threads:", CPU_THREADS)
    print("Language: Myanmar")
    print("Offline mode: Enabled")

    print("\nLoading model...")

    load_start = time.perf_counter()

    model = WhisperModel(
        str(MODEL_PATH),
        device="cpu",
        compute_type="int8",
        cpu_threads=CPU_THREADS,
        num_workers=1,
        local_files_only=True,
    )

    load_time = time.perf_counter() - load_start

    print(f"Model loaded in {load_time:.2f} seconds")

    print("\nTranscribing audio...")
    print("-" * 60)

    start_time = time.perf_counter()

    segments, info = model.transcribe(
        str(AUDIO_PATH),
        language="my",
        task="transcribe",
        beam_size=BEAM_SIZE,
        temperature=0.0,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=False,
    )

    transcript = []
    timestamped_lines = []

    for segment in segments:

        text = segment.text.strip()

        if not text:
            continue

        line = (
            f"[{segment.start:.2f}s - "
            f"{segment.end:.2f}s] {text}"
        )

        print(line)

        transcript.append(text)
        timestamped_lines.append(line)

    inference_time = time.perf_counter() - start_time

    full_text = "\n".join(transcript)

    audio_duration = info.duration

    rtf = (
        inference_time / audio_duration
        if audio_duration > 0 else 0
    )

    report = "\n".join([
        "ZayKwet AI - Myanmar ASR Benchmark",
        "",
        f"Model: {MODEL_PATH.name}",
        f"Language: {info.language}",
        f"Audio duration: {audio_duration:.2f}s",
        f"Model load time: {load_time:.2f}s",
        f"Inference time: {inference_time:.2f}s",
        f"Total time: {load_time + inference_time:.2f}s",
        f"Real-time factor: {rtf:.3f}",
        "",
        "Timestamped transcript:",
        *timestamped_lines,
        "",
        "Full transcript:",
        full_text,
    ])

    OUTPUT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print(f"Language: {info.language}")
    print(f"Audio duration: {audio_duration:.2f}s")
    print(f"Model load time: {load_time:.2f}s")
    print(f"Inference time: {inference_time:.2f}s")
    print(f"Total time: {load_time + inference_time:.2f}s")
    print(f"Real-time factor: {rtf:.3f}")

    print("\nFULL TRANSCRIPT:")
    print(full_text or "[No speech recognized]")

    print("\nSaved transcript:", OUTPUT_PATH)
    print("BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
