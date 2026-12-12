
import os
import gc
import time
import subprocess
import tempfile
import tkinter as tk

from pathlib import Path
from tkinter import filedialog
from faster_whisper import WhisperModel

os.environ["OMP_NUM_THREADS"] = "4"

root = tk.Tk()
root.withdraw()

video = filedialog.askopenfilename(
    title="Select Myanmar Live Sale Video",
    filetypes=[
        ("Media", "*.mp4 *.mov *.mkv *.wav *.mp3"),
        ("All files", "*.*"),
    ],
)

root.destroy()

if not video:
    raise SystemExit("No video selected.")

results = []

with tempfile.TemporaryDirectory() as temp_dir:

    audio_path = Path(temp_dir) / "audio.wav"

    print("\nExtracting audio...")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-i", video,
            "-map", "0:a:0",
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(audio_path),
        ],
        check=True,
    )

    for model_name in ["base", "small"]:

        print("\n" + "=" * 45)
        print(f"Testing model: {model_name}")
        print("=" * 45)

        start = time.perf_counter()

        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            num_workers=1,
        )

        load_time = time.perf_counter() - start

        print(f"Model loading: {load_time:.2f}s")

        # Run twice to measure warm-model performance.
        for run in range(1, 3):

            start = time.perf_counter()

            segments, info = model.transcribe(
                str(audio_path),
                language="my",
                task="transcribe",
                beam_size=3,
                temperature=0.0,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 500,
                },
                condition_on_previous_text=False,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6,
                word_timestamps=False,
            )

            texts = []

            print(f"\nRun {run}:")

            for segment in segments:

                text = segment.text.strip()
                texts.append(text)

                print(
                    f"[{segment.start:.2f} - "
                    f"{segment.end:.2f}] "
                    f"{text}"
                )

            elapsed = time.perf_counter() - start

            transcript = " ".join(texts)

            burmese_chars = sum(
                "\u1000" <= char <= "\u109f"
                for char in transcript
            )

            rtf = (
                elapsed / info.duration
                if info.duration > 0 else 0
            )

            result = {
                "model": model_name,
                "run": run,
                "load": round(load_time, 2),
                "asr": round(elapsed, 2),
                "rtf": round(rtf, 3),
                "burmese_chars": burmese_chars,
                "text": transcript,
            }

            results.append(result)

            print(f"ASR time: {elapsed:.2f}s")
            print(f"RTF: {rtf:.3f}")
            print(f"Myanmar characters: {burmese_chars}")

        # Avoid keeping both models in memory.
        del model
        gc.collect()

print("\n========== FINAL RESULTS ==========")

for result in results:

    print(
        f"{result['model']} | "
        f"Run {result['run']} | "
        f"ASR: {result['asr']}s | "
        f"RTF: {result['rtf']} | "
        f"Myanmar chars: {result['burmese_chars']}"
    )

    print(result["text"])
    print("-" * 45)
