
import time
import tkinter as tk
from tkinter import filedialog
from faster_whisper import WhisperModel

root = tk.Tk()
root.withdraw()

video = filedialog.askopenfilename(
    title="Select Live Sale Video",
    filetypes=[
        ("Media files", "*.mp4 *.mkv *.mov *.wav *.mp3"),
        ("All files", "*.*"),
    ],
)

root.destroy()

if not video:
    raise SystemExit("No video selected.")

print("\nLoading Whisper model...")

start = time.perf_counter()

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8",
    cpu_threads=4,
    num_workers=1,
)

load_time = time.perf_counter() - start

print(f"Model loading: {load_time:.2f} seconds")
print("\nTranscribing Myanmar speech...\n")

start = time.perf_counter()

segments, info = model.transcribe(
    video,
    language="my",
    beam_size=1,
    best_of=1,
    temperature=0.0,
    vad_filter=True,
    condition_on_previous_text=False,
    word_timestamps=False,
)

for segment in segments:
    print(
        f"[{segment.start:.2f}s - "
        f"{segment.end:.2f}s] "
        f"{segment.text}"
    )

elapsed = time.perf_counter() - start

print("\n========== BENCHMARK ==========")
print(f"Video duration: {info.duration:.2f}s")
print(f"Model loading: {load_time:.2f}s")
print(f"Transcription: {elapsed:.2f}s")
print(f"Total AI time: {load_time + elapsed:.2f}s")

if info.duration > 0:
    print(f"Real-time factor: {elapsed / info.duration:.3f}")

print("================================")
