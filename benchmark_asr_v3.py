
import time
from pathlib import Path
from faster_whisper import WhisperModel

audio = Path(r"D:\LiveSale\test_audio.wav")

if not audio.exists():
    raise FileNotFoundError(audio)

print("Loading diagnostic ASR model...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="float32",
    cpu_threads=4,
    num_workers=1,
    local_files_only=True,
)

for language in [None, "my"]:

    print("\n" + "=" * 50)
    print("Language:", language or "AUTO")
    print("=" * 50)

    start = time.perf_counter()

    segments, info = model.transcribe(
        str(audio),
        language=language,
        task="transcribe",
        beam_size=5,
        temperature=[0.0, 0.2, 0.4],
        vad_filter=False,
        condition_on_previous_text=False,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
    )

    print("Detected language:", info.language)
    print("Language probability:", info.language_probability)

    for seg in segments:
        print(f"[{seg.start:.2f}-{seg.end:.2f}] {seg.text}")
        print("Average log probability:", seg.avg_logprob)
        print("Compression ratio:", seg.compression_ratio)
        print("No speech probability:", seg.no_speech_prob)

    print("Elapsed:", round(time.perf_counter() - start, 2))
