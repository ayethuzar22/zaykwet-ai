
import os
import time
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "whisper-myanmar-small"

PROMPT = (
    "မြန်မာဘာသာဖြင့် အွန်လိုင်းဈေးရောင်းခြင်း။ "
    "ပစ္စည်း၊ အရောင်၊ အရွယ်အစား၊ ဈေးနှုန်း၊ "
    "ကျပ်၊ ထောင်၊ သောင်း၊ တစ်ခု၊ နှစ်ခု၊ "
    "ယူမယ်၊ မှာယူမယ်၊ ပစ္စည်းကုဒ်၊ "
    "အင်္ကျီ၊ ဘောင်းဘီ၊ အိတ်၊ ဖိနပ်။"
)


def normalize_text(text):

    text = unicodedata.normalize("NFC", text)

    # Remove invalid replacement characters.
    text = text.replace("\ufffd", "")

    return " ".join(text.split())


def transcribe_test(
    model,
    name,
    audio_path,
    beam_size,
    prompt=None,
):

    print("\n" + "=" * 60)
    print("TEST:", name)
    print("Audio:", audio_path.name)
    print("Beam size:", beam_size)
    print("=" * 60)

    start = time.perf_counter()

    segments, info = model.transcribe(
        str(audio_path),
        language="my",
        task="transcribe",
        beam_size=beam_size,
        temperature=0.0,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 300,
        },
        condition_on_previous_text=False,
        initial_prompt=prompt,
        word_timestamps=False,
    )

    lines = []

    for segment in segments:

        text = normalize_text(segment.text)

        if not text:
            continue

        line = (
            f"[{segment.start:.2f}s - "
            f"{segment.end:.2f}s] {text}"
        )

        print(line)

        lines.append(line)

        print(
            f"  Avg log probability: "
            f"{segment.avg_logprob:.3f}"
        )

    elapsed = time.perf_counter() - start

    print(f"\nInference time: {elapsed:.2f}s")

    if info.duration > 0:
        print(
            f"RTF: {elapsed / info.duration:.3f}"
        )

    return (
        f"\nTEST: {name}\n"
        f"Time: {elapsed:.2f}s\n"
        + "\n".join(lines)
    )


def main():

    original_audio = BASE_DIR / "test_audio.wav"
    clean_audio = BASE_DIR / "test_audio_clean.wav"

    for path in [original_audio, clean_audio]:

        if not path.exists():
            raise FileNotFoundError(path)

    print("Loading local Myanmar ASR model...")

    start = time.perf_counter()

    model = WhisperModel(
        str(MODEL_PATH),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
        local_files_only=True,
    )

    print(
        f"Model loaded in "
        f"{time.perf_counter() - start:.2f}s"
    )

    results = []

    # Test A: Original audio.
    results.append(
        transcribe_test(
            model,
            "A - Original audio",
            original_audio,
            beam_size=3,
        )
    )

    # Test B: Noise-reduced audio.
    results.append(
        transcribe_test(
            model,
            "B - Clean audio",
            clean_audio,
            beam_size=3,
        )
    )

    # Test C: Larger beam search.
    results.append(
        transcribe_test(
            model,
            "C - Clean audio + Beam 5",
            clean_audio,
            beam_size=5,
        )
    )

    # Test D: Live sale domain prompt.
    results.append(
        transcribe_test(
            model,
            "D - Clean audio + Beam 5 + Prompt",
            clean_audio,
            beam_size=5,
            prompt=PROMPT,
        )
    )

    output_path = (
        BASE_DIR / "advanced_asr_results.txt"
    )

    output_path.write_text(
        "\n".join(results),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
