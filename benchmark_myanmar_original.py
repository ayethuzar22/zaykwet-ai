
import os
import time
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import soundfile as sf
import numpy as np

from transformers import (
    WhisperForConditionalGeneration,
    WhisperFeatureExtractor,
    AutoTokenizer,
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "myanmar-small-source"
)

AUDIO_PATH = BASE_DIR / "test_audio.wav"

OUTPUT_PATH = BASE_DIR / "original_model_results.txt"

torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def main():

    print("=" * 60)
    print("ZayKwet AI - Original Myanmar Model")
    print("=" * 60)

    print("Device: CPU")
    print("Precision: FP32")
    print("Model:", MODEL_PATH)

    if not AUDIO_PATH.exists():
        raise FileNotFoundError(AUDIO_PATH)

    audio, sr = sf.read(
        str(AUDIO_PATH),
        dtype="float32",
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        raise ValueError(
            "Audio must be 16000 Hz"
        )

    duration = len(audio) / sr

    print(f"Audio duration: {duration:.2f}s")

    load_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    extractor = (
        WhisperFeatureExtractor.from_pretrained(
            str(MODEL_PATH),
            local_files_only=True,
        )
    )

    model = (
        WhisperForConditionalGeneration
        .from_pretrained(
            str(MODEL_PATH),
            dtype=torch.float32,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
    )

    model.to("cpu")
    model.eval()

    load_time = (
        time.perf_counter() - load_start
    )

    print(f"Model loaded in {load_time:.2f}s")

    print("\nPreparing audio...")

    inputs = extractor(
        np.asarray(audio, dtype=np.float32),
        sampling_rate=sr,
        return_tensors="pt",
        return_attention_mask=True,
    )

    print("Transcribing...")
    print("Please wait...")

    start = time.perf_counter()

    with torch.inference_mode():

        generated_ids = model.generate(
            input_features=inputs.input_features,
            attention_mask=inputs.attention_mask,
            language="my",
            task="transcribe",
            num_beams=3,
            do_sample=False,
            max_new_tokens=440,
            return_timestamps=False,
        )

    text = tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    text = unicodedata.normalize(
        "NFC", text
    ).strip()

    elapsed = time.perf_counter() - start

    report = "\n".join([
        "Original Myanmar Whisper FP32",
        f"Audio duration: {duration:.2f}s",
        f"Load time: {load_time:.2f}s",
        f"Inference time: {elapsed:.2f}s",
        f"RTF: {elapsed / duration:.3f}",
        "",
        "TRANSCRIPT:",
        text,
    ])

    print("\n" + "=" * 60)
    print(report)
    print("=" * 60)

    OUTPUT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
