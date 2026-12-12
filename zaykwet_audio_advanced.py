
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import noisereduce as nr
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import signal
from silero_vad import (
    load_silero_vad,
    get_speech_timestamps
)

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "test_audio.wav"

OUTPUT = BASE / "advanced_audio"

OUTPUT.mkdir(exist_ok=True)

SAMPLE_RATE = 16000

torch.set_num_threads(4)



def json_converter(obj):

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, Path):
        return str(obj)

    raise TypeError(
        f"Unsupported JSON type: {type(obj).__name__}"
    )


# ======================================
# AUDIO LOADING
# ======================================


def load_audio(path):

    path = Path(path)

    if not path.is_absolute():
        path = BASE / path

    path = path.resolve()

    print("Loading audio:", path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Audio file does not exist: {path}\n"
            "Run zaykwet_audio_advanced.py first."
        )

    if path.stat().st_size == 0:

        raise ValueError(
            f"Audio file is empty: {path}"
        )

    audio, sr = sf.read(
        str(path),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if len(audio) == 0:
        raise ValueError("Empty audio signal")

    if sr != 16000:

        raise ValueError(
            f"Expected 16000 Hz, received {sr} Hz"
        )

    print("Sample rate:", sr)

    print(
        "Audio duration:",
        round(len(audio) / sr, 3),
        "seconds"
    )

    return audio, sr



# ======================================
# AUDIO QUALITY ANALYSIS
# ======================================


def analyze_audio(audio, sr):

    audio = np.asarray(audio, dtype=np.float64)
    sr = int(sr)

    if audio.size == 0:
        raise ValueError("Audio is empty")

    if sr <= 0:
        raise ValueError("Invalid sample rate")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or Inf values")

    rms = float(np.sqrt(np.mean(audio ** 2)))

    peak = float(np.max(np.abs(audio)))

    rms_dbfs = float(
        20 * np.log10(max(rms, 1e-10))
    )

    peak_dbfs = float(
        20 * np.log10(max(peak, 1e-10))
    )

    clipping_percent = float(
        np.mean(np.abs(audio) >= 0.999) * 100
    )

    dc_offset = float(np.mean(audio))

    return {
        "duration_seconds": round(
            float(len(audio) / sr), 3
        ),

        "sample_rate": int(sr),

        "rms_dbfs": round(rms_dbfs, 2),

        "peak_dbfs": round(peak_dbfs, 2),

        "clipping_percent": round(
            clipping_percent, 4
        ),

        "dc_offset": round(dc_offset, 6)
    }



# ======================================
# DIGITAL SIGNAL PROCESSING
# ======================================

def remove_dc_offset(audio):

    return audio - np.mean(audio)


def bandpass_filter(
    audio,
    sr,
    low=70,
    high=7500
):

    sos = signal.butter(
        4,
        [low, high],
        btype="bandpass",
        fs=sr,
        output="sos"
    )

    return signal.sosfiltfilt(
        sos,
        audio
    ).astype(np.float32)


def reduce_noise(
    audio,
    sr,
    strength=0.35
):

    cleaned = nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=False,
        prop_decrease=strength,
        n_fft=512,
        hop_length=128
    )

    return np.asarray(
        cleaned,
        dtype=np.float32
    )


def normalize_peak(
    audio,
    target_db=-3.0
):

    peak = np.max(np.abs(audio))

    if peak < 1e-8:
        return audio

    target = 10 ** (target_db / 20)

    # Avoid excessive amplification.
    gain = min(target / peak, 4.0)

    normalized = audio * gain

    return np.clip(
        normalized,
        -1.0,
        1.0
    ).astype(np.float32)


def save_audio(path, audio, sr):

    sf.write(
        str(path),
        audio,
        sr,
        subtype="PCM_16"
    )

    print("Saved:", path)


# ======================================
# VOICE ACTIVITY DETECTION
# ======================================

def detect_speech(audio, sr):

    model = load_silero_vad()

    timestamps = get_speech_timestamps(
        torch.from_numpy(
            audio.astype(np.float32)
        ),
        model,
        sampling_rate=sr,
        threshold=0.35,
        min_speech_duration_ms=250,
        min_silence_duration_ms=350,
        speech_pad_ms=400,
        max_speech_duration_s=15,
        return_seconds=False
    )

    segments = []

    for item in timestamps:

        start = max(
            0,
            int(item["start"])
        )

        end = min(
            len(audio),
            int(item["end"])
        )

        if end > start:

            segments.append({
                "start_sample": start,
                "end_sample": end,

                "start":
                    round(start / sr, 3),

                "end":
                    round(end / sr, 3),

                "duration":
                    round((end-start) / sr, 3)
            })

    return segments


# ======================================
# AUDIO VISUALIZATION
# ======================================

def plot_audio(
    audio,
    sr,
    name,
    segments=None
):

    time_axis = (
        np.arange(len(audio)) / sr
    )

    plt.figure(figsize=(14, 4))

    plt.plot(
        time_axis,
        audio,
        linewidth=0.6
    )

    if segments:

        for segment in segments:

            plt.axvspan(
                segment["start"],
                segment["end"],
                alpha=0.15
            )

    plt.title(f"Waveform - {name}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{name}_waveform.png",
        dpi=150
    )

    plt.close()

    frequencies, times, power = (
        signal.spectrogram(
            audio,
            fs=sr,
            nperseg=512,
            noverlap=384
        )
    )

    power_db = 10 * np.log10(
        power + 1e-12
    )

    plt.figure(figsize=(14, 5))

    plt.pcolormesh(
        times,
        frequencies,
        power_db,
        shading="auto"
    )

    plt.ylim(0, 8000)
    plt.colorbar(label="Power (dB)")
    plt.title(f"Spectrogram - {name}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{name}_spectrogram.png",
        dpi=150
    )

    plt.close()


# ======================================
# MAIN PROCESSING
# ======================================


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define report path before using it.
    report_path = OUTPUT / "audio_quality_report.json"

    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Source audio not found: {SOURCE}"
        )

    audio, sr = load_audio(SOURCE)

    print("=" * 60)
    print("ZayKwet Advanced Audio Processing")
    print("=" * 60)

    # ==================================
    # 1. ORIGINAL AUDIO QUALITY
    # ==================================

    original_quality = analyze_audio(audio, sr)

    print("\nOriginal quality:")

    print(json.dumps(
        original_quality,
        indent=2,
        default=json_converter
    ))

    # Save original audio immediately.
    original_path = OUTPUT / "original.wav"

    save_audio(
        original_path,
        audio,
        sr
    )

    # ==================================
    # 2. AUDIO PREPROCESSING
    # ==================================

    print("\nRemoving DC offset...")

    dc_removed = remove_dc_offset(audio)

    print("Applying bandpass filter...")

    filtered = bandpass_filter(
        dc_removed,
        sr
    )

    print("Applying mild noise reduction...")

    mild = normalize_peak(
        reduce_noise(
            filtered,
            sr,
            strength=0.25
        )
    )

    print("Applying moderate noise reduction...")

    moderate = normalize_peak(
        reduce_noise(
            filtered,
            sr,
            strength=0.50
        )
    )

    profiles = {
        "original": audio,
        "filtered": filtered,
        "mild_enhanced": mild,
        "moderate_enhanced": moderate
    }

    # ==================================
    # 3. SAVE PROCESSED AUDIO
    # ==================================

    report = {
        "source": str(SOURCE),
        "profiles": {},
        "speech_segments": [],
        "errors": []
    }

    for name, processed in profiles.items():

        print("\nProfile:", name)

        quality = analyze_audio(
            processed,
            sr
        )

        report["profiles"][name] = quality

        print(json.dumps(
            quality,
            indent=2,
            default=json_converter
        ))

        destination = OUTPUT / f"{name}.wav"

        save_audio(
            destination,
            processed,
            sr
        )

        if not destination.is_file():
            raise RuntimeError(
                f"Failed to create: {destination}"
            )

        print(
            "File size:",
            destination.stat().st_size,
            "bytes"
        )

    # ==================================
    # 4. SILERO VAD
    # ==================================

    print("\nDetecting speech segments...")

    try:

        segments = detect_speech(
            audio,
            sr
        )

    except Exception as error:

        print("VAD error:", error)

        report["errors"].append({
            "stage": "vad",
            "error": str(error)
        })

        # Preserve audio even if VAD fails.
        segments = []

    report["speech_segments"] = segments

    print("Speech segments:", len(segments))

    # ==================================
    # 5. VISUALIZATION AND SEGMENTATION
    # ==================================

    for name, processed in profiles.items():

        print("\nGenerating analysis:", name)

        try:

            plot_audio(
                processed,
                sr,
                name,
                segments
            )

        except Exception as error:

            print("Plot error:", error)

            report["errors"].append({
                "stage": "visualization",
                "profile": name,
                "error": str(error)
            })

        folder = OUTPUT / name

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        for index, segment in enumerate(
            segments,
            start=1
        ):

            start = max(
                0,
                int(segment["start_sample"])
            )

            end = min(
                len(processed),
                int(segment["end_sample"])
            )

            if end <= start:
                continue

            chunk = processed[start:end]

            filename = (
                f"speech_{index:03d}_"
                f"{start / sr:.2f}_"
                f"{end / sr:.2f}.wav"
            )

            save_audio(
                folder / filename,
                chunk,
                sr
            )

    # ==================================
    # 6. SAVE FINAL JSON REPORT
    # ==================================

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=json_converter
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)

    for segment in segments:
        print(segment)

    print("\nGenerated audio files:")

    for path in sorted(OUTPUT.glob("*.wav")):

        print(
            path.name,
            "|",
            path.stat().st_size,
            "bytes"
        )

    print("\nReport saved:", report_path)

    if report["errors"]:
        print("Completed with warnings.")
    else:
        print("AUDIO PROCESSING COMPLETED")


if __name__ == "__main__":
    main()



if __name__ == "__main__":
    main()
