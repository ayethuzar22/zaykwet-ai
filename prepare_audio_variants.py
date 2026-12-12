
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "test_audio.wav"
OUTPUT = BASE / "audio_variants"

OUTPUT.mkdir(exist_ok=True)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

PROFILES = {
    "original": "anull",

    "speech_filter":
        "highpass=f=80,lowpass=f=7500",

    "denoise":
        "highpass=f=80,afftdn=nf=-25",

    "normalized":
        "highpass=f=80,dynaudnorm",

    "slow_90":
        "atempo=0.90",

    "slow_85":
        "atempo=0.85",

    "clean_slow_90":
        "highpass=f=80,"
        "lowpass=f=7500,"
        "afftdn=nf=-25,"
        "dynaudnorm,"
        "atempo=0.90",

    "clean_slow_85":
        "highpass=f=80,"
        "lowpass=f=7500,"
        "afftdn=nf=-25,"
        "dynaudnorm,"
        "atempo=0.85"
}

for name, audio_filter in PROFILES.items():

    destination = OUTPUT / f"{name}.wav"

    command = [
        "ffmpeg",
        "-y",
        "-i", str(SOURCE),
        "-af", audio_filter,
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(destination)
    ]

    print("\nProcessing:", name)

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode == 0:
        print("Saved:", destination)
    else:
        print("Error:", result.stderr)

print("\nAudio preparation completed.")
