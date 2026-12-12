
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "test_audio.wav"
OUTPUT = BASE / "nara_price_audio"

OUTPUT.mkdir(exist_ok=True)

profiles = {
    "original": "anull",

    "speech_band":
        "highpass=f=70,lowpass=f=7500",

    "slow_90":
        "atempo=0.90",

    "slow_80":
        "atempo=0.80",

    "slow_70":
        "atempo=0.70",

    "compressed_slow":
        "highpass=f=70,"
        "acompressor=threshold=0.0631:"
        "ratio=2:attack=10:release=150,"
        "atempo=0.85"
}

# Diagnostic intervals, not verified price timestamps.
intervals = [
    (0.0, 3.0),
    (0.0, 5.0),
    (0.5, 3.5),
    (1.0, 4.0)
]

for start, end in intervals:

    for name, audio_filter in profiles.items():

        output = OUTPUT / (
            f"{start}_{end}_{name}.wav"
        )

        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", str(start),
            "-i", str(SOURCE),
            "-t", str(end - start),
            "-af", audio_filter,
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(output)
        ]

        # Trim before applying speed changes so
        # each profile uses the same source interval.
        command = [
            "ffmpeg", "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(SOURCE),
            "-af",
            f"atrim=start={start}:end={end},"
            f"asetpts=PTS-STARTPTS,"
            f"{audio_filter}",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(output)
        ]

        subprocess.run(command, check=True)

        print("Created:", output.name)

print("Completed:", OUTPUT)
