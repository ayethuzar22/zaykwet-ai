
import json
import time
import math
from pathlib import Path

import numpy as np
import torch
import soundfile as sf

from transformers import (
    AutoProcessor,
    AutoModelForCTC
)

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript

BASE = Path(__file__).resolve().parent

MODEL_ID = "myandev/Meta-MMS-300M-ASR"

CACHE_DIR = BASE / "models" / "hf_cache"

OUTPUT = BASE / "ctc_beam_results.json"

# Evaluation only.
EXPECTED_PRICE = 35000

BEAM_WIDTH = 20
TOP_TOKENS = 12
NEG_INF = float("-inf")

torch.set_num_threads(4)


def logadd(a, b):

    return float(np.logaddexp(a, b))


def ctc_prefix_beam_search(
    log_probs,
    blank_id,
    beam_width=20,
    top_tokens=12
):

    # prefix -> (blank score, nonblank score)
    beams = {
        (): (0.0, NEG_INF)
    }

    for frame in log_probs:

        k = min(top_tokens, len(frame))

        token_ids = set(
            np.argsort(frame)[-k:].tolist()
        )

        token_ids.add(blank_id)

        next_beams = {}

        def update(prefix, pb=NEG_INF, pnb=NEG_INF):

            old_pb, old_pnb = next_beams.get(
                prefix,
                (NEG_INF, NEG_INF)
            )

            next_beams[prefix] = (
                logadd(old_pb, pb),
                logadd(old_pnb, pnb)
            )

        for prefix, (pb, pnb) in beams.items():

            total = logadd(pb, pnb)

            for token in token_ids:

                token = int(token)

                score = float(frame[token])

                if token == blank_id:

                    update(
                        prefix,
                        pb=total + score
                    )

                    continue

                last = prefix[-1] if prefix else None

                if token == last:

                    update(
                        prefix,
                        pnb=pnb + score
                    )

                    update(
                        prefix + (token,),
                        pnb=pb + score
                    )

                else:

                    update(
                        prefix + (token,),
                        pnb=total + score
                    )

        ranked = sorted(
            next_beams.items(),
            key=lambda item: logadd(
                item[1][0],
                item[1][1]
            ),
            reverse=True
        )

        beams = dict(ranked[:beam_width])

    return sorted(
        [
            {
                "tokens": list(prefix),
                "score": logadd(pb, pnb)
            }
            for prefix, (pb, pnb) in beams.items()
        ],
        key=lambda item: item["score"],
        reverse=True
    )


def evaluate_text(text):

    corrected = correct_transcript(
        text
    ).corrected_text

    candidates = extract_prices(corrected)

    prices = sorted({
        int(p.value)
        for p in candidates
        if not p.rejected
        and p.value is not None
        and p.currency == "MMK"
    })

    return {
        "raw": text,
        "corrected": corrected,
        "prices": prices,
        "exact_match": prices == [EXPECTED_PRICE]
    }


def main():

    print("=" * 60)
    print("ZayKwet CTC Beam Search Benchmark")
    print("=" * 60)

    print("Loading cached MMS model...")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        cache_dir=str(CACHE_DIR),
        local_files_only=True
    )

    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        cache_dir=str(CACHE_DIR),
        local_files_only=True,
        dtype=torch.float32
    ).eval()

    blank_id = model.config.pad_token_id

    if blank_id is None:
        raise ValueError("CTC blank ID is missing")

    blank_id = int(blank_id)

    tokenizer = processor.tokenizer

    if tokenizer.pad_token_id != blank_id:
        raise ValueError(
            "Model and tokenizer blank IDs mismatch"
        )

    print("CTC blank ID:", blank_id)
    print("Vocabulary size:", model.config.vocab_size)

    audio_files = [
        BASE / "test_audio.wav",
        BASE / "advanced_audio" / "mild_enhanced.wav",
        BASE / "advanced_audio" / "moderate_enhanced.wav",
        BASE / "advanced_audio" / "compressed.wav"
    ]

    results = []

    for path in audio_files:

        if not path.is_file():

            print("Skipping missing file:", path)
            continue

        audio, sr = sf.read(
            str(path),
            dtype="float32"
        )

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        if sr != 16000:
            print("Invalid sample rate:", sr)
            continue

        # Initial diagnostic window.
        # Adjust after listening to the seller.
        start = 0.0
        end = min(5.0, len(audio) / sr)

        chunk = audio[
            int(start * sr):int(end * sr)
        ]

        if len(chunk) == 0:
            continue

        print("\nAudio:", path.name)

        t0 = time.perf_counter()

        inputs = processor(
            chunk,
            sampling_rate=sr,
            return_tensors="pt"
        )

        with torch.inference_mode():

            logits = model(**inputs).logits

            log_probs = torch.log_softmax(
                logits,
                dim=-1
            )[0].cpu().numpy()

            greedy_ids = torch.argmax(
                logits,
                dim=-1
            )

        greedy_text = processor.batch_decode(
            greedy_ids
        )[0]

        greedy = evaluate_text(greedy_text)

        print("Greedy:", greedy_text)
        print("Greedy prices:", greedy["prices"])

        acoustic_seconds = time.perf_counter() - t0

        beam_start = time.perf_counter()

        beams = ctc_prefix_beam_search(
            log_probs,
            blank_id,
            beam_width=BEAM_WIDTH,
            top_tokens=TOP_TOKENS
        )

        alternatives = []

        for rank, beam in enumerate(beams, start=1):

            # Prefix search already collapses CTC repeats.
            text = tokenizer.decode(
                beam["tokens"],
                group_tokens=False,
                skip_special_tokens=True
            )

            evaluation = evaluate_text(text)

            evaluation["rank"] = rank
            evaluation["score"] = beam["score"]

            # Never automatically approve beam candidates.
            evaluation["needs_review"] = True

            alternatives.append(evaluation)

            print("\nRank:", rank)
            print("Text:", text)
            print("Prices:", evaluation["prices"])
            print("Exact:", evaluation["exact_match"])

        beam_seconds = time.perf_counter() - beam_start

        result = {
            "audio": path.name,
            "start": start,
            "end": end,
            "greedy": greedy,
            "beam_candidates": alternatives,

            "top1_exact_match": bool(
                alternatives
                and alternatives[0]["exact_match"]
            ),

            "topk_contains_expected": any(
                item["exact_match"]
                for item in alternatives
            ),

            "acoustic_seconds": round(
                acoustic_seconds, 3
            ),

            "beam_seconds": round(
                beam_seconds, 3
            )
        }

        results.append(result)

        OUTPUT.write_text(
            json.dumps(
                results,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    for result in results:

        print(
            result["audio"],
            "| Greedy:", result["greedy"]["prices"],
            "| Top-1:", result["top1_exact_match"],
            "| Top-K:", result["topk_contains_expected"],
            "| Beam seconds:", result["beam_seconds"]
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
