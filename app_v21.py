
import json
import subprocess
import tempfile
from pathlib import Path

import streamlit as st

from zaykwet_freococo_asr import (
    transcribe_long_audio
)

from zaykwet_entity_extractor import (
    extract_entities
)

st.set_page_config(
    page_title="ZayKwet AI V21",
    layout="wide"
)

st.title("ZayKwet AI V21")
st.caption(
    "Pretrained Myanmar Chunk-Based ASR"
)

with st.sidebar:
    st.header("ASR Configuration")

    chunk_seconds = st.selectbox(
        "Chunk duration",
        [6, 8, 10, 12, 15, 20],
        index=3
    )

    overlap_seconds = st.slider(
        "Overlap duration",
        0, 4, 2
    )

    st.info("Model: freococo Myanmar ASR")
    st.caption("Device: CPU")

uploaded = st.file_uploader(
    "Upload live-sale recording",
    type=["mp4", "wav", "mp3", "mov", "mkv"]
)

if uploaded and st.button(
    "Analyze recording",
    type="primary"
):
    st.session_state.pop("v21_result", None)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            source = tmp / (
                "input" + Path(uploaded.name).suffix
            )

            source.write_bytes(uploaded.getbuffer())

            audio = tmp / "audio.wav"

            with st.spinner("Extracting audio..."):
                process = subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(source),
                        "-vn",
                        "-ac", "1",
                        "-ar", "16000",
                        "-c:a", "pcm_s16le",
                        str(audio),
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace"
                )

                if process.returncode != 0:
                    raise RuntimeError(process.stderr)

            progress = st.progress(0)
            status = st.empty()
            preview = st.empty()

            def update_progress(current, total, segment):
                progress.progress(current / total)

                status.write(
                    f"Processing chunk "
                    f"{current}/{total}"
                )

                preview.text(
                    f'{segment["start_sec"]:.1f}s - '
                    f'{segment["end_sec"]:.1f}s\n'
                    f'{segment["text"]}'
                )

            result = transcribe_long_audio(
                audio,
                chunk_seconds=chunk_seconds,
                overlap_seconds=overlap_seconds,
                progress_callback=update_progress
            )

            entities = []

            for segment in result["segments"]:
                found = extract_entities(
                    segment["text"]
                )

                for entity in found:
                    entities.append({
                        **entity,
                        "start_sec": segment["start_sec"],
                        "end_sec": segment["end_sec"],
                        "segment_index": segment["index"],
                        "timestamp_precision": "chunk",
                    })

            result["version"] = "21.1"
            result["entities"] = entities
            result["calibrated"] = False
            result["media"] = uploaded.name

            st.session_state["v21_result"] = result

            if result["transcript"].strip():
                status.success(
                    "Speech processing completed"
                )
            else:
                status.warning(
                    "No speech recognized"
                )

    except Exception as exc:
        st.exception(exc)

if "v21_result" in st.session_state:
    result = st.session_state["v21_result"]
    entities = result["entities"]

    prices = [
        item for item in entities
        if item["type"] == "PRICE"
    ]

    distinct_prices = sorted({
        item["value"] for item in prices
    })

    a, b, c, d = st.columns(4)

    a.metric(
        "Distinct prices",
        len(distinct_prices)
    )

    b.metric(
        "Audio duration",
        f'{result["duration"]:.2f}s'
    )

    c.metric(
        "Processing time",
        f'{result["processing_seconds"]:.2f}s'
    )

    d.metric(
        "RTF",
        f'{result["rtf"]:.3f}'
    )

    if distinct_prices:
        st.subheader("Detected price values")

        st.write(
            ", ".join(
                f"{price:,} MMK"
                for price in distinct_prices
            )
        )
    else:
        st.warning("No price candidates detected")

    st.caption(
        "Candidates are uncalibrated. "
        "Overlapping chunks may produce duplicates."
    )

    tab1, tab2, tab3 = st.tabs([
        "Extracted entities",
        "Speech segments",
        "Full transcript"
    ])

    with tab1:
        st.dataframe(
            entities,
            use_container_width=True
        )

    with tab2:
        st.dataframe(
            result["segments"],
            use_container_width=True
        )

    with tab3:
        st.text_area(
            "Myanmar transcription",
            result["transcript"],
            height=350
        )

    st.download_button(
        "Download V21.1 JSON",
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        file_name="v21_chunk_report.json",
        mime="application/json"
    )
