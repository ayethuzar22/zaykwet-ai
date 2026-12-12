"""
zaykwet_asr.py - Whisper wrapper for ZayKwet AI (Myanmar live-selling audio).

What it does
------------
* Wraps a pretrained Whisper model (faster-whisper by default, openai-whisper optional).
* Model size, language and `initial_prompt` are configurable (`ASRConfig`).
* Transcribes whole files or DSP speech segments and returns segment- and word-level
  timestamps on the ORIGINAL time axis (chunk offset is added back), so the result plugs
  straight into the Time Matcher.
* Flags (and optionally drops) typical Whisper hallucinations: loops and "speech" on silence.
* Records wall time and real-time factor, so you can report ASR cost per DSP condition.

Install
-------
    pip install numpy librosa
    pip install faster-whisper          # default backend
    # or: pip install openai-whisper    (then set ASRConfig(backend="openai-whisper"))

Quick start
-----------
    from zaykwet_asr import ASRConfig, WhisperTranscriber, build_initial_prompt, save_transcript

    cfg = ASRConfig(model_size="small", language="my",
                    initial_prompt=build_initial_prompt(codes=["A12", "B5"]))
    asr = WhisperTranscriber(cfg)
    segments = asr.transcribe_file("live.wav")            # fixed 30 s chunks
    save_transcript("live.json", segments, meta=asr.last_stats)

    python zaykwet_asr.py --selftest                      # no model download needed
    python zaykwet_asr.py --audio live.wav --model small --condition wiener --out live_wiener.json

Notes on Burmese
----------------
* Whisper supports Burmese ("my") but accuracy is far below English. Larger models help a lot;
  digits, codes and prices are the weakest spot. Always measure, never assume.
* `model_size` can also be a local path to a fine-tuned (CTranslate2-converted) model.
* initial_prompt biases decoding toward your vocabulary but can also leak into the output.
  Evaluate with and without it. Burmese uses many tokens per character, so keep it short.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

import numpy as np

log = logging.getLogger("zaykwet.asr")
WHISPER_SR = 16000


# =============================================================================
# 1. Data containers and configuration
# =============================================================================
@dataclass
class WordTiming:
    word: str
    start_s: float
    end_s: float
    prob: Optional[float] = None


@dataclass
class TranscriptSegment:
    """Matches the `TranscriptSegment` contract of the ZayKwet schemas (times in seconds, original axis)."""
    start_s: float
    end_s: float
    text: str
    words: List[WordTiming] = field(default_factory=list)
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    compression_ratio: Optional[float] = None
    flags: List[str] = field(default_factory=list)

    @property
    def avg_confidence(self) -> Optional[float]:
        """exp(avg_logprob): a rough 0-1 confidence."""
        return None if self.avg_logprob is None else math.exp(self.avg_logprob)


@dataclass
class ASRConfig:
    model_size: str = "small"                       # tiny/base/small/medium/large-v3 or a local path
    backend: Literal["faster-whisper", "openai-whisper"] = "faster-whisper"
    device: str = "auto"                            # auto / cpu / cuda
    compute_type: str = "auto"                      # faster-whisper: int8 (cpu) / float16 (gpu) / float32
    language: Optional[str] = "my"                  # None = auto-detect (risky for Burmese)
    task: Literal["transcribe", "translate"] = "transcribe"
    initial_prompt: Optional[str] = None
    beam_size: int = 5
    temperature: float = 0.0                        # 0 = deterministic, best for reproducible WER
    word_timestamps: bool = True
    condition_on_previous_text: bool = False        # False avoids hallucination loops across chunks
    no_speech_threshold: float = 0.6

    cpu_threads: int = 4
    max_new_tokens: int = 400
    local_files_only: bool = False

    # chunking
    max_chunk_s: float = 30.0                       # Whisper's native window
    min_chunk_s: float = 0.3                        # skip clips shorter than this

    # post-filtering (see `_annotate_and_filter`)
    filter_hallucinations: bool = True              # drop segments with a "hard" flag
    max_compression_ratio: float = 2.4              # soft flag only; Burmese UTF-8 may exceed it, tune it
    min_avg_logprob: float = -1.0                   # soft flag "low_confidence" (kept: useful for UI review)
    max_no_speech_prob: float = 0.6                 # with low logprob -> "likely_silence" (hard)
    blocklist: Tuple[str, ...] = ()                 # exact strings you have seen Whisper invent


# Flags that make a segment get dropped when filter_hallucinations=True.
HARD_FLAGS = {"repetitive", "likely_silence", "blocklisted"}


class ASRBackend(Protocol):
    def transcribe(self, audio: np.ndarray, cfg: ASRConfig) -> List[TranscriptSegment]:
        """Transcribe one <=30 s, 16 kHz mono float32 array. Times are relative to the array."""


# =============================================================================
# 2. Backends (imports are lazy so the module loads without Whisper installed)
# =============================================================================
class _FasterWhisperBackend:
    def __init__(self, cfg: ASRConfig) -> None:
        from faster_whisper import WhisperModel  # type: ignore

        device, compute = cfg.device, cfg.compute_type
        if device == "auto":
            try:
                import ctranslate2  # type: ignore
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        log.info("Loading faster-whisper '%s' on %s (%s)", cfg.model_size, device, compute)
        self.model = WhisperModel(cfg.model_size, device=device, compute_type=compute, cpu_threads=cfg.cpu_threads, num_workers=1, local_files_only=cfg.local_files_only)

    def transcribe(self, audio: np.ndarray, cfg: ASRConfig) -> List[TranscriptSegment]:
        segs, _info = self.model.transcribe(
            audio,
            language=cfg.language,
            task=cfg.task,
            initial_prompt=cfg.initial_prompt,
            beam_size=cfg.beam_size,
            temperature=cfg.temperature,
            word_timestamps=cfg.word_timestamps,
            condition_on_previous_text=cfg.condition_on_previous_text,
            no_speech_threshold=cfg.no_speech_threshold,
            vad_filter=False,
            max_new_tokens=cfg.max_new_tokens,
        )
        out: List[TranscriptSegment] = []
        for s in segs:                              # generator: decoding happens here
            words = [WordTiming(w.word, float(w.start), float(w.end), float(w.probability))
                     for w in (s.words or [])]
            out.append(TranscriptSegment(float(s.start), float(s.end), s.text.strip(), words,
                                         float(s.avg_logprob), float(s.no_speech_prob),
                                         float(s.compression_ratio),
                                         flags=["token_limit"] if len(s.tokens) >= cfg.max_new_tokens else []))
        return out


class _OpenAIWhisperBackend:
    def __init__(self, cfg: ASRConfig) -> None:
        import torch  # type: ignore
        import whisper  # type: ignore

        device = cfg.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fp16 = device == "cuda"
        log.info("Loading openai-whisper '%s' on %s", cfg.model_size, device)
        self.model = whisper.load_model(cfg.model_size, device=device)

    def transcribe(self, audio: np.ndarray, cfg: ASRConfig) -> List[TranscriptSegment]:
        res: Dict[str, Any] = self.model.transcribe(
            audio,
            language=cfg.language,
            task=cfg.task,
            initial_prompt=cfg.initial_prompt,
            beam_size=cfg.beam_size,
            temperature=cfg.temperature,
            word_timestamps=cfg.word_timestamps,
            condition_on_previous_text=cfg.condition_on_previous_text,
            no_speech_threshold=cfg.no_speech_threshold,
            fp16=self.fp16,
            verbose=None,
        )
        out: List[TranscriptSegment] = []
        for s in res["segments"]:
            words = [WordTiming(w["word"], float(w["start"]), float(w["end"]), float(w.get("probability", 0.0)))
                     for w in s.get("words", [])]
            out.append(TranscriptSegment(float(s["start"]), float(s["end"]), s["text"].strip(), words,
                                         float(s["avg_logprob"]), float(s["no_speech_prob"]),
                                         float(s["compression_ratio"])))
        return out


def _make_backend(cfg: ASRConfig) -> ASRBackend:
    if cfg.backend == "faster-whisper":
        return _FasterWhisperBackend(cfg)
    if cfg.backend == "openai-whisper":
        return _OpenAIWhisperBackend(cfg)
    raise ValueError(f"Unknown backend: {cfg.backend}")


# =============================================================================
# 3. Helpers: prompt, chunk planning, audio prep, post-filtering
# =============================================================================
def build_initial_prompt(codes: Sequence[str] = (), examples: Sequence[str] = ("Code A12၊ ၂၅,၀၀၀ ကျပ်",),
                         max_chars: int = 120) -> str:
    """
    Short prompt showing the style you expect: product codes and prices.
    Keep it short; the prompt is limited to ~224 tokens and Burmese is token-hungry.
    """
    parts = list(examples) + [f"Code {c}" for c in codes]
    prompt = ""
    for p in parts:
        candidate = f"{prompt}{p}၊ " if prompt else f"{p}၊ "
        if len(candidate) > max_chars:
            break
        prompt = candidate
    return prompt.strip()


def plan_chunks(total_s: float, segments: Optional[Sequence[Any]], max_chunk_s: float,
                min_chunk_s: float) -> List[Tuple[float, float]]:
    """
    (start, end) windows to transcribe.
    * segments=None  -> the whole file in max_chunk_s windows (use this for the 'raw' condition).
    * segments=[...] -> only the speech segments (any objects with .start_s/.end_s), split to <= max_chunk_s.
      An empty list means "no speech": nothing is transcribed.
    """
    spans = [(0.0, total_s)] if segments is None else [(float(s.start_s), float(s.end_s)) for s in segments]
    out: List[Tuple[float, float]] = []
    for start, end in spans:
        t, end = max(0.0, start), min(total_s, end)
        while t < end - 1e-6:
            t_end = min(end, t + max_chunk_s)
            if t_end - t >= min_chunk_s:
                out.append((t, t_end))
            t = t_end
    return out


def _to_mono_16k(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[0] > y.shape[1] else y.mean(axis=0)
    if sr != WHISPER_SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=WHISPER_SR).astype(np.float32)
    return y


_LOOP_RE = re.compile(r"(.{2,12}?)\1{4,}")        # a short pattern repeated 5+ times in a row


def _annotate_and_filter(segs: List[TranscriptSegment], cfg: ASRConfig) -> List[TranscriptSegment]:
    """Add flags; drop segments with a hard flag when cfg.filter_hallucinations is on."""
    kept: List[TranscriptSegment] = []
    for s in segs:
        if not s.text.strip():
            continue
        if "\ufffd" in s.text:
            s.flags.append("invalid_unicode")
        from zaykwet_asr_guard import validate_transcript
        check = validate_transcript(s.text)
        if not check["valid"]:
            s.flags.append(check["reason"])
        if s.compression_ratio is not None and s.compression_ratio > cfg.max_compression_ratio:
            s.flags.append("high_compression")            # soft
        if s.avg_logprob is not None and s.avg_logprob < cfg.min_avg_logprob:
            s.flags.append("low_confidence")              # soft: keep, the UI can ask for review
        if _LOOP_RE.search(s.text):
            s.flags.append("repetitive")                  # hard
        if (s.no_speech_prob is not None and s.avg_logprob is not None
                and s.no_speech_prob > cfg.max_no_speech_prob and s.avg_logprob < cfg.min_avg_logprob):
            s.flags.append("likely_silence")              # hard
        if s.text.strip() in cfg.blocklist:
            s.flags.append("blocklisted")                 # hard
        if cfg.filter_hallucinations and HARD_FLAGS.intersection(s.flags):
            log.debug("Dropped %r (%s)", s.text[:40], s.flags)
            continue
        kept.append(s)
    return kept


# =============================================================================
# 4. The transcriber
# =============================================================================
class WhisperTranscriber:
    """
    Parameters
    ----------
    config : ASRConfig
    backend : optional pre-built backend (used by tests / custom models). If omitted, the
        Whisper model is loaded lazily on first use.

    Attributes
    ----------
    last_stats : dict with audio_s, wall_s, rtf, n_chunks, n_segments, n_dropped of the last call.
    """

    def __init__(self, config: Optional[ASRConfig] = None, backend: Optional[ASRBackend] = None) -> None:
        self.cfg = config or ASRConfig()
        self._backend = backend
        self.last_stats: Dict[str, float] = {}

    @property
    def backend(self) -> ASRBackend:
        if self._backend is None:
            self._backend = _make_backend(self.cfg)
        return self._backend

    def transcribe_chunk(self, audio_16k: np.ndarray, offset_s: float = 0.0) -> List[TranscriptSegment]:
        """Transcribe one <=30 s chunk; returned times are shifted by `offset_s` to the original axis."""
        chunk_len = len(audio_16k) / WHISPER_SR
        segs = self.backend.transcribe(audio_16k, self.cfg)

        def shift(t: float) -> float:                       # clamp to the chunk, then offset
            return round(offset_s + min(max(t, 0.0), chunk_len), 3)

        for s in segs:
            s.start_s, s.end_s = shift(s.start_s), shift(s.end_s)
            for w in s.words:
                w.start_s, w.end_s = shift(w.start_s), shift(w.end_s)
        return segs

    def transcribe_audio(self, y: np.ndarray, sr: int,
                         segments: Optional[Sequence[Any]] = None) -> List[TranscriptSegment]:
        """
        Transcribe an in-memory signal.

        `segments`: speech segments from the DSP module (objects with .start_s/.end_s), or None to
        transcribe the whole signal in fixed windows. NOTE: the DSP `raw` preset has an empty
        segment list because VAD is off; pass None for it, not [].
        """
        y = _to_mono_16k(y, sr)
        total_s = len(y) / WHISPER_SR
        chunks = plan_chunks(total_s, segments, self.cfg.max_chunk_s, self.cfg.min_chunk_s)

        t0 = time.perf_counter()
        raw_count, out = 0, []
        for start, end in chunks:
            piece = y[int(start * WHISPER_SR): int(end * WHISPER_SR)]
            segs = self.transcribe_chunk(piece, offset_s=start)
            raw_count += len(segs)
            out.extend(_annotate_and_filter(segs, self.cfg))
        wall = time.perf_counter() - t0

        audio_s = sum(e - s for s, e in chunks)
        self.last_stats = {
            "audio_s": round(audio_s, 3), "wall_s": round(wall, 3),
            "rtf": round(wall / audio_s, 4) if audio_s else float("nan"),
            "n_chunks": len(chunks), "n_segments": len(out), "n_dropped": raw_count - len(out),
        }
        return out

    def transcribe_file(self, path: str | Path, segments: Optional[Sequence[Any]] = None) -> List[TranscriptSegment]:
        from zaykwet_dsp import load_audio
        y, sr = load_audio(path, WHISPER_SR)
        return self.transcribe_audio(y, WHISPER_SR, segments)


# =============================================================================
# 5. Output helpers
# =============================================================================
def segments_to_text(segments: Sequence[TranscriptSegment], sep: str = " ") -> str:
    """Join segment texts (this is the hypothesis string for WER)."""
    return sep.join(s.text.strip() for s in segments if s.text.strip())


def save_transcript(path: str | Path, segments: Sequence[TranscriptSegment],
                    meta: Optional[Dict[str, Any]] = None) -> None:
    """JSON cache so you never have to re-run Whisper just to re-run the NLP or the evaluation."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "segments": [asdict(s) for s in segments]}
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_transcript(path: str | Path) -> Tuple[List[TranscriptSegment], Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segs = []
    for d in data["segments"]:
        words = [WordTiming(**w) for w in d.pop("words", [])]
        segs.append(TranscriptSegment(words=words, **d))
    return segs, data.get("meta", {})


# =============================================================================
# 6. Ablation convenience + CLI + self-test
# =============================================================================
def run_condition(path: str | Path, condition: str, cfg: ASRConfig, chunking: str = "fixed",
                  vad_backend: str = "auto") -> Tuple[List[TranscriptSegment], Dict[str, float]]:
    """
    Run one DSP condition (raw / norm_vad / spec_sub / wiener from zaykwet_dsp) then Whisper.

    chunking="fixed": every condition is cut into the same 30 s windows, so the ONLY difference
                      between conditions is the audio signal (clean denoising ablation).
    chunking="vad":   every condition is cut with the SAME VAD segments (from `norm_vad`),
                      so the comparison is still fair.
    """
    from zaykwet_dsp import DSPPipeline, ablation_presets, load_audio  # local import: optional dependency

    presets = ablation_presets(WHISPER_SR, vad_backend=vad_backend)
    y, sr = load_audio(path)
    segments = DSPPipeline(presets["norm_vad"]).process(y, sr).segments if chunking == "vad" else None
    result = DSPPipeline(presets[condition]).process(y, sr)
    asr = WhisperTranscriber(cfg)
    out = asr.transcribe_audio(result.audio, result.sr, segments)
    return out, {**asr.last_stats, "dsp_s": round(result.total_time_s, 4)}


class _FakeBackend:
    """Deterministic stand-in for Whisper used by the self-test (no model download)."""

    def transcribe(self, audio: np.ndarray, cfg: ASRConfig) -> List[TranscriptSegment]:
        return [
            TranscriptSegment(0.5, 2.0, "Code A12၊ ၂၅,၀၀၀ ကျပ်",
                              [WordTiming("Code", 0.5, 0.9, 0.9), WordTiming("A12", 1.0, 1.4, 0.8)],
                              -0.2, 0.01, 1.5),
            TranscriptSegment(2.0, 3.0, "ကျပ်ကျပ်ကျပ်ကျပ်ကျပ်ကျပ်", [], -0.3, 0.1, 4.0),   # loop -> dropped
            TranscriptSegment(3.0, 4.0, "B5 သုံးသောင်း", [], -1.4, 0.2, 1.2),               # low conf -> kept
        ]


def _self_test() -> None:
    @dataclass
    class Seg:
        start_s: float
        end_s: float

    cfg = ASRConfig(initial_prompt=build_initial_prompt(codes=["A12", "B5"]))
    print("prompt:", cfg.initial_prompt)
    asr = WhisperTranscriber(cfg, backend=_FakeBackend())
    silence = np.zeros(75 * WHISPER_SR, dtype=np.float32)

    # fixed windows: 0-30, 30-60, 60-75 -> offsets 0, 30, 60
    out = asr.transcribe_audio(silence, WHISPER_SR)
    assert [s.start_s for s in out if "A12" in s.text] == [0.5, 30.5, 60.5]
    assert len(out) == 6 and asr.last_stats["n_dropped"] == 3, asr.last_stats
    assert all("low_confidence" in s.flags for s in out if s.text.startswith("B5"))
    assert out[0].words[1].start_s == 1.0 and out[2].words[1].start_s == 31.0   # word offsets

    # DSP-style segments: only these spans are decoded, on the original time axis
    out = asr.transcribe_audio(silence, WHISPER_SR, [Seg(10, 20), Seg(25, 50)])
    assert [s.start_s for s in out if "A12" in s.text] == [10.5, 25.5]
    assert asr.transcribe_audio(silence, WHISPER_SR, []) == []                  # no speech -> nothing

    # JSON round trip
    save_transcript("/tmp/zk_test.json", out, meta=asr.last_stats)
    back, meta = load_transcript("/tmp/zk_test.json")
    assert back[0].text == out[0].text and back[0].words[0].word == "Code" and "rtf" in meta
    print("text:", segments_to_text(out[:1]))
    print("stats:", asr.last_stats)
    print("Self-test passed (fake backend; the real Whisper models were not exercised).")


def main() -> None:
    p = argparse.ArgumentParser(description="ZayKwet AI - Whisper transcription")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--audio", type=Path)
    p.add_argument("--out", type=Path, default=Path("transcript.json"))
    p.add_argument("--model", default="small")
    p.add_argument("--backend", default="faster-whisper", choices=["faster-whisper", "openai-whisper"])
    p.add_argument("--language", default="my")
    p.add_argument("--prompt", default=None)
    p.add_argument("--condition", default=None, choices=["raw", "norm_vad", "spec_sub", "wiener"],
                   help="apply a DSP preset from zaykwet_dsp.py first")
    p.add_argument("--chunking", default="fixed", choices=["fixed", "vad"])
    p.add_argument("--vad-backend", default="auto", choices=["auto", "webrtc", "energy"])
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO)

    if a.selftest or not a.audio:
        _self_test()
        return
    cfg = ASRConfig(model_size=a.model, backend=a.backend, language=a.language or None,
                    initial_prompt=a.prompt)
    if a.condition:
        segs, stats = run_condition(a.audio, a.condition, cfg, a.chunking, a.vad_backend)
    else:
        asr = WhisperTranscriber(cfg)
        segs = asr.transcribe_file(a.audio)
        stats = asr.last_stats
    save_transcript(a.out, segs, meta={"condition": a.condition or "none", "model": a.model, **stats})
    print(segments_to_text(segs))
    print(stats)


if __name__ == "__main__":
    main()