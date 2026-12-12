"""CPU audio preprocessing; preserves the original audio clock."""
from dataclasses import dataclass
import shutil
import subprocess
import numpy as np

@dataclass(frozen=True)
class SpeechSpan:
    start_s: float
    end_s: float

@dataclass(frozen=True)
class DSPConfig:
    sr: int = 16000
    mode: str = 'raw'
    vad_backend: str = 'auto'

@dataclass
class DSPResult:
    audio: np.ndarray
    sr: int
    segments: list
    total_time_s: float

def load_audio(path, sr=16000):
    exe = shutil.which('ffmpeg')
    if not exe:
        raise RuntimeError('FFmpeg not found. Install FFmpeg and add it to PATH.')
    p = subprocess.run([exe, '-nostdin', '-v', 'error', '-i', str(path), '-map', '0:a:0', '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', 'pipe:1'], capture_output=True)
    if p.returncode or not p.stdout:
        raise ValueError('Audio decode failed: ' + p.stderr.decode(errors='replace')[-1000:])
    return np.frombuffer(p.stdout, dtype='<f4').copy(), sr

def ablation_presets(sr=16000, vad_backend='auto'):
    return {m: DSPConfig(sr, m, vad_backend) for m in ('raw','norm_vad','spec_sub','wiener')}

def speech_spans(y, sr):
    # Energy-based heuristic, not a learned speech detector.
    n = max(1, int(sr*.03))
    if not len(y): return []
    frames = np.pad(y, (0, (-len(y)) % n)).reshape(-1,n)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    threshold = max(.001, min(float(np.percentile(rms, 20))*3, float(rms.max())*.2))
    active = np.flatnonzero(rms > threshold)
    spans = []
    for i in active:
        a,b = max(0,i*n/sr-.25), min(len(y)/sr,(i+1)*n/sr+.25)
        if spans and a <= spans[-1].end_s+.25:
            spans[-1] = SpeechSpan(spans[-1].start_s,b)
        else: spans.append(SpeechSpan(a,b))
    return spans

class DSPPipeline:
    def __init__(self, config): self.cfg = config
    def process(self, audio, sr):
        import time
        from scipy import signal
        t = time.perf_counter()
        y = np.nan_to_num(np.asarray(audio,dtype=np.float32)).copy()
        if y.ndim == 2: y = y.mean(axis=1)
        if sr != self.cfg.sr:
            import math
            g = math.gcd(sr,self.cfg.sr)
            y = signal.resample_poly(y,self.cfg.sr//g,sr//g)
            sr = self.cfg.sr
        if self.cfg.mode != 'raw' and len(y):
            sos = signal.butter(2, [80,min(7500,sr*.45)], btype='bandpass', fs=sr, output='sos')
            y = signal.sosfilt(sos,y)
            if self.cfg.mode in ('spec_sub','wiener') and len(y)>=512:
                _,_,z = signal.stft(y,fs=sr,nperseg=512,noverlap=384)
                power = abs(z)**2
                noise = np.percentile(power,20,axis=1,keepdims=True)
                ratio = noise / np.maximum(power,1e-12)
                gain = np.sqrt(np.maximum(.1,1-ratio)) if self.cfg.mode=='spec_sub' else np.maximum(.1,1-ratio)
                _,clean = signal.istft(z*gain,fs=sr,nperseg=512,noverlap=384)
                y = clean[:len(y)]
            peak = np.max(abs(y))
            if peak > .001: y = y * min(8,.9/peak)
        y = np.ascontiguousarray(y,dtype=np.float32)
        spans = speech_spans(y,sr) if self.cfg.mode != 'raw' else []
        return DSPResult(y,sr,spans,time.perf_counter()-t)
