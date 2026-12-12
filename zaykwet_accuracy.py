"""Accuracy-first ASR backends. No reference prices enter recognition."""
import os, io, wave, time, subprocess, json, argparse
from pathlib import Path
import numpy as np

MODELS = ['chirp_3', 'chirp_2', 'mms']

def audio_from_file(path):
    data = subprocess.run(['ffmpeg','-v','error','-i',str(path),'-vn','-ac','1','-ar','16000','-f','s16le','pipe:1'],check=True,capture_output=True).stdout
    if not data: raise ValueError('No audio decoded')
    return np.frombuffer(data,dtype='<i2').astype(np.float32)/32768

def wav_bytes(audio):
    buf=io.BytesIO()
    with wave.open(buf,'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
        f.writeframes(np.clip(audio*32768,-32768,32767).astype('<i2').tobytes())
    return buf.getvalue()

def normalize(text):
    return text.replace('ဆေးနှုန်း','ဈေးနှုန်း').replace('စျေးနှုန်း','ဈေးနှုန်း')

def accepted(text):
    from zaykwet_extract import extract_all
    return {int(p.value) for p in extract_all(normalize(text)).prices if p.value and p.currency=='MMK' and not p.rejected and not p.needs_review and p.confidence>=.7}

class AccuracyBackend:
    def __init__(self, model):
        self.model=model
        if model=='mms':
            import torch
            from transformers import AutoProcessor, AutoModelForCTC
            torch.set_num_threads(4)
            cache=str(Path(__file__).resolve().parent/'models'/'hf_cache')
            repo='myandev/Meta-MMS-300M-ASR'
            self.processor=AutoProcessor.from_pretrained(repo,cache_dir=cache,local_files_only=True)
            self.net=AutoModelForCTC.from_pretrained(repo,cache_dir=cache,local_files_only=True).eval()
        else:
            from google.cloud.speech_v2 import SpeechClient
            from google.api_core.client_options import ClientOptions
            self.project=os.environ.get('GOOGLE_CLOUD_PROJECT')
            if not self.project: raise ValueError('Set GOOGLE_CLOUD_PROJECT first')
            self.region='eu' if model=='chirp_3' else 'europe-west4'
            self.client=SpeechClient(client_options=ClientOptions(api_endpoint=f'{self.region}-speech.googleapis.com'))
    def transcribe(self,audio,cfg=None):
        from zaykwet_asr import TranscriptSegment
        duration=len(audio)/16000
        if self.model=='mms':
            import torch
            with torch.inference_mode():
                ids=self.net(**self.processor(audio,sampling_rate=16000,return_tensors='pt')).logits.argmax(-1)
            text=self.processor.batch_decode(ids)[0]
            return [TranscriptSegment(0,duration,normalize(text),flags=['approximate_window'])] if text.strip() else []
        from google.cloud.speech_v2.types import cloud_speech as s
        config=s.RecognitionConfig(auto_decoding_config=s.AutoDetectDecodingConfig(),language_codes=['my-MM'],model=self.model,features=s.RecognitionFeatures(enable_automatic_punctuation=True,enable_word_time_offsets=True))
        response=self.client.recognize(request=s.RecognizeRequest(recognizer=f'projects/{self.project}/locations/{self.region}/recognizers/_',config=config,content=wav_bytes(audio)),timeout=120)
        out=[]; previous=0.0
        for r in response.results:
            if not r.alternatives: continue
            a=r.alternatives[0]; words=a.words
            start=words[0].start_offset.total_seconds() if words else previous
            end=words[-1].end_offset.total_seconds() if words else r.result_end_offset.total_seconds()
            if end<=start: end=duration
            out.append(TranscriptSegment(start,end,normalize(a.transcript),flags=[] if words else ['approximate_window']))
            previous=end
        return out

def metrics(pred, gold):
    tp=len(pred&gold); fp=len(pred-gold); fn=len(gold-pred)
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,exact=pred==gold)

def run(path,model):
    audio=audio_from_file(path); backend=AccuracyBackend(model); t=time.perf_counter(); rows=[]
    step=6 if model=='mms' else 28
    for start in range(0,len(audio),step*16000):
        for seg in backend.transcribe(audio[start:start+step*16000]):
            rows.append(dict(start=seg.start_s+start/16000,end=seg.end_s+start/16000,text=seg.text,prices=sorted(accepted(seg.text))))
    return dict(model=model,segments=rows,prices=sorted({p for r in rows for p in r['prices']}),rtf=(time.perf_counter()-t)/(len(audio)/16000))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--audio',required=True); p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS); p.add_argument('--expected',nargs='*',type=int,required=True); p.add_argument('--out',default='accuracy_comparison.json'); a=p.parse_args(); results=[]
    for model in a.models:
        try:
            r=run(a.audio,model); r['evaluation']=metrics(set(r['prices']),set(a.expected))
        except Exception as e: r=dict(model=model,error=str(e))
        results.append(r); print(json.dumps(r,ensure_ascii=False,indent=2)); Path(a.out).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
