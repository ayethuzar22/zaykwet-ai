import argparse,json,time,sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transcribe import read_audio,chunks,normalize
from sar_decoder_tuned import Decoder

def main():
    p=argparse.ArgumentParser(); p.add_argument('--audio',required=True); p.add_argument('--precision',choices=['int8','fp32'],default='int8'); p.add_argument('--threads',type=int,default=4); p.add_argument('--out',default='decoder_results.json'); p.add_argument('--first-seconds',type=float); a=p.parse_args()
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    folder=Path(__file__).resolve().parent
    samples=read_audio(a.audio)
    if a.first_seconds is not None:
        if a.first_seconds<.25: p.error('minimum .25 seconds')
        samples=samples[:int(a.first_seconds*16000)]
    opts=ort.SessionOptions(); opts.intra_op_num_threads=a.threads; opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(folder/'onnx'/('acoustic.onnx' if a.precision=='int8' else 'acoustic-fp32.onnx')),opts,providers=['CPUExecutionProvider'])
    cached=[]; t=time.perf_counter()
    for s,e in chunks(samples):
        v=normalize(samples[s:e]); logits=session.run(None,{'audio':v[None]})[0][0]
        if logits.ndim!=2 or logits.shape[1]!=9865 or not np.isfinite(logits).all(): raise ValueError('Invalid logits')
        ids=np.argsort(-logits,axis=1,kind='stable')[:,:30]
        rows=[[(int(i),float(row[i])) for i in ix] for row,ix in zip(logits,ids)]
        cached.append((s,e,rows))
    acoustic=time.perf_counter()-t; del session
    report=dict(audio=a.audio,precision=a.precision,duration=len(samples)/16000,acoustic_seconds=acoustic,experiments=[])
    for beam,k,alpha in [(16,10,.6),(32,20,.6),(32,20,.3),(32,20,0),(64,30,.3)]:
        d=Decoder(folder,beam,k,alpha); t=time.perf_counter(); parts=[]
        try:
            for s,e,rows in cached:
                # Preserve original top-k pruning for comparison.
                selected=[r[:k] for r in rows]
                text=d.decode(selected).strip(); parts.append(dict(start=s/16000,end=e/16000,text=text))
            result=dict(beam=beam,topk=k,alpha=alpha,text=' '.join(x['text'] for x in parts),segments=parts,decode_seconds=time.perf_counter()-t)
        except Exception as exc: result=dict(beam=beam,topk=k,alpha=alpha,error=str(exc))
        finally: d.close()
        report['experiments'].append(result); print(json.dumps(result,ensure_ascii=False),flush=True); Path(a.out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
