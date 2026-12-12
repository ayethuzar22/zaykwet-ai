"""GPU training of trainable Myanmar MMS CTC checkpoint; seller-disjoint validation."""
import argparse,csv,json,random,unicodedata
from pathlib import Path
import numpy as np

def read_manifest(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    if not rows: raise ValueError(f'Empty manifest: {path}')
    for r in rows:
        for k in ('audio','transcript','seller_id'):
            if not r.get(k,'').strip(): raise ValueError(f'Missing {k} in {path}')
        r['audio']=str((path.parent/r['audio']).resolve()); r['transcript']=unicodedata.normalize('NFC',r['transcript'].strip())
        if not Path(r['audio']).is_file(): raise FileNotFoundError(r['audio'])
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--train',type=Path,required=True); p.add_argument('--validation',type=Path,required=True); p.add_argument('--test',type=Path,required=True); p.add_argument('--model',default='myandev/Meta-MMS-300M-ASR'); p.add_argument('--out',default='commerce_mms'); p.add_argument('--epochs',type=int,default=5); p.add_argument('--lr',type=float,default=1e-5); a=p.parse_args()
    import torch,soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    from transformers import AutoProcessor,AutoModelForCTC
    from jiwer import cer
    if not torch.cuda.is_available(): raise RuntimeError('GPU required; select GPU runtime')
    random.seed(42); torch.manual_seed(42); np.random.seed(42)
    train,val,test=[read_manifest(x) for x in (a.train,a.validation,a.test)]
    for key in ('seller_id','audio'):
        sets=[{r[key] for r in rows} for rows in (train,val,test)]
        if any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))): raise ValueError(f'Split leakage: {key}')
    proc=AutoProcessor.from_pretrained(a.model); model=AutoModelForCTC.from_pretrained(a.model).cuda(); model.freeze_feature_encoder(); model.gradient_checkpointing_enable(); model.config.ctc_zero_infinity=True
    tok=proc.tokenizer
    for r in train+val+test:
        ids=tok(r['transcript'],add_special_tokens=False).input_ids
        if not ids or tok.unk_token_id in ids or model.config.pad_token_id in ids: raise ValueError('Unsupported transcript tokens: '+r['transcript'])
        if max(ids)>=model.config.vocab_size: raise ValueError('Tokenizer/model mismatch')
    def item(r):
        x,sr=sf.read(r['audio'],dtype='float32',always_2d=True); x=x.mean(axis=1)
        if sr!=16000:
            g=gcd(sr,16000); x=resample_poly(x,16000//g,sr//g)
        if not .3<=len(x)/16000<=15 or not np.isfinite(x).all(): raise ValueError('Expected finite 0.3–15s clip: '+r['audio'])
        inputs=proc(x,sampling_rate=16000,return_tensors='pt'); inputs={k:v.cuda() for k,v in inputs.items()}; labels=torch.tensor([tok(r['transcript'],add_special_tokens=False).input_ids],device='cuda'); return inputs,labels
    def evaluate(rows):
        model.eval(); refs=[]; preds=[]
        with torch.no_grad():
            for r in rows:
                x,_=item(r); pred=proc.batch_decode(model(**x).logits.argmax(-1).cpu())[0]; refs.append(r['transcript']); preds.append(pred)
        return dict(cer=cer(refs,preds),predictions=[dict(audio=r['audio'],reference=t,prediction=y,price=r.get('price','')) for r,t,y in zip(rows,refs,preds)])
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); opt=torch.optim.AdamW((v for v in model.parameters() if v.requires_grad),lr=a.lr); best=float('inf'); history=[]
    for epoch in range(a.epochs):
        model.train(); random.shuffle(train); opt.zero_grad(); losses=[]
        for i,r in enumerate(train):
            x,y=item(r); loss=model(**x,labels=y).loss
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            group=min(8,len(train)-(i//8)*8); (loss/group).backward(); losses.append(float(loss.detach()))
            if (i+1)%8==0 or i+1==len(train): torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad()
        result=evaluate(val); row=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation_cer=result['cer']); history.append(row); print(row,flush=True)
        if result['cer']<best: best=result['cer']; model.save_pretrained(out); proc.save_pretrained(out); (out/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    del model,opt; torch.cuda.empty_cache(); model=AutoModelForCTC.from_pretrained(out).cuda(); result=evaluate(test); (out/'test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print('Held-out CER:',result['cer'])
if __name__=='__main__': main()
