import re,json,time,subprocess,tempfile,sys,os
from pathlib import Path
import unicodedata
D=dict(zip(['သုည','တစ်','နှစ်','သုံး','လေး','ငါး','ခြောက်','ခုနစ်','ရှစ်','ကိုး'],range(10))); D.update({'ခုနှစ်':7,'တ':1})
U={'ဆယ်':10,'ရာ':100,'ထောင်':1000,'သောင်း':10000,'သိန်း':100000,'သန်း':1000000}
T='(?:'+'|'.join(sorted(map(re.escape,[*D,*U,'ခွဲ']),key=len,reverse=True))+')'
N=r'(?:[0-9]+(?:,[0-9]{3})*|'+T+'+)'
def norm(s):
 return re.sub(r'\s+','',unicodedata.normalize('NFC',s)).translate(str.maketrans('၀၁၂၃၄၅၆၇၈၉','0123456789')).replace('ထောင့်','ထောင်').replace('ဆယ့်','ဆယ်').replace('ဆယ့်','ဆယ်')
def number(s):
 s=norm(s)
 if re.fullmatch(r'[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+',s): return int(s.replace(',',''))
 ts=re.findall(T,s)
 if not ts or ''.join(ts)!=s or s=='တ': return None
 total=0; p=None; last=10**9
 for i,t in enumerate(ts):
  if t in D:
   if p is not None:return None
   p=D[t]
  elif t in U:
   u=U[t]
   if u>=last or (p is None and not(i==0 and u==10)) or p==0:return None
   total+=(1 if p is None else p)*u; p=None;last=u
  elif i==len(ts)-1 and p is None and last<10**9:return total+last//2
  else:return None
 return total+(p or 0)
def extract(text):
 s=norm(text); out=[]; occupied=[]
 patterns=[('PRICE',rf'(?P<n>{N})(?:ကျပ်|mmk|kyats?)','currency'),('PRICE',rf'(?:ကျပ်|mmk)(?P<n>{N})(?!{T}|[0-9]|ခု|လုံး)','currency'),('PRICE',rf'(?:ဈေးနှုန်း|စျေးနှုန်း)(?:ကကျတော့|ကျတော့|ကတော့|က)?(?P<n>{N})(?=ဖြစ်|ပါ|ပဲ|တည်း|$)','cue'),('STOCK',rf'(?P<n>{N})(?:ခု|လုံး|ထည်)?(?:ပဲ)?ကျန်','stock'),('QUANTITY',rf'(?P<n>{N})(?:ခု|လုံး|ထည်|ဘူး)','classifier')]
 for kind,pat,evidence in patterns:
  for m in re.finditer(pat,s,re.I):
   a,b=m.span(); v=number(m['n'])
   if v is None or v<0 or any(a<y and b>x for x,y in occupied):continue
   if kind=='PRICE' and v==0:continue
   out.append(dict(type=kind,value=v,raw=m['n'],evidence=m.group(),rule=evidence,start=a,end=b));occupied.append((a,b))
 for m in re.finditer(r'(?<![A-Za-z0-9])[A-Za-z][0-9]{2,4}(?![A-Za-z0-9])',s):
  if not any(m.start()<y and m.end()>x for x,y in occupied):out.append(dict(type='PRODUCT_CODE',value=m.group().upper(),raw=m.group(),evidence=m.group(),rule='literal_code',start=m.start(),end=m.end()))
 return sorted(out,key=lambda x:x['start'])
class ASR:
 def __init__(self,root,threads=4):
  import onnxruntime as ort
  opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
  self.session=ort.InferenceSession(str(root/'freococo.onnx'),sess_options=opts,providers=['CPUExecutionProvider']);self.input=self.session.get_inputs()[0].name
  v=json.loads((root/'vocab.json').read_text(encoding='utf-8'))
  if isinstance(v,list):self.v=dict(enumerate(v))
  elif all(str(k).isdigit() for k in v):self.v={int(k):x for k,x in v.items()}
  elif all(isinstance(x,int) for x in v.values()):self.v={x:k for k,x in v.items()}
  else:raise ValueError('Unsupported vocabulary format')
 def run(self,a):
  import numpy as np
  if len(a)<8000:return ''
  ids=np.asarray(self.session.run(None,{self.input:np.asarray(a,dtype=np.float32)[None,:]})[0]).reshape(-1)
  if ids.dtype.kind not in 'iu':raise ValueError('Expected integer syllable IDs')
  out=[];prev=-1
  for i in ids:
   i=int(i)
   if i!=prev and i!=0:out.append(self.v[i])
   prev=i
  return ' '.join(out)
def analyze(path,model,window=12,hop=10,progress=None):
 import soundfile as sf
 import numpy as np
 t=time.perf_counter();segments=[];entities=[]
 with tempfile.TemporaryDirectory() as tmp:
  wav=Path(tmp)/'audio.wav';subprocess.run(['ffmpeg','-y','-i',str(path),'-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)],check=True,capture_output=True)
  a,sr=sf.read(wav,dtype='float32');duration=len(a)/sr
  if not duration:raise ValueError('Empty audio')
  starts=list(range(0,len(a),int(hop*sr)))
  for i,s in enumerate(starts):
   e=min(len(a),s+int(window*sr));text=model.run(a[s:e]);seg=dict(start_sec=s/sr,end_sec=e/sr,text=text);segments.append(seg)
   for x in extract(text):entities.append(dict(**x,start_sec=s/sr,end_sec=e/sr,segment=i,status='candidate',timestamp_precision='chunk'))
   if progress:progress((i+1)/len(starts))
   if e==len(a):break
  # Retry edge candidates with shifted context, without substituting a guessed value.
  for x in entities:
   if x['type']!='PRICE':continue
   seg=segments[x['segment']]; length=len(norm(seg['text']));edge=x['start']<12 or x['end']>length-12
   x['status']='explicit_currency' if x['rule']=='currency' else 'cue_only'
   if edge:
    lo=max(0,int((x['start_sec']-3)*sr));hi=min(len(a),int((x['end_sec']+3)*sr));retry=model.run(a[lo:hi]);x['retry_text']=retry
    x['status']='retry_agreement' if any(y['type']=='PRICE' and y['value']==x['value'] for y in extract(retry)) else 'unresolved_boundary'
 elapsed=time.perf_counter()-t
 return dict(version='22-preview',duration=duration,processing_seconds=elapsed,rtf=elapsed/duration,segments=segments,entities=entities,distinct_prices=sorted({x['value'] for x in entities if x['type']=='PRICE' and x['status']!='unresolved_boundary'}),calibrated=False)
