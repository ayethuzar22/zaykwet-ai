"""Evidence-driven replay order recovery. No product-specific constants."""
import re, unicodedata
from collections import defaultdict, Counter
from dataclasses import dataclass
from v23_orders import parse_order, number
from v23_ocr import RawComment
from v28_ocr import HEADER, clean_name, valid_name, rows, observations

UNIT=r'(?:ခု|လုံး|ထည်|အိတ်|ဘူး|စုံ|ထုပ်|ချောင်း|တွဲ|pcs|items)'
PRICE=re.compile(r'^(\d+(?:,\d{3})*)\s*ကျပ်\s*(.+)$')
def normalize(s):
 return unicodedata.normalize('NFKC',s).translate(str.maketrans('၀၁၂၃၄၅၆၇၈၉','0123456789')).strip()
def intent(text):
 s=normalize(text); p=parse_order(s)
 if p:
  code,q=p; tail=re.sub(r'(?i)'+re.escape(code)+r's?(?![0-9])','',s).strip()
  if not tail or re.fullmatch(r'ယူ(?:မယ်|ပါ|ပါမယ်)?',tail):return code,q,'default'
  if re.search(UNIT,tail) or re.search(r'[x×]\s*\d',tail,re.I) or re.search(r'\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b',tail,re.I):return code,q,'explicit'
  return code,q,'weak'
 m=PRICE.fullmatch(s)
 if m and re.fullmatch(r'\s*(?:\d+|[\u1000-\u109f]+)\s*'+UNIT+r'\s*ယူ(?:မယ်|ပါ|ပါမယ်)?',m[2]):
  q=parse_order('Z99 '+m[2])
  if q:return 'PRICE:'+m[1].replace(',',''),q[1],'explicit'
 return None

def english_prefix(image):
 import cv2,pytesseract
 from pytesseract import Output
 # Read unmodified Latin prefix; do not whitelist the whole line into digits.
 data=pytesseract.image_to_data(image,lang='eng',config='--psm 7',output_type=Output.DICT)
 tokens=[(s,float(c)) for s,c in zip(data['text'],data['conf']) if s.strip()]
 if not tokens:return None
 s=' '.join(t[0] for t in tokens)
 m=re.match(r'^([A-Za-z]\d{2,4})\s+(\d{1,3})(?!\d)',s)
 if not m:return None
 # confidence belongs to word tokens, not individual glyphs
 if min(c for _,c in tokens[:2])<45:return None
 return m[1].upper(),int(m[2])

@dataclass
class Seen:
 frame:int; time:float; stamp:int; name:str; text:str; quality:float; y:float; visual:tuple|None=None

def namekey(s):return ''.join(c for c in s.casefold() if c.isalnum())

def resolve(items):
 votes=defaultdict(set); visual=defaultdict(set); defaults=set(); weak=set()
 for o in items:
  p=intent(o.text)
  if not p:continue
  code,q,kind=p
  if kind=='explicit':votes[q].add(o.frame)
  elif kind=='default':defaults.add(o.frame)
  else:weak.add(o.frame)
  if o.visual and o.visual[0]==code and kind=='explicit':visual[o.visual[1]].add(o.frame)
 # Independent language OCR can correct systematic mixed-language errors.
 strong=[q for q,f in visual.items() if len(f)>=2]
 if len(strong)==1 and len(visual)==1:return strong[0],'visual_agreement'
 if visual:return None,'visual_conflict'
 if len(votes)==1:
  q,f=next(iter(votes.items()))
  if len(f)>=2:return q,'explicit_agreement'
 if votes or weak:return None,'unresolved_quantity'
 if len(defaults)>=2:return 1,'bare_code'
 return None,'insufficient_evidence'

def tracks(records):
 # Replay stamp is a logical comment anchor, not a screen coordinate.
 groups=defaultdict(list)
 for o in sorted(records,key=lambda x:(x.frame,x.y)):
  p=intent(o.text)
  if not p or o.quality<45:continue
  groups[(namekey(o.name),p[0],o.stamp)].append(o)
 # Weak alternative identities are suppressed only when their frames
 # coincide with a stronger identity at the same visual row.
 def support(v):return len({o.frame for o in v})
 ranked=sorted(groups.items(),key=lambda kv:-support(kv[1]))
 kept=[]
 for k,v in ranked:
  duplicate=False
  for kk,vv in kept:
   if support(vv)<3*support(v):continue
   if abs(k[2]-kk[2])>1:continue
   if k[0]!=kk[0] and k[1]!=kk[1]:continue
   byframe=defaultdict(list)
   for o in vv:byframe[o.frame].append(o.y)
   hits={o.frame for o in v if any(abs(o.y-y)<.025 for y in byframe[o.frame])}
   if len(hits)>=.8*support(v):duplicate=True;break
  if not duplicate:kept.append((k,v))
 return [{'key':k[:2],'items':v} for k,v in kept]

def finalize(records):
 out=[]; audit=[]
 for i,g in enumerate(tracks(records)):
  items=g['items']; q,status=resolve(items); ref=g['key'][1]
  name=Counter(o.name for o in items).most_common(1)[0][0]
  audit.append(dict(track=i,name=name,reference=ref,quantity=q,status=status,observations=[vars(o) for o in items]))
  if q is not None:
   text=f'{ref} {q}ခုယူ' if not ref.startswith('PRICE:') else f'{ref[6:]}ကျပ်{q}ခုယူ'
   out.append(RawComment(f'v30-{i}',name,min(o.time for o in items),text))
 return out,audit

def extract_with_audit(path,cfg):
 import cv2,pytesseract,hashlib
 from pytesseract import Output
 if cfg.executable:pytesseract.pytesseract.tesseract_cmd=cfg.executable
 cap=cv2.VideoCapture(str(path)); records=[]; cache={}
 try:
  fps=cap.get(cv2.CAP_PROP_FPS)
  if not cap.isOpened() or fps<=0:raise ValueError('Unreadable video')
  step=max(1,round(fps*min(cfg.interval_s,.5))); i=-1
  while cap.grab():
   i+=1
   if i%step:continue
   ok,f=cap.retrieve()
   if not ok:continue
   h,w=f.shape[:2]; a,b,c,d=cfg.roi; crop=f[int(b*h):int(d*h),int(a*w):int(c*w)]
   if not crop.size:continue
   gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); mask=cv2.inRange(crop,(175,175,175),(255,255,255))
   for variant in (255-gray,255-mask):
    scaled=cv2.resize(variant,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    lines=rows(pytesseract.image_to_data(scaled,lang=cfg.language,config='--psm 6',output_type=Output.DICT))
    for j,(head,y,hh,hq) in enumerate(lines[:-1]):
     m=HEADER.fullmatch(head)
     if not m:continue
     name=clean_name(m[1]); body,by,bh,bq=lines[j+1]
     if not valid_name(name) or HEADER.fullmatch(body) or not .35*hh<by-y<3.2*hh:continue
     stamp=int(m[2])*60+int(m[3]); quality=min(hq,bq)
     lo=max(0,int((by-bh*.9)/3)); hi=min(gray.shape[0],int((by+bh*.9)/3))
     if hi-lo<4:continue
     p=intent(body); visual=None
     if p and p[2]!='default' or (not p and re.search(r'[A-Za-z]\d{2,4}',body)):
      patch=255-mask[lo:hi]; key=hashlib.sha256(patch.tobytes()).digest()
      if key not in cache:
       img=cv2.resize(patch,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC)
       cache[key]=english_prefix(img)
       if len(cache)>512:cache.pop(next(iter(cache)))
      visual=cache[key]
     if p:records.append(Seen(i,i/fps,stamp,name,body,quality,by/scaled.shape[0],visual))
  out,audit=finalize(records)
  return out,dict(final_count=len(out),decisions=audit)
 finally:cap.release()

def build_orders(products,comments,conflicts=()):
 orders=[]; pending=[]; seen=set()
 for c in sorted(comments,key=lambda x:x['observed_sec']):
  p=intent(c['text']); ident=c['comment_id']
  if not p or ident in seen:continue
  seen.add(ident); ref,q,_=p
  if ref.startswith('PRICE:'):
   matches=[k for k,v in products.items() if v==int(ref[6:]) and k not in conflicts]
   if len(matches)!=1:pending.append(c);continue
   ref=matches[0]
  if ref not in products or ref in conflicts:pending.append(c);continue
  price=products[ref];orders.append(dict(**c,code=ref,quantity=q,unit_price=price,total_price=q*price))
 return orders,pending
