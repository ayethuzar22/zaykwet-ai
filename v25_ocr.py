"""Replay OCR: isolate text from avatars, use timestamp anchored rows and frame voting."""
import re, unicodedata
from collections import defaultdict, Counter
from v23_ocr import OCRConfig, RawComment, extract_video_comments as legacy
from v23_orders import parse_order
HEADER=re.compile(r'^(.*?)\s*[·•.]?\s*(\d{1,3}):([0-5]\d)\s*$')
def clean_name(s):
 return unicodedata.normalize('NFC',s).strip(' \t=|~»«·•.,:;')
def valid_name(s):
 return len(s)>=3 and sum(c.isalpha() for c in s)>=3 and not any(c.isdigit() for c in s) and all(unicodedata.category(c)[0] in 'LM' or c in " -'’._" for c in s)
def rows(data):
 words=[]
 for i,s in enumerate(data['text']):
  if s.strip() and float(data['conf'][i])>=0:
   x,y,w,h=[int(data[k][i]) for k in ('left','top','width','height')];words.append((x,y+h/2,h,s,float(data['conf'][i])))
 groups=[]
 for w in sorted(words,key=lambda x:x[1]):
  g=next((g for g in groups if abs(g[0][1]-w[1])<.45*max(g[0][2],w[2])),None)
  if g is None:groups.append([w])
  else:g.append(w)
 return [(' '.join(w[3] for w in sorted(g)),g[0][1],max(w[2] for w in g),sum(w[4] for w in g)/len(g)) for g in groups]
def observations(lines):
 for i,(s,y,h,q) in enumerate(lines[:-1]):
  m=HEADER.fullmatch(s)
  if not m:continue
  name=clean_name(m[1]); parts=[]; quality=q; prev=y
  if not valid_name(name):continue
  for body,by,bh,bq in lines[i+1:i+4]:
   if HEADER.fullmatch(body) or not .35*h<by-prev<3.2*h:break
   parts.append(body);prev=by;quality=min(quality,bq)
  if not parts:continue
  # Prefer the full body; never fall back to bare code if suffix is unreadable.
  body=' '.join(parts)
  if parse_order(body):yield int(m[2])*60+int(m[3]),name,body,quality

def consolidate(records):
 groups=defaultdict(list)
 for frame,t,stamp,name,body,q in records:
  parsed=parse_order(body)
  if parsed and q>=45:groups[(stamp,parsed[0])].append((frame,t,name,body,q,parsed[1]))
 result=[]
 for (stamp,code),items in sorted(groups.items()):
  names=defaultdict(set)
  for frame,t,name,body,q,qty in items:names[name].add(frame)
  ranked=sorted(names,key=lambda n:len(names[n]),reverse=True)
  name=ranked[0]
  if len(names[name])<2 or (len(ranked)>1 and len(names[name])<=len(names[ranked[1]])):continue
  items=[v for v in items if v[2]==name]
  explicit=defaultdict(set)
  for frame,t,n,body,q,qty in items:
   if not re.fullmatch(r'[A-Za-z][0-9၀-၉]{2,4}',body.strip()):
    # Only actual numeric evidence counts as explicit quantity.
    if re.search(r'[0-9၀-၉]|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး|တစ်|ဆယ်|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b',re.sub(r'[A-Za-z][0-9၀-၉]{2,4}s?','',body,flags=re.I)):
     explicit[qty].add(frame)
  if explicit:
   if len(explicit)!=1:continue
   qty,frames=next(iter(explicit.items()))
   if len(frames)<2:continue
   eligible=[v for v in items if v[5]==qty and v[0] in frames]
  else:
   eligible=[v for v in items if v[5]==1]
   if len({v[0] for v in eligible})<2:continue
  best=max(eligible,key=lambda v:(len(v[3]),v[4]))
  result.append(RawComment(f'replay-{stamp}-{code}',name,min(v[1] for v in items),best[3]))
 return result

def merge(baseline, recovery):
 groups=defaultdict(list)
 for frame,t,stamp,name,body,q in recovery:
  p=parse_order(body)
  if p and q>=45:groups[(stamp,p[0],name)].append((frame,t,body,p[1]))
 out={c.comment_id:c for c in baseline}; audit=[]
 for (stamp,code,name),items in groups.items():
  ident=f'replay-{stamp}-{code}'; old=out.get(ident)
  votes=defaultdict(set)
  for frame,t,body,qty in items:votes[qty].add(frame)
  reason='insufficient_evidence'
  if old and old.buyer!=name:reason='identity_conflict'
  elif len({n for st,c,n in groups if st==stamp and c==code})>1 and not old:reason='identity_conflict'
  else:
   explicit={q:f for q,f in votes.items() if q>1}
   votes=explicit or votes
   if len(votes)!=1:
    audit.append(dict(stamp=stamp,code=code,name=name,status='quantity_conflict',observations=items));continue
   qty,frames=next(iter(votes.items()))
   if len(frames)>=2 and (not old or (qty>1 and parse_order(old.text)[1]==1)):
    best=max((v for v in items if v[3]==qty),key=lambda v:len(v[2]));out[ident]=RawComment(ident,name,old.timestamp if old else min(v[1] for v in items),best[2]);reason='upgraded' if old else 'recovered'
  audit.append(dict(stamp=stamp,code=code,name=name,status=reason,observations=items))
 return sorted(out.values(),key=lambda c:c.timestamp),audit

def extract_with_audit(path,cfg=None):
 import cv2,pytesseract
 from pytesseract import Output
 cfg=cfg or OCRConfig()
 if cfg.layout!='replay':raise ValueError('Timestamped replay required')
 if cfg.executable:pytesseract.pytesseract.tesseract_cmd=cfg.executable
 cap=cv2.VideoCapture(str(path)); records=[]; recovery=[]; attempts=[]; cache={}
 try:
  fps=cap.get(cv2.CAP_PROP_FPS)
  if not cap.isOpened() or fps<=0:raise ValueError('Unreadable video')
  step=max(1,round(fps*min(cfg.interval_s,.5)));i=-1
  while cap.grab():
   i+=1
   if i%step:continue
   ok,f=cap.retrieve()
   if not ok:continue
   h,w=f.shape[:2];a,b,c,d=cfg.roi; crop=f[int(b*h):int(d*h),int(a*w):int(c*w)]
   if not crop.size:continue
   gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);mask=cv2.inRange(crop,(175,175,175),(255,255,255))
   headers={}
   for idx,variant in enumerate((255-gray,255-mask)):
    scaled=cv2.resize(variant,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC if idx==0 else cv2.INTER_NEAREST)
    # Match V26 preprocessing exactly for the baseline.
    data=pytesseract.image_to_data(scaled,lang=cfg.language,config='--psm 6',output_type=Output.DICT);lines=rows(data)
    for stamp,name,body,q in observations(lines):records.append((i,i/fps,stamp,name,body,q))
    for j,(text,y,hh,q) in enumerate(lines[:-1]):
     m=HEADER.fullmatch(text)
     if not m or q<45 or not valid_name(clean_name(m[1])):continue
     body,by,bh,bq=lines[j+1]
     if HEADER.fullmatch(body) or not .35*hh<by-y<3.2*hh:continue
     stamp=int(m[2])*60+int(m[3]);name=clean_name(m[1]);p=parse_order(body)
     if p and p[1]>1:continue
     if not re.search(r'[A-Za-z][0-9၀-၉]{2,4}',body):continue
     headers[(stamp,name)]=(by/3,bh/3,body)
   for (stamp,name),(y,hh,body) in headers.items():
    lo=max(0,int(y-hh*.85));hi=min(gray.shape[0],int(y+hh*.85))
    if hi-lo<4:continue
    import hashlib
    patch=gray[lo:hi]; key=hashlib.sha256(patch.tobytes()).digest()
    if key not in cache:
     texts=[]
     for v in (255-mask[lo:hi],255-patch):
      v=cv2.resize(v,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC)
      text=pytesseract.image_to_string(v,lang='mya+eng',config='--psm 7').strip()
      if text:texts.append(text)
     cache[key]=texts
     if len(cache)>512:cache.pop(next(iter(cache)))
    for text in cache[key]:
     attempts.append(dict(frame=i,stamp=stamp,name=name,baseline=body,retry=text))
     p=parse_order(text)
     if p and (not parse_order(body) or p[0]==parse_order(body)[0]):recovery.append((i,i/fps,stamp,name,text,60))
  baseline=consolidate(records); result,audit=merge(baseline,recovery+records)
  return result,dict(baseline_count=len(baseline),final_count=len(result),decisions=audit,retries=attempts)
 finally:cap.release()
