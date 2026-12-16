"""Targeted comment-body OCR with independent header detection and audit."""
import re, json
from collections import defaultdict
from v26_ocr import rows, HEADER, clean_name, valid_name
from v23_ocr import OCRConfig, RawComment
from v23_orders import parse_order

def choose(records):
 groups=defaultdict(list)
 for r in records: groups[r['stamp']].append(r)
 out=[]; audit=[]
 for stamp,rs in sorted(groups.items()):
  names=defaultdict(set)
  for r in rs:names[r['name']].add(r['frame'])
  ranked=sorted(names,key=lambda n:len(names[n]),reverse=True)
  name=ranked[0]; rr=[r for r in rs if r['name']==name]
  votes=defaultdict(set); explicit=defaultdict(set)
  for r in rr:
   p=parse_order(r['body'])
   if p:
    votes[p].add(r['frame'])
    if p[1]>1:explicit[p].add(r['frame'])
  reason='unresolved'; selected=None
  if len(names[name])>=2 and (len(ranked)==1 or len(names[name])>len(names[ranked[1]])):
   pool=explicit or votes
   if len(pool)==1:
    p,frames=next(iter(pool.items()))
    if len(frames)>=2:
     # Never default to one if a longer unreadable code-bearing body exists.
     suspicious=any(not parse_order(r['body']) and re.search(r'(?i)\b'+re.escape(p[0])+r'\b',r['body']) for r in rr)
     if p[1]>1 or not suspicious:
      selected=p;reason='accepted'
      best=max((r for r in rr if parse_order(r['body'])==p),key=lambda r:len(r['body']))
      out.append(RawComment(f'replay-{stamp}-{p[0]}',name,min(r['time'] for r in rr),best['body']))
  audit.append(dict(stamp=stamp,name=name,status=reason,selected=selected,observations=rs))
 return out,audit

def extract_with_audit(path,cfg=None):
 import cv2,pytesseract
 from pytesseract import Output
 cfg=cfg or OCRConfig(); records=[]
 if cfg.executable:pytesseract.pytesseract.tesseract_cmd=cfg.executable
 cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS)
 if not cap.isOpened() or fps<=0:cap.release();raise ValueError('Unreadable video')
 step=max(1,round(fps*.5));i=-1
 try:
  while cap.grab():
   i+=1
   if i%step:continue
   ok,f=cap.retrieve()
   if not ok:continue
   h,w=f.shape[:2];a,b,c,d=cfg.roi;crop=f[int(b*h):int(d*h),int(a*w):int(c*w)]
   if not crop.size:continue
   gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
   mask=cv2.inRange(crop,(175,175,175),(255,255,255))
   headers={}
   for v in (255-gray,255-mask):
    scaled=cv2.resize(v,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    data=pytesseract.image_to_data(scaled,lang='eng',config='--psm 6',output_type=Output.DICT)
    for s,y,hh,q in rows(data):
     m=HEADER.fullmatch(s)
     if m and valid_name(clean_name(m[1])) and q>=45:
      stamp=int(m[2])*60+int(m[3]);name=clean_name(m[1]);headers[(stamp,name,round(y/12))]=(y/3,hh/3,q)
   for (stamp,name,_),(y,hh,q) in headers.items():
    # Body starts immediately below header. Stop before next detected header.
    lo=max(0,int(y+hh*.55));hi=min(gray.shape[0],int(y+hh*2.8))
    next_y=[v[0]-v[1]*.6 for v in headers.values() if v[0]>y+hh*1.5]
    if next_y:hi=min(hi,int(min(next_y)))
    if hi-lo<5:continue
    body=gray[lo:hi,:];white=mask[lo:hi,:]
    for v in (255-white,255-gray[lo:hi,:]):
     v=cv2.resize(v,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC)
     text=pytesseract.image_to_string(v,lang='mya+eng',config='--psm 7').strip()
     if text:records.append(dict(frame=i,time=i/fps,stamp=stamp,name=name,body=text))
  return choose(records)
 finally:cap.release()
