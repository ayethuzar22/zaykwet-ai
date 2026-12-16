"""Bounded semantic recovery for replay video; no recording-specific values."""
from v30_agent import Seen, intent, namekey, build_orders, HEADER, clean_name, valid_name, rows, RawComment
from collections import defaultdict, Counter
from difflib import SequenceMatcher
from dataclasses import replace
import hashlib

def support(items): return len({o.frame for o in items})

def tracks(records):
    groups=defaultdict(list)
    for o in records:
        p=intent(o.text)
        if p and o.quality>=45: groups[(namekey(o.name),p[0],o.stamp)].append(o)
    kept=[]
    for k,v in sorted(groups.items(),key=lambda kv:-support(kv[1])):
        matches=[]
        for g in kept:
            kk,w=g['key'],g['items']
            if support(w)<3*support(v): continue
            same_name=k[0]==kk[0]; same_ref=k[1]==kk[1]; same_stamp=k[2]==kk[2]
            similar=SequenceMatcher(None,k[0],kk[0]).ratio()>=.8
            if not ((same_name and same_ref and abs(k[2]-kk[2])<=1) or (same_ref and same_stamp and similar) or (same_name and same_stamp)): continue
            hits={o.frame for o in v if any(abs(o.time-z.time)<=4.0 and abs(o.y-z.y)<.025 for z in w)}
            # Do not merge distinct simultaneously visible rows.
            if any(o.frame==z.frame and abs(o.y-z.y)>.08 for o in v for z in w): continue
            if len(hits)>=.8*support(v): matches.append(g)
        if len(matches)==1:
            matches[0]['aliases'].extend(v)
        else: kept.append(dict(key=k,items=v,aliases=[]))
    return kept

def resolve(items):
    explicit=defaultdict(set); defaults=set(); weak=set()
    for o in items:
        p=intent(o.text)
        if not p: continue
        _,q,kind=p
        if kind=='explicit': explicit[q].add(o.frame)
        elif kind=='default': defaults.add(o.frame)
        else: weak.add(o.frame)
    # English whole-line numeric suffix is not independent digit evidence.
    if len(explicit)==1:
        q,frames=next(iter(explicit.items()))
        if len(frames)>=2:return q,'semantic_agreement'
    if explicit or weak:return None,'needs_recovery'
    if len(defaults)>=2:return 1,'bare_code'
    return None,'insufficient_evidence'

def finalize(records,recover=None):
    out=[]; audit=[]
    for g in tracks(records):
        k=g['key']; items=g['items']; ref=k[1]
        q,status=resolve(items); retries=[]
        if recover and status=='needs_recovery':
            retries=recover(items,ref)
            q,status=resolve(items+retries)
        name=Counter(o.name for o in items).most_common(1)[0][0]
        ident=hashlib.sha256(repr(k).encode()).hexdigest()[:24]
        audit.append(dict(comment_id=ident,name=name,reference=ref,stamp=k[2],quantity=q,status=status,observations=[vars(o) for o in items],aliases=[vars(o) for o in g['aliases']],retries=[vars(o) for o in retries]))
        if q is not None:
            text=f'{ref} {q}ခုယူ' if not ref.startswith('PRICE:') else f'{ref[6:]}ကျပ်{q}ခုယူ'
            out.append(RawComment(ident,name,min(o.time for o in items),text))
    return out,audit

def isolated_prefix(mask,ref):
    import cv2,pytesseract
    import numpy as np,re
    if ref.startswith('PRICE:'):return None
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    glyphs=sorted([tuple(map(int,s)) for s in stats[1:] if s[3]>=max(5,mask.shape[0]*.25) and s[4]>=12])
    n=len(ref)
    if len(glyphs)<=n:return None
    prefix=glyphs[:n]; x,y,w,h=glyphs[n][:4]
    height=float(np.median([g[3] for g in prefix]))
    gap=x-prefix[-1][0]-prefix[-1][2]
    if gap<.3*height or not .8*height<=h<=1.3*height:return None
    # Only isolated single glyphs; never truncate a multi-digit quantity.
    if len(glyphs)<=n+1 or glyphs[n+1][3]>=.8*height:return None
    def read(box,whitelist,psm):
        x,y,w,h=box; im=255-mask[y:y+h,x:x+w];im=cv2.resize(im,None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC);im=cv2.copyMakeBorder(im,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
        return pytesseract.image_to_string(im,lang='eng',config=f'--psm {psm} -c tessedit_char_whitelist={whitelist}',timeout=15).strip()
    x0=min(g[0] for g in prefix); y0=min(g[1] for g in prefix); x1=max(g[0]+g[2] for g in prefix); y1=max(g[1]+g[3] for g in prefix)
    if read((x0,y0,x1-x0,y1-y0),'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',7)!=ref:return None
    q=read((x,y,w,h),'0123456789',10)
    return int(q) if re.fullmatch('[1-9]',q) else None

def video_recovery(path,cfg):
    import cv2,pytesseract
    def recover(items,ref):
        cap=cv2.VideoCapture(str(path)); result=[]
        try:
            selected={}
            for o in sorted(items,key=lambda o:-o.quality):selected.setdefault(o.frame,o)
            for o in list(selected.values())[:6]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,o.frame); ok,f=cap.read()
                if not ok:continue
                h,w=f.shape[:2]; a,b,c,d=cfg.roi; crop=f[int(b*h):int(d*h),int(a*w):int(c*w)]
                y=int(o.y*len(crop)); half=max(5,round(len(crop)*.045)); patch=crop[max(0,y-half):y+half]
                if not patch.size:continue
                gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY); mask=cv2.inRange(patch,(175,175,175),(255,255,255))
                q=isolated_prefix(mask,ref)
                semantic={p[1] for z in items if (p:=intent(z.text)) and p[2]=='explicit'}
                if q in semantic:result.append(replace(o,text=f'{ref} {q}ခုယူ',visual=(ref,q)))
                for img in (255-mask,255-gray,255-mask[:,:max(1,int(mask.shape[1]*.5))]):
                    img=cv2.resize(img,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC)
                    s=pytesseract.image_to_string(img,lang='mya+eng',config='--psm 7',timeout=15).strip()
                    p=intent(s)
                    if p and p[0]==ref and p[2]=='explicit':result.append(replace(o,text=s,visual=None))
        finally:cap.release()
        return result
    return recover

def extract_with_audit(path,cfg,progress=None):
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
     if p:records.append(Seen(i,i/fps,stamp,name,body,quality,by/scaled.shape[0],visual))
   if progress:progress(min(0.95,i/max(1,cap.get(cv2.CAP_PROP_FRAME_COUNT))))
  out,audit=finalize(records,video_recovery(path,cfg))
  if progress:progress(1.0)
  return out,dict(final_count=len(out),decisions=audit)
 finally:cap.release()

