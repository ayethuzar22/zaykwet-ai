"""Strict code-only order matching; prices supplied by automatic speech events."""
import re, unicodedata, json, argparse
from pathlib import Path
DIGITS=str.maketrans('၀၁၂၃၄၅၆၇၈၉','0123456789')
CODE=re.compile(r'(?<![A-Z0-9])[A-Z][0-9]{2,4}(?![A-Z0-9])')
WORDS={'တစ်':1,'နှစ်':2,'သုံး':3,'လေး':4,'ငါး':5,'ခြောက်':6,'ခုနစ်':7,'ရှစ်':8,'ကိုး':9}
def norm(s): return unicodedata.normalize('NFKC',s).translate(DIGITS).upper().strip()
def parse(comment):
    s=norm(comment); codes=CODE.findall(s)
    if any(x in s for x in ('မယူ','CANCEL','ဖျက်')): return None,None,'CANCELLATION'
    if any(x in s for x in ('ဘယ်လောက်','ရှိလား','ရလား','?','PRICE')): return None,None,'INQUIRY'
    if len(codes)!=1:return None,None,'CODE_REQUIRED' if not codes else 'AMBIGUOUS_CODE'
    rest=CODE.sub('',s).strip();rest=re.sub(r'ယူမယ်|ယူပါမယ်|ယူပါ|ယူ|လိုချင်ပါတယ်|ORDER','',rest).strip()
    if not rest:return codes[0],1,'ORDER'
    m=re.fullmatch(r'(?:X\s*)?(\d+)\s*(?:ခု|လုံး|ထည်|အိတ်|PCS)?',rest)
    if m:q=int(m[1])
    else:
        m=re.fullmatch(r'('+'|'.join(WORDS)+r')\s*(?:ခု|လုံး|ထည်|အိတ်)',rest)
        if not m:return codes[0],None,'UNSUPPORTED_COMMENT'
        q=WORDS[m[1]]
    return (codes[0],q,'ORDER') if 1<=q<=999 else (codes[0],None,'INVALID_QUANTITY')
def match(comments,products):
    catalog={}; conflicts=set()
    for p in products:
        c=norm(p['code']);v=p.get('price')
        if not CODE.fullmatch(c):continue
        if c in catalog and catalog[c]!=v:conflicts.add(c)
        catalog[c]=v
    seen=set();out=[]
    for r in comments:
        cid=r.get('comment_id');c,q,status=parse(r['text']);v=None
        if not cid:status='COMMENT_ID_REQUIRED'
        elif cid in seen:continue
        else:seen.add(cid)
        if status=='ORDER':
            if c in conflicts:status='CODE_CONFLICT'
            elif c not in catalog:status='UNKNOWN_CODE'
            elif type(catalog[c]) is not int or catalog[c]<=0:status='PRICE_UNRESOLVED'
            else:v=catalog[c];status='EXPERIMENTAL_MATCH'
        out.append(dict(comment_id=cid,customer=r.get('customer'),code=c,quantity=q,unit_price=v,total=v*q if v is not None else None,status=status))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--comments',required=True);p.add_argument('--products',required=True);p.add_argument('--out',default='code_orders.json');a=p.parse_args();load=lambda f:json.loads(Path(f).read_text(encoding='utf-8-sig'));Path(a.out).write_text(json.dumps(match(load(a.comments),load(a.products)),ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
