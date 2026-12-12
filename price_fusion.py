"""Offline evidence fusion. No expected values enter recognition."""
import argparse,json,math,re
from pathlib import Path

def overlap(a,b):
    return max(0,min(a['frame_end'],b['frame_end'])-max(a['frame_start'],b['frame_start']))

def rank(candidates, slack=.35):
    # Suppress a substring only if a longer, acoustically competitive phrase covers it.
    out=[]
    for a in candidates:
        if any(a['phrase']!=b['phrase'] and a['phrase'] in b['phrase'] and b['score']>=a['score']-slack and overlap(a,b)>=.9*(a['frame_end']-a['frame_start']) for b in candidates): continue
        out.append(a)
    return sorted(out,key=lambda x:-x['score'])

def fuse(spot,commerce):
    rows=[]
    for w in spot['windows']:
        ranked=rank(w['candidates']); best=ranked[0] if ranked else None
        evidence=[]
        if best:
            for s in commerce.get('segments',[]):
                if min(w['end'],s['end'])<=max(w['start'],s['start']): continue
                if not re.search('ဈေးနှုန်း|ဈျေးနှုန်း|စျေးနှုန်း|ဆေးနှုန်း',s.get('general','')+' '+s.get('numerical','')): continue
                cs=sorted(s.get('candidates',[]),key=lambda c:-c['score'])
                if len(cs)<2 or s.get('baseline_score') is None: continue
                c=cs[0]; margin=c['score']-cs[1]['score']; penalty=s['baseline_score']-c['score']
                if c['price']==best['price'] and margin>=5 and penalty<=5 and c.get('edit_cost',1)<=.35 and best['score']>=-1.2:
                    evidence.append({'price':c['price'],'margin':margin,'penalty':penalty})
        rows.append({'start':w['start'],'end':w['end'],'ranked':ranked,'evidence':evidence,'experimental_price':best['price'] if evidence else None})
    return {'windows':rows,'experimental_prices':sorted({r['experimental_price'] for r in rows if r['experimental_price'] is not None}),'calibrated':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--spot',required=True);p.add_argument('--commerce');p.add_argument('--expected',nargs='*',type=int);p.add_argument('--out',default='fusion.json');a=p.parse_args()
    load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    d=fuse(load(a.spot),load(a.commerce) if a.commerce else {})
    if a.expected is not None:
        g=set(a.expected);r=set(d['experimental_prices']);t=len(g&r);d['evaluation']={'recall':t/len(g) if g else None,'precision':t/len(r) if r else None,'f1':2*t/(len(g)+len(r)) if g or r else None}
    Path(a.out).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');print('Experimental prices:',d['experimental_prices']);print('Saved:',a.out)
if __name__=='__main__':main()
