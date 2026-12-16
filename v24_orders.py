import re, csv, io
from collections import defaultdict
from engine import norm
from v23_orders import LETTERS,DIG,alt,parse_order,save
DIG={**DIG,**dict(zip('ဇီးရိုး ဝမ်း တူး သရီး ဖော ဖော် ဖိုက် ဖိုင် စစ် ဆစ် ဆဲဗင်း အိတ် နိုင်း'.split(),'0123445566789'))}
# Aliases are phonetic vocabulary, not product-specific mappings.
PAT=re.compile(r'('+alt(LETTERS)+r')((?:'+alt(DIG)+r'){2,4})(?=ပါ|ဖြစ်|လို့|တို့|$)')
LITERAL=re.compile(r'(?<![A-Za-z0-9])[A-Za-z][0-9]{2,4}(?![A-Za-z0-9])')
def codes(text):
 s=norm(text); out={m.group().upper() for m in LITERAL.finditer(s)}
 for m in PAT.finditer(s):
  out.add(LETTERS[m[1]]+''.join(DIG[x] for x in re.findall(alt(DIG),m[2])))
 return out

def registry(report):
 votes=defaultdict(lambda:defaultdict(set)); evidence=[]; active=None; last=-1e9
 by=defaultdict(set)
 for e in report['entities']:
  if e['type']=='PRICE' and e.get('status') in ('explicit_currency','retry_agreement') and e.get('rule')=='currency' and type(e['value']) is int and e['value']>0:
   by[e.get('segment',e.get('segment_index'))].add(e['value'])
 for i,s in enumerate(report['segments']):
  c=codes(s['text']); p=by[i]; t=s['start_sec']
  if len(c)>1: active=None; continue
  if c: active=next(iter(c));last=s['end_sec']
  if not active or t-last>20 or len(p)!=1:continue
  price=next(iter(p)); votes[active][price].add(i);evidence.append(dict(code=active,price=price,segment=i,start=s['start_sec'],end=s['end_sec']))
 products={}; conflicts=[]
 for c,v in votes.items():
  if len(v)!=1:conflicts.append(c);continue
  p,segments=next(iter(v.items()))
  # Require at least one direct same-chunk code/price observation.
  if any(c in codes(report['segments'][i]['text']) for i in segments):products[c]=p
 return products,conflicts,evidence

def build_orders(products,comments,conflicts=()):
 orders=[];pending=[];seen=set()
 for c in sorted(comments,key=lambda x:x['observed_sec']):
  p=parse_order(c['text']); name=c['username'].strip(); ident=c['comment_id']
  if not p or not name or not ident or ident in seen:continue
  seen.add(ident);code,qty=p
  if code not in products or code in conflicts:pending.append(c);continue
  price=products[code];orders.append(dict(**c,code=code,quantity=qty,unit_price=price,total_price=qty*price))
 return orders,pending

def csv_bytes(orders):
 b=io.StringIO();w=csv.DictWriter(b,fieldnames=['username','code','quantity','unit_price','total_price'],extrasaction='ignore');w.writeheader();w.writerows(orders);return b.getvalue().encode('utf-8-sig')
