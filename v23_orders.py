import re, sqlite3, unicodedata
from engine import extract, number, norm
LETTERS={'အေ':'A','ဘီ':'B','စီ':'C','ဒီ':'D','အီး':'E','အက်ဖ်':'F','ဂျီ':'G','အိတ်ချ်':'H','အိုင်':'I','ဂျေ':'J','ကေ':'K','အယ်လ်':'L','အမ်':'M','အန်':'N','အို':'O','ပီ':'P','ကျူ':'Q','အာ':'R','အက်စ်':'S','တီ':'T','ယူ':'U','ဗီ':'V','ဒဗလျူ':'W','အိတ်စ်':'X','ဝိုင်':'Y','ဇက်':'Z'}
DIG={'သုည':'0','တစ်':'1','နှစ်':'2','သုံး':'3','လေး':'4','ငါး':'5','ခြောက်':'6','ခုနစ်':'7','ခုနှစ်':'7','ရှစ်':'8','ကိုး':'9'}
alt=lambda xs:'(?:'+'|'.join(sorted(map(re.escape,xs),key=len,reverse=True))+')'
CODE=re.compile(r'(?<![A-Z0-9])[A-Z][0-9]{2,4}(?![A-Z0-9])',re.I)
CUE=r'(?:ကုဒ်နံပါတ်|ကုဒ်|code)(?:ကတော့|က|မှာ|နံပါတ်|is|[:：])*'
def seller_codes(text):
 s=norm(text); out=set(m.group().upper() for m in CODE.finditer(s))
 for m in re.finditer(CUE+f'({alt(LETTERS)})((?:{alt(DIG)}){{2,4}})(?=ပါ|ဖြစ်|$)',s,re.I):
  out.add(LETTERS[m[1]]+''.join(DIG[x] for x in re.findall(alt(DIG),m[2])))
 return out

def registry(report):
 products={}; conflicts=set(); evidence=[]
 for i,seg in enumerate(report['segments']):
  codes=seller_codes(seg['text']); prices={x['value'] for x in report['entities'] if x['type']=='PRICE' and x.get('segment',x.get('segment_index'))==i and x.get('status') not in ('unresolved_boundary','cue_only') and (x.get('rule')=='currency' or 'ကျပ်' in x.get('evidence',''))}
  if len(codes)!=1 or len(prices)!=1:continue
  code=next(iter(codes)); price=next(iter(prices)); evidence.append(dict(code=code,price=price,start=seg['start_sec'],end=seg['end_sec'],text=seg['text']))
  if code in products and products[code]!=price:conflicts.add(code)
  products[code]=price
 return {k:v for k,v in products.items() if k not in conflicts},sorted(conflicts),evidence

def parse_order(text):
 s=unicodedata.normalize('NFKC',text).translate(str.maketrans('၀၁၂၃၄၅၆၇၈၉','0123456789')).strip().lower().replace('’',"'")
 if re.search(r'မ\s*ယူ|cancel|ဖျက်|\?|ဘယ်လောက်|ရှိလား|ရလား|price|\bnot\b',s):return None
 matches=list(re.finditer(r'(?<![a-z0-9])([a-z][0-9]{2,4})s?(?![a-z0-9])',s))
 if len(matches)!=1:return None
 m=matches[0]; code=m[1].upper(); rest=s[:m.start()]+' '+s[m.end():]
 rest=re.sub(r"\b(?:i'll take|i will take|i want|take|order|please)\b|ယူပေးပါ|ယူချင်ပါတယ်|ယူပါမယ်|ယူမယ်|ယူပါ|ယူ|လိုချင်ပါတယ်",'',rest).strip()
 rest=re.sub(r'\s+','',rest)
 if not rest:return code,1
 rest=re.sub(r'^(?:x|×)','',rest);rest=re.sub(r'(?:ခု|လုံး|ထည်|အိတ်|ဘူး|စုံ|ထုပ်|ချောင်း|တွဲ|pcs|items)$','',rest)
 words=dict(zip(['one','two','three','four','five','six','seven','eight','nine','ten'],range(1,11)))
 qty=words.get(rest) if rest in words else number(rest)
 return (code,qty) if isinstance(qty,int) and 1<=qty<=999 else None

def build_orders(products,comments,conflicts=()):
 orders=[]; unresolved=[]; seen=set()
 for c in comments:
  if not c['username'].strip() or not c['comment_id'] or c['comment_id'] in seen:continue
  seen.add(c['comment_id']); parsed=parse_order(c['text'])
  if not parsed:continue
  code,qty=parsed
  if code not in products or code in conflicts:unresolved.append(dict(**c,code=code,reason='unknown_or_conflicting_price'));continue
  price=products[code];orders.append(dict(**c,code=code,quantity=qty,unit_price=price,total_price=qty*price))
 return orders,unresolved

def save(db,session,products,orders):
 with sqlite3.connect(db) as con:
  con.executescript('CREATE TABLE IF NOT EXISTS products(session TEXT, code TEXT, price INTEGER, PRIMARY KEY(session,code)); CREATE TABLE IF NOT EXISTS orders(session TEXT, comment_id TEXT, username TEXT, code TEXT, quantity INTEGER, unit_price INTEGER, total_price INTEGER, PRIMARY KEY(session,comment_id));')
  con.execute('DELETE FROM products WHERE session=?',(session,));con.execute('DELETE FROM orders WHERE session=?',(session,))
  con.executemany('INSERT INTO products VALUES(?,?,?)',[(session,k,v) for k,v in products.items()]);con.executemany('INSERT INTO orders VALUES(?,?,?,?,?,?,?)',[(session,*[o[k] for k in ('comment_id','username','code','quantity','unit_price','total_price')]) for o in orders])
