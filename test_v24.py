import json,sys
from v24_orders import *
assert codes('ကုဒ်နံပါတ်က ဒီ ဝမ်း တူး ပါ')=={'D12'}
assert codes('ဘီ တူး ဖော် ပါ')=={'B24'}
assert codes('စီ ဖိုက် စစ် ပါ')=={'C56'}
assert parse_order("I'll take two D12s")==('D12',2)
assert parse_order('D12 ဘယ်လောက်လဲ') is None
assert parse_order('D12 မယူတော့ဘူး') is None
if len(sys.argv)>1:
 r=json.load(open(sys.argv[1],encoding='utf-8'));p,c,e=registry(r['report']);o,u=build_orders(p,r['comments'],c);print(p);print(len(o),'orders',sum(x['total_price'] for x in o),'MMK',len(u),'unmatched');
print('6 assertions passed')
