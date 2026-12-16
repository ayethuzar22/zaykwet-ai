from v23_orders import parse_order
from v25_ocr import consolidate,observations
from v24_orders import registry,build_orders
import json
for text,expected in [('B12 ၂ခုယူ',('B12',2)),('B12 ၂ဘူးယူ',('B12',2)),('B12 နှစ်ခုယူမယ်',('B12',2)),('B12',('B12',1)),("I'll take two B12s",('B12',2)),('B12 မယူတော့ဘူး',None),('B12 ဘယ်လောက်လဲ',None),('B12 0ခုယူ',None),('B12 C12',None)]:assert parse_order(text)==expected,(text,parse_order(text))
assert list(observations([('Aye Thu Zar · 3:11',10,20,90),('D14 ၂ခုယူ',40,20,90)]))[0][:3]==(191,'Aye Thu Zar','D14 ၂ခုယူ')
r=consolidate([(1,1,191,'Aye Thu Zar','D14 ၂ခုယူ',90),(2,2,191,'Aye Thu Zar','D14 ၂ခုယူ',90),(3,3,191,'ye far','D14',60),(4,4,192,'Aye Thu Zar','D14',90),(5,5,192,'Aye Thu Zar','D14',90)])
assert len(r)==2 and parse_order(r[0].text)==('D14',2)
assert not consolidate([(1,1,191,'Aye Thu Zar','D14',90),(1,1,191,'Aye Thu Zar','D14',90)])
print('12 checks passed')
