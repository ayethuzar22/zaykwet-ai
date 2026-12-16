from v26_ocr import observations,consolidate
from v23_orders import parse_order
from v24_orders import build_orders
for text in ['B12 ၂ခုယူ','B12 နှစ်ခုယူမယ်',"I'll take two B12s"]:assert parse_order(text)==('B12',2)
lines=[('New Buyer 1:20',10,10,90),('B12',22,10,90),('၂ခုယူ',34,10,90)]
assert list(observations(lines))[0][2]=='B12 ၂ခုယူ'
r=[(i,i,80,'New Buyer','B12',90) for i in range(5)]+[(5,5,80,'New Buyer','B12 ၂ခုယူ',90),(6,6,80,'New Buyer','B12 ၂ခုယူ',90)]
c=consolidate(r);assert len(c)==1 and parse_order(c[0].text)==('B12',2)
assert not consolidate(r[:-1])
assert not consolidate(r+[(7,7,80,'New Buyer','B12 ၃ခုယူ',90)])
o,_=build_orders({'B12':2500},[dict(comment_id=c[0].comment_id,username=c[0].buyer,text=c[0].text,observed_sec=5)])
assert o[0]['total_price']==5000
print('8 checks passed')
