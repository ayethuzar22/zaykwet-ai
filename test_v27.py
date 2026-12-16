from v27_ocr import choose
from v23_orders import parse_order
assert parse_order('A12 2ခုယူ')==('A12',2)
assert parse_order('B12 ၂ခုယူ')==('B12',2)
def rec(i,b):return dict(frame=i,time=i,stamp=54,name='Aye Thu Zar',body=b)
for bodies,expected in [(['A12','A12','A12 2ခုယူ','A12 2ခုယူ'],2),(['A12','A12'],1),(['A12','A12','A12 2ခုယူ'],None),(['A12','A12','A12 unreadable'],None),(['A12 2ခုယူ','A12 2ခုယူ','A12 3ခုယူ'],None)]:
 out,audit=choose([rec(i,b) for i,b in enumerate(bodies)])
 assert (parse_order(out[0].text)[1] if out else None)==expected
print('7 checks passed')
