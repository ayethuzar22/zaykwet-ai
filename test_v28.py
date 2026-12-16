from v28_ocr import merge,RawComment
from v23_orders import parse_order
assert parse_order('B22')==('B22',1)
assert parse_order('B22 ၂ခုယူမယ်')==('B22',2)
b=[RawComment('replay-10-B22','Test User',12,'B22')]
r=[(i,12+i,10,'Test User','B22 ၂ခုယူမယ်',80) for i in (1,2)]
assert len(merge(b,[])[0])==1
assert parse_order(merge(b,r)[0][0].text)==('B22',2)
assert parse_order(merge(b,r[:1])[0][0].text)==('B22',1)
assert len(merge([],r)[0])==1
assert parse_order(merge(b,r+[(3,15,10,'Test User','B22 3ခုယူ',80)])[0][0].text)==('B22',1)
print('7 checks passed')
