from v29_agent import *
assert intent('B22')==('B22',1,'default')
assert intent('B22 ၂ခုယူမယ်')==('B22',2,'explicit')
assert intent('B22 290')==('B22',290,'weak')
assert intent('9000ကျပ်2ဘူးယူ')==('PRICE:9000',2,'explicit')
assert intent('B22 မယူ') is None
a=[Seen(i,i*.5,0,'Buyer','A12 ၇ခုယူ',80,.5,('A12',2)) for i in range(2)]
assert resolve(a)==(2,'visual_agreement')
assert resolve([Seen(0,0,0,'Buyer','A12 290',80,.5)])[0] is None
assert resolve(a+[Seen(2,1,0,'Buyer','A12 ၇ခုယူ',80,.5,('A12',7))])[0] is None
out,_=finalize(a); assert len(out)==1 and parse_order(out[0].text)==('A12',2)
c=[dict(comment_id='x',username='Buyer',text='9000ကျပ်2ဘူးယူ',observed_sec=1)]
assert build_orders({'A12':9000},c)[0][0]['total_price']==18000
assert not build_orders({'A12':9000,'B12':9000},c)[0]
print('11 checks passed')
