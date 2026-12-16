from v31_agent import *
def s(i,stamp,text,name='Buyer',y=.5,visual=None):return Seen(i,i*.5,stamp,name,text,90,y,visual)
assert resolve([s(1,0,'B22'),s(2,0,'B22')])[0]==1
assert resolve([s(1,0,'B22 2ခုယူ'),s(2,0,'B22 ၂ခုယူ')])[0]==2
assert resolve([s(1,0,'B22 290'),s(2,0,'B22 290')])[0] is None
assert resolve([s(1,0,'B22 1ခုယူ',visual=('B22',190)),s(2,0,'B22 1ခုယူ')])[0]==1
assert resolve([s(1,0,'B22 2ခုယူ'),s(2,0,'B22 7ခုယူ')])[0] is None
base=[s(i,2,'B22') for i in range(10,20)]
assert len(finalize(base+[s(12,3,'B22'),s(13,3,'B22')])[0])==1
assert len(finalize(base+[s(40,20,'B22'),s(41,20,'B22')])[0])==2
assert len(finalize(base+[s(12,2,'B22','Other',.8),s(13,2,'B22','Other',.8)])[0])==2
assert len(finalize(base+[s(12,2,'B22','uyer'),s(13,2,'B22','uyer')])[0])==1
assert intent('B22 မယူ') is None
c=[dict(comment_id='x',username='Buyer',text='9000ကျပ်2ဘူးယူ',observed_sec=1)]
assert build_orders({'A12':9000},c)[0][0]['total_price']==18000
assert not build_orders({'A12':9000,'B12':9000},c)[0]
print('12 regression checks passed')
