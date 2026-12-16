from v23_orders import *
for text,expected in [('A12',('A12',1)),("I'll take A12",('A12',1)),("I'll take two A12s",('A12',2)),('A12 နှစ်ခုယူမယ်',('A12',2)),('A12 ၂ခု',('A12',2)),('A12 ဘယ်လောက်လဲ',None),('A12 မယူတော့ဘူး',None),('A12 B13',None)]:assert parse_order(text)==expected,(text,parse_order(text))
assert seller_codes('ကုဒ်နံပါတ်က အေ တစ် နှစ် ပါ')=={'A12'}
r={'segments':[{'text':'ကုဒ် A12 ပါ နှစ်ထောင်ငါးရာကျပ်','start_sec':0,'end_sec':12}],'entities':[{'type':'PRICE','value':2500,'segment':0,'rule':'currency'}]};p,c,e=registry(r);assert p=={'A12':2500};o,u=build_orders(p,[dict(comment_id='1',username='Su',text="I'll take two A12s"),dict(comment_id='1',username='Su',text='A12'),dict(comment_id='2',username='May',text='B13')]);assert len(o)==1 and o[0]['total_price']==5000 and len(u)==1
print('11 checks passed')
