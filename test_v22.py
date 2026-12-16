from engine import number,extract
for s,v in [('နှစ်ထောင်ငါးရာ',2500),('သုံး ထောင့် ငါး ရာ',3500),('တစ်သောင်းခွဲ',15000),('၂၅၇၅၀',25750),('တ',None),('ငါးရာ',500)]:assert number(s)==v,(s,number(s))
for s,v in [('နှစ်ထောင်ငါးရာကျပ်',2500),('ငါးရာကျပ်',500),('ဈေးနှုန်းကတစ်ထောင်ပါ',1000)]:assert any(x['value']==v and x['type']=='PRICE' for x in extract(s)),s
assert not extract('ဈေးနှုန်းကတ');assert extract('သုံးခု')[0]['type']=='QUANTITY'
print('11 checks passed')
