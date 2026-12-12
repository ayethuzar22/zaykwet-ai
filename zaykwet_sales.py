"""Conservative single-product pricing and quantity extraction."""
import re
from zaykwet_comments import normalize_comment
from zaykwet_extract import extract_prices

NUM = {'တစ်':1,'နှစ်':2,'သုံး':3,'လေး':4,'ငါး':5,'ခြောက်':6,'ခုနစ်':7,'ရှစ်':8,'ကိုး':9,'ဆယ်':10,'one':1,'two':2,'three':3}
PAT = r'(\d+|'+ '|'.join(NUM) + r')\s*(?:ခု|လုံး|ထည်|အိတ်|ဘူး|pcs?\b|pieces?\b|items?\b)'
def quantity(text):
    norm = normalize_comment(text)[0]
    matches = re.findall(PAT, norm)
    matches += re.findall(r'(?:^|\s)(?:x\s*(\d+)|(\d+)\s*x)(?:$|\s)', norm) and [next(x for x in pair if x) for pair in re.findall(r'(?:^|\s)(?:x\s*(\d+)|(\d+)\s*x)(?:$|\s)', norm)]
    vals = {int(x) if x.isdecimal() else NUM[x] for x in matches}
    if len(vals)==1 and 1<=next(iter(vals))<=999:
        return next(iter(vals)), False
    return 1, bool(vals) or bool(re.search(r'(?<![a-z0-9])\d+(?![a-z0-9])', norm))

def speech_price(segments):
    prices = {p.value for s in segments for p in extract_prices(s.text) if p.value and p.currency=='MMK' and not p.rejected and not p.needs_review and p.confidence>=.7}
    return next(iter(prices)) if len(prices)==1 else None
