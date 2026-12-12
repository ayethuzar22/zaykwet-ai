"""Conservative Myanmar intent classifier; optional supervised training from verified CSV."""
import re
from zaykwet_comments import RuleBasedOrderClassifier, MLOrderClassifier, normalize_comment

class MyanmarIntentClassifier:
    def __init__(self, catalog=(), ml=None):
        self.catalog = set(c.upper() for c in catalog)
        self.rule = RuleBasedOrderClassifier()
        self.ml = ml

    def classify(self, text):
        norm = normalize_comment(text)[0]
        r = self.rule.analyze_norm(norm)
        if r.has_cancel:
            return 'cancel', .02
        if r.has_question or any(w in norm for w in ('ရလား','ရှိလား','ကောင်းလား','ဘယ်လောက်','ဘယ်အရောင်')):
            return 'question', .35
        if norm.upper() in self.catalog:
            return 'code_candidate', .85
        if r.has_order_kw or re.search(r'(?<![a-z])yu+(?![a-z])', norm) or re.search(r'ယူ(?:$|\s|မယ်|ပါ|နော်|ရှင့်)', norm):
            return 'purchase', .85
        if r.has_code:
            return 'code_candidate', .65
        if norm in ('hi','hello','thanks','ဟုတ်ကဲ့','မင်္ဂလာပါ'):
            return 'other', .05
        if self.ml is not None:
            p = float(self.ml.predict_proba([text])[0])
            return 'uncertain', min(.69, max(.30, p))
        return 'other', r.score

    def predict_proba(self, texts):
        return [self.classify(t)[1] for t in texts]

    @classmethod
    def from_csv(cls, path, catalog=()):
        import csv
        with open(path, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        labels = [int(r['label']) for r in rows]
        if set(labels) != {0,1} or len(rows) < 20:
            raise ValueError('Need at least 20 verified examples with both 0 and 1 labels')
        return cls(catalog, MLOrderClassifier().fit([r['text'] for r in rows], labels))
