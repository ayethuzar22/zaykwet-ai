"""Online, context-gated feedback; no model file or historical SKU prediction."""
from collections import Counter
from zaykwet_comments import normalize_comment


def pattern(text):
    return normalize_comment(text)[0].strip()


class MatcherLearner:
    def __init__(self, store):
        self.store = store

    def snapshot(self):
        # Latest decisions are the labels; reopen withdraws a label automatically.
        counts = {}
        rows = self.store.query("""SELECT o.* FROM orders o JOIN sessions s ON s.id=o.session_id
            WHERE o.status IN ('confirmed','rejected') AND s.source != 'demo'""")
        for r in rows:
            key = pattern(r['comment_text'])
            if not key:
                continue
            c = counts.setdefault(key, Counter())
            if r['status'] == 'confirmed' and r['code'] and r['price']:
                c['positive'] += 1
                if r['orig_code'] and (r['orig_code'], r['orig_price']) != (r['code'], r['price']):
                    c['corrected'] += 1
            elif r['status'] == 'rejected':
                c['negative'] += 1
        return counts

    def train(self):
        return self.snapshot()

    @staticmethod
    def apply(comment, matcher, counts):
        if comment.codes or {'question', 'cancel'} & set(comment.reasons):
            return
        c = counts.get(pattern(comment.raw_text), Counter())
        pos, neg = c['positive'], c['negative']
        # Only one currently active, priced product; never infer an old SKU.
        t = comment.t_s - matcher.cfg.delay_s
        active = [e for e in matcher.timeline if e.active_from_s <= t <= e.active_until_s]
        unique = len({(e.code, e.price) for e in active}) == 1 and bool(active) and bool(active[0].price)
        if not unique:
            return
        if pos + neg >= 3:
            posterior = (pos + 1) / (pos + neg + 2)
            if pos >= 3 and posterior >= .75:
                comment.order_score = max(comment.order_score, min(.9, posterior))
                comment.is_order = True
                comment.needs_review = True
                comment.flags.append('learned_intent')
            elif neg >= 3 and posterior <= .25:
                comment.order_score = min(comment.order_score, .4)
                comment.is_order = False
                comment.needs_review = True
                comment.flags.append('learned_negative')
        # Cold-start: expose bare ယူ for manual labeling, not automatic acceptance.
        if pattern(comment.raw_text) == 'ယူ':
            comment.needs_review = True
