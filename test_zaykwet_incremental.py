import unittest
from zaykwet_pipeline import Segment, run_session_pipeline, store_output
from zaykwet_comments import RawComment
from zaykwet_service import OrderService
from zaykwet_store import Store
from zaykwet_video_comments import parse_line

class IncrementalTests(unittest.TestCase):
    def test_learning(self):
        svc = OrderService(Store(':memory:'))
        self.addCleanup(svc.store.close)
        def run(code):
            return run_session_pipeline([Segment(10,12,code+' 23000')], [RawComment('c','buyer',16,'ယူ')], learner=svc.learner)
        cold = run('A12')
        self.assertTrue(cold.comments[0].needs_review)
        for i in range(3):
            sid = store_output(svc, str(i), run('A12'), 'files')
            orders = svc.list_orders(sid)
            if orders:
                o = orders[0]
            else:
                c = svc.list_borderline_comments(sid)[0]
                o = svc.add_order_from_comment(sid,c['id'])
            svc.update_order(o['id'],code='A12',price=23000)
            svc.confirm([o['id']])
        result = run('B15')
        self.assertEqual(result.orders[0].code,'B15')
        self.assertTrue(result.orders[0].needs_review)
        self.assertIn('learned_intent',result.orders[0].flags)
        svc.reopen([o['id']])
        self.assertNotIn('learned_intent',run('B15').comments[0].flags)
    def test_parse(self):
        self.assertEqual(parse_line('Ma Su: ယူ'),('Ma Su','ယူ'))
        self.assertIsNone(parse_line('no separator'))

if __name__ == '__main__': unittest.main()
