import math
import unittest
from dit_reward.metrics import evaluate, ground_truth, pair_credit, probabilities, score

class MetricTests(unittest.TestCase):
    def test_credit(self):
        self.assertEqual(pair_credit('0','0'),1)
        self.assertEqual(pair_credit('0','1'),0)
        self.assertEqual(pair_credit('tie','1'),.5)
        self.assertEqual(pair_credit('tie','tie'),1)

    def test_stable_softmax(self):
        a,b=probabilities(10000,9999)
        self.assertAlmostEqual(a+b,1)
        self.assertGreater(a,b)

    def test_nonfinite(self):
        for value in (math.nan,math.inf,True):
            with self.assertRaises(ValueError): probabilities(value,0)

    def test_validation_only(self):
        validation=[dict(label_0=.5,label_1=.5,score_0=.2,score_1=0)]
        test=[dict(label_0=1,label_1=0,score_0=.2,score_1=0)]
        result=evaluate(validation,test,[0,.5,1])
        self.assertEqual(result['selected_threshold'],.5)
        self.assertEqual(result['validation']['accuracy'],1)
        self.assertEqual(result['test']['accuracy'],.5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): score([],0)
        with self.assertRaises(ValueError): ground_truth(dict(label_0=True,label_1=False))
        with self.assertRaises(ValueError): evaluate([{}],[{}],[.5,0])

if __name__=='__main__': unittest.main()
