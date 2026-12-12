import unittest
import torch
from scripts.evaluate_segformer_test import Accumulator, frame_statistics


class EvaluationTests(unittest.TestCase):
    def test_group_accuracy_and_natural_weighting(self):
        gt=torch.tensor([[[[0.,0.],[0.,0.]]],[[[0.,0.],[0.,0.]]],[[[.2,0.],[0.,0.]]]])
        pred=torch.tensor([[[[0.,0.],[0.,0.]]],[[[.2,0.],[0.,0.]]],[[[0.,0.],[0.,0.]]]])
        a=Accumulator()
        a.add(frame_statistics(pred,gt,.05),[False,False,True])
        r=a.result()
        self.assertEqual(r['empty']['frames'],2)
        self.assertAlmostEqual(r['all']['pixel_accuracy'],10/12)
        self.assertEqual(r['all']['presence_accuracy'],1/3)
        self.assertEqual(r['empty']['presence_accuracy'],.5)
        self.assertEqual(r['nonempty']['presence_accuracy'],0.)
        self.assertEqual(r['equal_group_average']['presence_accuracy'],.25)
        self.assertAlmostEqual(r['all']['zero_baseline_presence_accuracy'],2/3)

    def test_soft_gt_below_threshold_still_nonempty(self):
        gt=torch.tensor([[[[.01,0.]]]])
        a=Accumulator()
        a.add(frame_statistics(torch.zeros_like(gt),gt,.05),[True])
        r=a.result()['nonempty']
        self.assertEqual(r['pixel_accuracy'],1.)
        self.assertEqual(r['presence_accuracy'],0.)
        self.assertAlmostEqual(r['risk_mae'],.01,places=6)
        self.assertEqual(r['counts']['risk_pixels'],1)


if __name__=='__main__': unittest.main()
