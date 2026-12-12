import unittest
import numpy as np
import torch
from src.tcp_integration.bench2drive_runtime import align_front_mask,make_profile_state,normalize_tcp_rgb


class RuntimeTests(unittest.TestCase):
    def test_front_mask_is_centered_with_zero_side_coverage(self):
        mask=torch.ones(1,1,900,1600)
        aligned=align_front_mask(mask)
        self.assertEqual(tuple(aligned.shape),(1,1,256,900))
        self.assertTrue(torch.all(aligned[:,:,:,:300]==0))
        self.assertTrue(torch.all(aligned[:,:,:,320:580]==1))
        self.assertTrue(torch.all(aligned[:,:,:,600:]==0))

    def test_rgb_normalization_and_state(self):
        rgb=torch.tensor([.485,.456,.406]).reshape(1,3,1,1)
        torch.testing.assert_close(normalize_tcp_rgb(rgb),torch.zeros_like(rgb))
        state,target=make_profile_state(12.,'cpu')
        self.assertEqual(tuple(state.shape),(1,9))
        self.assertEqual(state[0,0],1.)
        torch.testing.assert_close(state[:,1:3],target)
        self.assertEqual(state[0,6],1.)


if __name__=='__main__': unittest.main()
