import unittest
from unittest.mock import patch
import numpy as np
import torch
from src.dev_controls import optimal, training
from src.verify_controlled import brute
from src.controlled_v1 import criterion, loss


class TestDevelopment(unittest.TestCase):
    def test_exact_choice_and_ties(self):
        rng = np.random.default_rng(218)
        for mask in (np.zeros((30,9),bool),rng.random((115,12))<.17):
            self.assertEqual(optimal(mask).tolist(),brute(mask))

    def test_training_scope(self):
        with patch('src.dev_controls.shard') as load:
            load.return_value = (np.zeros((1,296)),np.zeros((1,256)),np.zeros((1,256)),np.zeros(1))
            training(38)
            self.assertEqual([c.args for c in load.call_args_list],[(36,'train'),(37,'train'),(39,'train')])

    def test_pair_value_and_gradient(self):
        z = torch.linspace(-1,1,60).reshape(3,20).requires_grad_()
        p = torch.stack([torch.zeros(20),torch.arange(20),-torch.arange(20)])
        for kind in ('pair','ce_pair'):
            a,b = criterion(z,p,kind),loss(z,p,kind)
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(torch.autograd.grad(a,z)[0],torch.autograd.grad(b,z)[0])
