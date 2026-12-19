from django.test import TestCase

# Create your tests here.
import torch
from django.test import SimpleTestCase

from ml.tvrnn import StandardRNN, TimeVaryingRNN


class TVRNNTests(SimpleTestCase):
    def test_matches_standard_rnn_after_init(self):
        base = StandardRNN(8, 3, hidden=4)
        tv = TimeVaryingRNN(8, 3, hidden=4)
        tv.init_from(base)
        x = torch.randn(2, 30, 8)
        self.assertEqual(tv(x).shape, (2, 30, 3))
        self.assertTrue(torch.allclose(tv(x), base(x), atol=1e-6))

    def test_does_not_use_future_frames(self):
        tv = TimeVaryingRNN(8, 3, hidden=4)
        x = torch.randn(1, 30, 8)
        self.assertTrue(torch.allclose(tv(x[:, :7]), tv(x)[:, :7], atol=1e-6))