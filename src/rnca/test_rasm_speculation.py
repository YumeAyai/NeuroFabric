from pathlib import Path
import unittest

import torch

from rasm import run


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class BranchSpeculation(unittest.TestCase):
    def test_both_predicates(self):
        source=Path(__file__).with_name("branch_diamond.rnca").read_text()
        for incoming,expected in ((b"\x07",[0,17]),(b"\x00",[0,-10])):
            with self.subTest(incoming=incoming):
                baseline,merged={},{}
                self.assertEqual(run(source,input_bytes=incoming),expected)
                self.assertEqual(run(source,"cuda",input_bytes=incoming,metrics=baseline),expected)
                self.assertEqual(run(source,"cuda",input_bytes=incoming,speculate=True,metrics=merged),expected)
                self.assertEqual(baseline["branch_readbacks"],1)
                self.assertEqual(merged["branch_readbacks"],0)
                self.assertEqual(baseline["committed_slots"],merged["committed_slots"])
                self.assertEqual(merged["committed_slots"],1)
