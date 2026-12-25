from pathlib import Path
import unittest

import torch

from rasm_tensor import StateBank, run_tensor


class TensorPrograms(unittest.TestCase):
    def check(self,device):
        path=Path(__file__).with_name("protected_tensor.rnca")
        values,metrics=run_tensor(path.read_text(),device)
        torch.testing.assert_close(torch.tensor(values[0]),torch.tensor([[2.,6.],[6.,12.]]))
        torch.testing.assert_close(torch.tensor(values[1:]),torch.tensor([[2.,4.],[4.,16.],[3.,10.]]))
        self.assertEqual(len(metrics),2)

        indexed="""
STATE 1, 2
CONST %data, [1, 2, 3]
CONST %idx, [2, 0]
CONST %new, [9, 8]
GATHER %read, %data, %idx
SCATTER %updated, %data, %idx, %new
OUT %read
OUT %updated
HALT
"""
        self.assertEqual(run_tensor(indexed,device)[0],[[3.,1.],[8.,2.,9.]])
        with self.assertRaisesRegex(ValueError,"duplicate index"):
            run_tensor(indexed.replace("[2, 0]","[2, 2]"),device)

        bank=StateBank(1,2,device)
        key=bank.state.new_tensor([1.,0.])
        bank.allocate("@protected",key)
        bank.allocate("@alias",key)
        bank.protected.add("@protected")
        bank.write("@alias",bank.state.new_tensor([2.]))
        before=bank.state.clone()
        with self.assertRaisesRegex(ValueError,"contract rejected"):
            bank.commit(dict(read_error=1e-9,protect_drift=1e-9,global_drift=1e-9))
        torch.testing.assert_close(bank.state,before)
        with self.assertRaisesRegex(ValueError,"pending"):
            bank.free("@alias")
        generation=bank.objects["@protected"].generation
        bank.free("@protected")
        bank.allocate("@protected",key)
        self.assertGreater(bank.objects["@protected"].generation,generation)

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cuda(self):
        self.check("cuda")
