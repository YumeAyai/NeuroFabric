"""Bounded hybrid image: independent reference and device rollback regression."""
from pathlib import Path
import unittest
import numpy as np
import torch
if torch.cuda.is_available():
    from fused_gpu import run_persistent
else:
    run_persistent = None


@unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
class HybridProgram(unittest.TestCase):
    def test_hybrid(self):
        source=Path(__file__).with_name("hybrid_program.rnca").read_text()
        bank=np.array([[2.,4.,6.],[1.,3.,5.]])
        keys=np.array([[0.,1.,0.],[1.,1.,0.],[1.,1.,1.],[1.,0.,1.]])
        protected=np.array([1.,0.,0.])
        query=np.array([.5,.5,1.])
        directions=keys.copy()
        directions[:,0]=0
        directions/=np.sum(keys*directions,axis=1,keepdims=True)
        values=np.array([[0.,0.],[7.,8.],[10.,11.],[12.,13.]])
        descriptors=np.vstack((keys,directions,protected,query))
        result=run_persistent(source,hybrid=(bank,descriptors,np.r_[1e-9,1e-9,100.,values.ravel()],4))
        expected=bank.copy()
        for slot in (1,2,3):
            expected+=np.outer(values[slot]-expected@keys[slot],directions[slot])
        self.assertEqual(result["error"],0)
        self.assertEqual(result["integer_state"],[3])
        self.assertEqual(result["branch_readbacks"],0)
        self.assertEqual(result["machine_launches"],1)
        np.testing.assert_allclose(result["state"],expected,atol=1e-12)
        np.testing.assert_allclose(result["projection"],expected@query,atol=1e-12)
        rejected=run_persistent(source,hybrid=(bank,descriptors,np.r_[1e-9,1e-9,0.,values.ravel()],4))
        self.assertEqual(rejected["error"],7)
        self.assertEqual(rejected["integer_state"],[0])
        np.testing.assert_array_equal(rejected["state"],bank)
