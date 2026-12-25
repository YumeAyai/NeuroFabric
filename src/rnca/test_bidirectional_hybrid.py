from pathlib import Path
import unittest
import numpy as np
import torch
if torch.cuda.is_available():
    from fused_gpu import run_persistent
else:
    run_persistent = None


@unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
class BidirectionalHybrid(unittest.TestCase):
    def test_predicates_and_atomic_batch(self):
        source=Path(__file__).with_name("bidirectional_hybrid.rnca").read_text()
        state=np.array([[2.,0.,0.,0.]])
        keys=np.array([[1.,1.,0.,0.],[1.,0.,1.,0.],[1.,0.,0.,1.]])
        directions=np.eye(4)[1:]
        protected=np.array([1.,0.,0.,0.])
        query=np.array([0.,1.,1.,0.])
        for first,second,go_high in ((7.,8.,True),(5.,9.,False),(4.,10.,False)):
            with self.subTest(first=first,second=second):
                values=np.array([first,second,11.])
                result=run_persistent(source,hybrid=(state,np.vstack((keys,directions,protected,query)),
                                                    np.r_[1e-12,1e-12,100.,values],3))
                expected=np.array([[2.,first-2.,second-2.,9. if go_high else 0.]])
                self.assertEqual(result["error"],0)
                self.assertEqual(result["integer_state"],[2 if go_high else 0])
                np.testing.assert_array_equal(result["state"],expected)
                np.testing.assert_array_equal(result["projection"],expected@query)
                self.assertEqual(result["branch_readbacks"],0)
        # Second write preserves its own target but violates the first staged target.
        directions[1]=[0.,1.,1.,0.]
        result=run_persistent(source,hybrid=(state,np.vstack((keys,directions,protected,query)),
                                           np.r_[1e-12,1e-12,100.,7.,8.,11.],3))
        self.assertEqual(result["error"],7)
        self.assertEqual(result["integer_state"],[0])
        np.testing.assert_array_equal(result["state"],state)
