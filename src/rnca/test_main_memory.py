"""Main-memory whole-program acceptance, never falling back to a host VM."""
import unittest

import numpy as np
import torch

if torch.cuda.is_available():
    from fused_gpu import run_persistent
else:
    run_persistent = None

ARRAY = """
main:
    ALLOC %a, 1, 3
    STORE %a, 0, 4
    STORE %a, 1, 5
    STORE %a, 2, 6
    LOAD %before, %a, 1
    OUT %before
    COMMIT
    ADD %i, 0, 0
    ADD %sum, 0, 0
loop:
    LOAD %value, %a, %i
    ADD %sum, %sum, %value
    ADD %i, %i, 1
    CMP.LT %more, %i, 3
    BR %more, loop, exit
exit:
    OUT %sum
    HALT
"""
LIST = """
main:
    ALLOC %first, 1, 2
    ALLOC %second, 1, 2
    STORE %first, 0, 17
    STORE %first, 1, %second
    STORE %second, 0, 25
    STORE %second, 1, 0
    COMMIT
    ADD %node, %first, 0
    ADD %sum, 0, 0
loop:
    LOAD %item, %node, 0
    ADD %sum, %sum, %item
    LOAD %node, %node, 1
    BR %node, loop, exit
exit:
    OUT %sum
    FREE %first
    FREE %second
    COMMIT
    HALT
"""
REP = """
main:
    ALLOC %a, 2, -1
    RUPDATE %a
    COMMIT
    RPROJECT %a
    FREE %a
    COMMIT
    ALLOC %b, 2, -1
    COMMIT
    RPROJECT %b
    OUT %a
    OUT %b
    HALT
"""
RECALL = """
main:
    ALLOC %a, 2, 0
    ALLOC %b, 2, 1
    RUPDATE %a
    RUPDATE %b
    COMMIT
    RRECALL %match
    RPROJECT %match
    HALT
"""
MIXED = """
main:
    ALLOC %a, 1, 2
    ALLOC %b, 2, 0
    STORE %a, 1, 42
    RUPDATE %b
    COMMIT
    LOAD %value, %a, 1
    OUT %value
    RPROJECT %b
    HALT
"""


def bank(collateral=100.):
    # Physical bank, key catalog and write values. No logical objects are loaded.
    state=np.array([[2.,0.,0.]])
    descriptors=np.array([[1.,1.,0.],[1.,0.,1.], [0.,1.,0.],[0.,0.,1.],
                          [1.,0.,0.],[0.,0.,1.]])
    return state,descriptors,np.array([1e-10,1e-10,collateral,8.,11.]),2


@unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
class MainMemory(unittest.TestCase):
    def execute(self,source,*,pool=(3,3),hybrid=None):
        result=run_persistent(source,memory=pool,hybrid=hybrid,limit=150)
        self.assertEqual(result["branch_readbacks"],0)
        self.assertEqual(result["machine_launches"],1)
        return result

    def test_dynamic_array(self):
        result=self.execute(ARRAY)
        self.assertEqual((result["error"],result["output"]),(0,[0,15]))

    def test_linked_list(self):
        result=self.execute(LIST)
        self.assertEqual((result["error"],result["output"]),(0,[42]))
        self.assertEqual([row[1] for row in result["objects"]],[0,0,0])

    def test_dynamic_representation(self):
        result=self.execute(REP,hybrid=bank())
        self.assertEqual((result["error"],result["output"]),(0,[256,512]))
        self.assertEqual(result["projection"],[8.])

    def test_dynamic_associative_recall(self):
        result=self.execute(RECALL,hybrid=bank())
        self.assertEqual(result["error"],0)
        self.assertEqual(result["projection"],[11.])
        np.testing.assert_array_equal(result["state"],[[2.,6.,9.]])

    def test_mixed_transaction(self):
        result=self.execute(MIXED,hybrid=bank())
        self.assertEqual((result["error"],result["output"]),(0,[42]))
        self.assertEqual(result["projection"],[8.])

    def test_use_after_free(self):
        prefix="main:\nALLOC %a, 1, 1\nCOMMIT\nFREE %a\nCOMMIT\nALLOC %b, 1, 1\nCOMMIT\n"
        for command in ("LOAD %bad, %a, 0","FREE %a"):
            result=self.execute(prefix+command+"\nHALT")
            self.assertEqual(result["error"],10)
            self.assertEqual(result["objects"][0][:2],[2,1])

        immediate=self.execute("main:\nALLOC %a, 1, 1\nCOMMIT\nFREE %a\nFREE %a\nHALT")
        self.assertEqual(immediate["error"],10)
        self.assertEqual(immediate["objects"][0][:2],[1,1])

    def test_exhaustion(self):
        result=self.execute("main:\nALLOC %a, 1, 1\nCOMMIT\nALLOC %b, 1, 1\nCOMMIT\nHALT",
                            pool=(1,1))
        self.assertEqual(result["error"],9)
        self.assertEqual(result["objects"][0][:3],[1,1,1])

        binding=self.execute("main:\nALLOC %a, 2, 0\nCOMMIT\nALLOC %b, 2, 0\nHALT",
                             hybrid=bank())
        self.assertEqual(binding["error"],9)
        self.assertEqual([row[1] for row in binding["objects"]],[2,0,0])

    def test_allocation_free_rollback(self):
        source="""main:
    ALLOC %old, 1, 1
    STORE %old, 0, 77
    COMMIT
    FREE %old
    ALLOC %new, 1, 1
    ALLOC %rep, 2, 0
    RUPDATE %rep
    COMMIT
    HALT
"""
        # Key 1 has overlap with the update only in this deliberately failing configuration.
        state,descriptors,limits,n=bank(0.)
        descriptors[1,1]=1.
        result=self.execute(source,hybrid=(state,descriptors,limits,n))
        self.assertEqual(result["error"],7)
        self.assertEqual(result["objects"][0][:4],[1,1,1,77])
        self.assertEqual(result["objects"][1][1],0)
        np.testing.assert_array_equal(result["state"],state)

    def test_bounds_and_types(self):
        for op in ("LOAD %x, %a, 1","STORE %a, -1, 7","RPROJECT %a"):
            with self.subTest(op=op):
                result=self.execute("main:\nALLOC %a, 1, 1\nCOMMIT\n"+op+"\nHALT",hybrid=bank())
                self.assertEqual(result["error"],11)
