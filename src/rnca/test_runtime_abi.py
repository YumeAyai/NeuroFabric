"""Program A/B/C release acceptance using the same live device allocation."""
import unittest
import torch

if torch.cuda.is_available():
    from runtime_abi import Session
else:
    Session = None


# Test handles fit two bytes; the ABI exposes ordinary byte input and i32 handles.
READ_HANDLES = """
    IN %a_lo
    IN %a_hi
    SHL %a_hi, %a_hi, 8
    OR %a, %a_lo, %a_hi
    IN %b_lo
    IN %b_hi
    SHL %b_hi, %b_hi, 8
    OR %b, %b_lo, %b_hi
"""
A = """
main:
    ALLOC %a, 1, 1
    ALLOC %b, 2, 0
    STORE %a, 0, 41
    RUPDATE %b
    COMMIT
    OUT %a
    OUT %b
    HALT
"""
B = "main:\n"+READ_HANDLES+"""
    LOAD %old, %a, 0
    ADD %v, %old, 1
    STORE %a, 0, %v
    RPROJECT %b
    ALLOC %new, 2, 1
    RUPDATE %new
    COMMIT
    RPROJECT %new
    OUT %new
    OUT %v
    HALT
"""
C = "main:\n"+READ_HANDLES+"""
    STORE %a, 0, 99
    FREE %b
    ALLOC %wrong, 2, 2
    RUPDATE %wrong
    COMMIT
    HALT
"""


@unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
class PersistentABI(unittest.TestCase):
    def test_program_abc(self):
        session=Session(1,3,4,2,[1.,0.,0.],[0.,1.,1.])
        session.add_direction([1.,1.,0.],[6.])
        address=(session.bank.data_ptr(),session.objects.data_ptr())
        a=session.execute(A)
        self.assertEqual(a["error"],0)
        self.assertEqual(a["output"],[256,257])
        incoming=b"".join(v.to_bytes(2,"little") for v in a["output"])
        observed=session.snapshot()
        self.assertEqual(observed["state"],[[0.,6.,0.]])
        self.assertEqual(session.add_direction([1.,0.,1.],[8.]),1)
        b=session.execute(B,input_bytes=incoming)
        self.assertEqual((b["error"],b["output"],b["projection"]),(0,[258,42],[8.]))
        self.assertEqual((session.bank.data_ptr(),session.objects.data_ptr()),address)
        before=session.snapshot()
        self.assertEqual(before["state"],[[0.,6.,8.]])
        self.assertEqual(before["objects"][0][3],42)
        session.add_direction([1.,1.,1.],[70.])
        session.set_limits((1e-9,1e-9,0.))
        c=session.execute(C,input_bytes=incoming)
        self.assertEqual(c["error"],7)
        self.assertEqual(session.snapshot(),before)
        budget=session.execute("main:\nALLOC %scratch, 1, 1\nloop:\nJMP loop",limit=8)
        self.assertEqual(budget["error"],1)
        self.assertEqual(session.snapshot(),before)
        bad=session.execute("main:\nFREE 9999\nHALT")
        self.assertEqual(bad["error"],10)
        self.assertEqual(session.snapshot(),before)
        for run in (a,b,c,budget,bad):
            self.assertEqual(run["branch_readbacks"],0)

    def test_budget_after_commit_keeps_only_committed_changes(self):
        session=Session(1,2,2,2,[1.,0.],[0.,1.])
        result=session.execute("""main:
    ALLOC %object, 1, 1
    STORE %object, 0, 17
    COMMIT
    STORE %object, 0, 99
loop:
    JMP loop
""",limit=12)
        self.assertEqual(result["error"],1)
        self.assertEqual(session.snapshot()["objects"][0][:4],[1,1,1,17])
        probe=session.execute("main:\nLOAD %value, 256, 0\nOUT %value\nHALT")
        self.assertEqual((probe["error"],probe["output"]),(0,[17]))

    def test_infeasible_direction_rejected_before_binding(self):
        session=Session(1,2,2,2,[1.,0.],[0.,1.])
        with self.assertRaisesRegex(ValueError,"under protection"):
            session.add_direction([1.,0.],[9.])
        self.assertEqual(session.snapshot()["objects"],[[0]*5,[0]*5])
