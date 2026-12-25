"""Acceptance tests for the shared C/RASM IR and backend plans."""
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
RNCA=HERE.parents[0]
sys.path.insert(0,str(RNCA));sys.path.insert(0,str(HERE))
from c2rasm import Compiler, parse_c
from ir import build_rasm_ir
import rasm


class UnifiedCompiler(unittest.TestCase):
    def test_c_and_equivalent_rasm_share_ir(self):
        generated,_=Compiler().compile(parse_c(HERE/'examples'/'branch.c'))
        c_ir=build_rasm_ir(generated).to_dict()
        rasm_ir=build_rasm_ir((HERE/'examples'/'branch_equiv.rnca').read_text()).to_dict()
        self.assertEqual(c_ir,rasm_ir)
        self.assertEqual(set(c_ir['blocks']),{'main','then3','else4','join5'})
        self.assertTrue(c_ir['contract_boundaries'])
        kinds={edge[2] for edge in c_ir['edges']}
        self.assertIn('RAW',kinds)
        self.assertIn('COMMIT',kinds)
        self.assertEqual(c_ir['phis'],{})
        self.assertEqual(rasm.run(generated,device='cpu'),[29])

    def test_ssa_join_exposes_phi(self):
        source='''.machine RNCA
.version 0.1
.entry main
main:
    ADD %x, 1, 2
    CMP.GT %c, %x, 0
    BR %c, yes, no
yes:
    ADD %x, 10, 1
    JMP join
no:
    ADD %x, 20, 2
    JMP join
join:
    OUT %x
    HALT
'''
        graph=build_rasm_ir(source).to_dict()
        self.assertEqual(set(graph['phis']),{'join'})
        self.assertIn('%x',graph['phis']['join'])
        self.assertEqual(len([n for n in graph['nodes'].values() if n['op']=='PHI']),1)
        self.assertIn('phi-input',{edge[2] for edge in graph['edges']})

    def test_c_branch_lowering_runs_on_mps(self):
        try:
            import torch
        except Exception as exc:
            self.skipTest(f'PyTorch unavailable: {exc}')
        if not torch.backends.mps.is_available(): self.skipTest('MPS unavailable')
        generated,_=Compiler().compile(parse_c(HERE/'examples'/'branch.c'))
        self.assertEqual(rasm.run(generated,device='mps',engine='persistent'),[29])

    def test_compute_layers_follow_dependencies(self):
        source='''.machine RNCA\n.version 0.1\n.entry main\nmain:\nADD %a, 1, 2\nADD %b, 3, 4\nMUL %c, %a, %b\nOUT %c\nHALT\n'''
        plan=build_rasm_ir(source).schedule()
        layers=next(r['layers'] for r in plan if r['kind']=='pure')
        self.assertEqual(layers,[['i0','i1'],['i2']])

    def test_state_order_and_commit_boundary(self):
        source='''.machine RNCA\n.version 0.1\n.object @x : i32 exact\n.entry main\nmain:\nADD %a, 7, 0\nWRITE @x, %a\nCOMMIT\nREAD %b, @x\nOUT %b\nHALT\n'''
        graph=build_rasm_ir(source).to_dict()
        self.assertEqual(graph['contract_boundaries'],[2])
        self.assertTrue({'RAW','WAR','WAW','COMMIT'} & {e[2] for e in graph['edges']})

    def test_mps_c_if_select_runs_on_device(self):
        try:
            import torch
        except Exception as exc:
            self.skipTest(f'PyTorch unavailable: {exc}')
        if not torch.backends.mps.is_available(): self.skipTest('MPS unavailable')
        from gpu.c_frontend import compile_c_return
        source=(HERE/'examples'/'gpu_if.c').read_text()
        generated=compile_c_return(source)
        self.assertIn('SELECT %t',generated)
        self.assertNotIn('BR ',generated)
        self.assertNotIn('JMP ',generated)
        self.assertEqual(rasm.run(generated,device='cpu'),[29])
        self.assertEqual(rasm.run(generated,device='mps',engine='persistent'),[29])


if __name__=='__main__': unittest.main(verbosity=2)
