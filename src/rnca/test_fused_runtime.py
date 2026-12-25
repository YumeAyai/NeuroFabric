"""Portable packed-weight parity and optional real-CUDA acceptance."""
from pathlib import Path
import importlib.util
import random
import unittest
from rasm import Microcode, run, ALU_ARITY
from fused_plan import packed_alu
from control_plan import compile_program, run_reference

HERE = Path(__file__).resolve().parent
HAS_CUDA = False
if importlib.util.find_spec('torch'):
    import torch
    HAS_CUDA = torch.cuda.is_available()


class PackedWeights(unittest.TestCase):
    def test_weight_parity(self):
        rng = random.Random(81)
        reference = Microcode('cpu')
        for op in ALU_ARITY:
            plan = packed_alu(op)
            for args in ((-2147483648, -1, 9), (2147483647, 1, -7),
                         (0, 0, -1), tuple(rng.randrange(-1000,1000) for _ in range(3))):
                args = args[:ALU_ARITY[op]]
                with self.subTest(op=op, args=args):
                    self.assertEqual(plan.evaluate(args), reference.run(op, *args))
            packed_alu.cache_clear()
            del plan

    def test_control_parity(self):
        for name in ('fibonacci', 'factorial', 'gcd', 'bit_operations'):
            source = (HERE / (name + '.rnca')).read_text()
            with self.subTest(program=name):
                self.assertEqual(run_reference(source), run(source))
        source = (HERE / 'branch_diamond.rnca').read_text()
        for incoming in (b'\x07', b'\x00', b'\xff', b'\x07'):
            self.assertEqual(run_reference(source,input_bytes=incoming),run(source,input_bytes=incoming))

    def test_boundaries(self):
        source = '.object @x : i32 exact\nmain:\nWRITE @x, 7\nREAD %a, @x\nOUT %a\nCOMMIT\nREAD %b, @x\nOUT %b\nHALT'
        self.assertEqual(run_reference(source), [0,7])
        for program, message in (('main:\nJMP main','budget'),
                                 ('.object @x : i32 exact\nmain:\nWRITE @x, 1\nHALT','uncommitted')):
            with self.assertRaisesRegex(ValueError, message):
                run_reference(program,limit=8)
        self.assertEqual(run_reference('main:\nIN %x\nOUT %x\nHALT'), [-1])

    def test_undefined_temporaries(self):
        for source in ('main:\nOUT %missing\nHALT',
                       'main:\nIN %p\nBR %p, yes, join\nyes:\nADD %x, 1, 2\nJMP join\njoin:\nOUT %x\nHALT'):
            with self.assertRaisesRegex(ValueError, 'undefined temporary'):
                compile_program(source)

    def test_cache_and_fresh_state(self):
        source = 'main:\nIN %x\nOUT %x\nHALT'
        self.assertIs(compile_program(source), compile_program(source))
        self.assertIs(packed_alu('ADD'), packed_alu('ADD'))
        self.assertEqual(run_reference(source,input_bytes=b'\x01'),[1])
        self.assertEqual(run_reference(source,input_bytes=b'\x02'),[2])


@unittest.skipUnless(HAS_CUDA, 'real CUDA device required')
class CUDAAcceptance(unittest.TestCase):
    def test_engines(self):
        cases = [(name, b'') for name in ('fibonacci', 'factorial', 'gcd', 'bit_operations')]
        cases += [('branch_diamond',data) for data in (b'\x07',b'\x00',b'\xff',b'\x07')]
        for name, incoming in cases:
            source = (HERE / (name + '.rnca')).read_text()
            expected = run(source, input_bytes=incoming)
            for engine in ('legacy', 'fused', 'persistent'):
                with self.subTest(program=name, engine=engine, incoming=incoming):
                    self.assertEqual(run(source,'cuda',input_bytes=incoming,engine=engine), expected)

    def test_device_errors(self):
        for source,message in [('main:\nJMP main','budget'),
                               ('.object @x : i32 exact\nmain:\nWRITE @x, 1\nHALT','uncommitted')]:
            with self.assertRaisesRegex(ValueError,message):
                run(source,'cuda',limit=8,engine='persistent')

    def test_commit_and_eof(self):
        for source in ('main:\nIN %x\nOUT %x\nHALT',
                       '.object @x : i32 exact\nmain:\nWRITE @x, 7\nREAD %a, @x\nOUT %a\nCOMMIT\nREAD %b, @x\nOUT %b\nHALT'):
            self.assertEqual(run(source,'cuda',engine='persistent'),run(source))


if __name__ == '__main__':
    unittest.main()
