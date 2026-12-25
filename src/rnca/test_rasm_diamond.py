"""Pure tests for the CUDA block planner's two-arm diamond recognizer.

The recognizer itself does not touch the GPU.  On a machine without Triton the
heavy ``Executor2`` base class is stubbed only for the duration of the import
so that this small piece of scheduling logic can still be regression-tested.
"""
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_find_diamond():
    try:
        import rasm_gpu
        return rasm_gpu.find_diamond
    except ModuleNotFoundError as exc:
        if exc.name != 'triton':
            raise
    import rasm  # puts the repo root on sys.path
    name = 'src.circuit.triton_exec'
    saved = sys.modules.get(name)
    fake = types.ModuleType(name)
    fake.Executor2 = type('Executor2', (), {})
    sys.modules[name] = fake
    try:
        import rasm_gpu
        return rasm_gpu.find_diamond
    finally:
        if saved is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved


FIND_DIAMOND = _load_find_diamond()


def arm_program(yes_ops, yes_writes, no_ops, no_writes):
    program = [('ADD', ('%p', '1', '2')), ('BR', ('%p', 'yes', 'no'))]
    labels = {'main': 0, 'yes': len(program)}
    for op, args in yes_ops + yes_writes:
        program.append((op, args))
    program.append(('JMP', ('join',)))
    labels['no'] = len(program)
    for op, args in no_ops + no_writes:
        program.append((op, args))
    program.append(('JMP', ('join',)))
    labels['join'] = len(program)
    program.append(('HALT', ()))
    return program, labels


class DiamondRecognizer(unittest.TestCase):
    def test_single_write_per_arm(self):
        program, labels = arm_program(
            [('ADD', ('%a', '2', '3'))], [('WRITE', ('@x', '%a'))],
            [('ADD', ('%b', '4', '5'))], [('WRITE', ('@x', '%b'))])
        diamond = FIND_DIAMOND(program, labels, ('yes', 'no'))
        self.assertIsNotNone(diamond)
        self.assertEqual(diamond[0][0], [('ADD', ('%a', '2', '3'))])
        self.assertEqual(diamond[0][1], [('WRITE', ('@x', '%a'))])
        self.assertEqual(diamond[1][2], ('JMP', ('join',)))

    def test_two_writes_per_arm(self):
        program, labels = arm_program(
            [('ADD', ('%a', '2', '3'))],
            [('WRITE', ('@x', '%a')), ('WRITE', ('@y', '%a'))],
            [('ADD', ('%b', '4', '5'))],
            [('WRITE', ('@x', '%b')), ('WRITE', ('@y', '%b'))])
        diamond = FIND_DIAMOND(program, labels, ('yes', 'no'))
        self.assertIsNotNone(diamond)
        self.assertEqual(len(diamond[0][1]), 2)
        self.assertEqual([a[0] for _, a in diamond[1][1]], ['@x', '@y'])

    def test_mismatched_write_targets_are_rejected(self):
        program, labels = arm_program(
            [('ADD', ('%a', '2', '3'))], [('WRITE', ('@x', '%a'))],
            [('ADD', ('%b', '4', '5'))], [('WRITE', ('@y', '%b'))])
        self.assertIsNone(FIND_DIAMOND(program, labels, ('yes', 'no')))

    def test_non_alu_arm_is_rejected(self):
        program, labels = arm_program(
            [('READ', ('%a', '@x'))], [('WRITE', ('@x', '%a'))],
            [('ADD', ('%b', '4', '5'))], [('WRITE', ('@x', '%b'))])
        self.assertIsNone(FIND_DIAMOND(program, labels, ('yes', 'no')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
