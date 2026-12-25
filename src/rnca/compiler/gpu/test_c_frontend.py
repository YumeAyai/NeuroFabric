"""MPS-only tests for the device C parser and RASM output."""
import importlib.util
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'src' / 'rnca'))
from c_frontend import compile_c_return
import rasm


def test_gpu_frontend_and_mps_rasm():
    assert torch.backends.mps.is_available()
    cases = [
        ('int main(void) { return 7 + 5 * 3; }', 22),
        ('int main(void) { return (7 + 5) * 3 - 2; }', 34),
        ('int main(void) { int x = 7 * 6; return x - 8; }', 34),
        ('int main(void) { int x = 10; int y = x * 3; return y + 4; }', 34),
        ('int main(void) { int x = 15; return x ^ 51; }', 60),
        ('int main(void) { int x = 1; if (x) return 13; else return 29; }', 13),
        ('int main(void) { int x = 0; if (x) return 13; else return 29; }', 29),
        ('int main() { return 100 / 7 + 100 % 7; }', 16),
    ]
    for source, expected in cases:
        program = compile_c_return(source)
        if '^' in source:
            assert 'XOR %t' in program, program
        if 'if (' in source:
            assert 'SELECT %t' in program and 'BR ' not in program and 'JMP ' not in program, program
        assert rasm.run(program, device='cpu') == [expected]
        assert rasm.run(program, device='mps', engine='persistent') == [expected]


def test_rejects_out_of_slice():
    try:
        compile_c_return('int main(void) { int x = 3; x = x + 1; return x; }')
    except ValueError:
        return
    raise AssertionError('assignment statements outside declaration must be rejected by this GPU slice')

if __name__ == '__main__':
    test_gpu_frontend_and_mps_rasm()
    test_rejects_out_of_slice()
    print('MPS C frontend -> RASM -> MPS: PASS')
