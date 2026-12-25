"""P1 end-to-end RASM program acceptance on both weight backends."""
from pathlib import Path
import unittest

import torch

from rasm import run

HERE = Path(__file__).resolve().parent
PROGRAMS = {
    "fibonacci": [55],
    "factorial": [5040],
    "gcd": [21],
    "bit_operations": [165, 170, -171, 1, -1],
}


class ProgramAcceptance(unittest.TestCase):
    def check_programs(self, device):
        for name, expected in PROGRAMS.items():
            with self.subTest(program=name, device=device):
                source = (HERE / f"{name}.rnca").read_text()
                self.assertEqual(run(source, device), expected)

    def test_cpu(self):
        self.check_programs("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_programs("cuda")


if __name__ == "__main__":
    unittest.main()
