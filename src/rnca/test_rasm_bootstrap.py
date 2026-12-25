"""Exercise the first RASM-written lexical frontend."""
from pathlib import Path
import unittest
import torch

from rasm import run


class BootstrapTest(unittest.TestCase):
    def check(self, device):
        program = Path(__file__).with_name("decimal_lexer.rnca").read_text()
        for data, expected in (
            (b"", []),
            (b"  55,0\n123!", [55, 0, 123]),
            (b"4294967295 4294967296 007", [-1, 0, 7]),
        ):
            with self.subTest(data=data):
                self.assertEqual(run(program, device, input_bytes=data), expected)

        interpreter = Path(__file__).with_name("bootstrap_calc.rnca").read_text()
        for data, expected in (
            (b"+12 34\n-7 12\n*123 456", [46, -5, 56088, 0]),
            (b"+4294967295 1", [0, 0]),
            (b"+1 x", [-1]),
        ):
            with self.subTest(program="bootstrap_calc",data=data):
                self.assertEqual(run(interpreter,device,input_bytes=data),expected)

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check("cuda")
