"""MPS-resident C return-expression frontend; emits RASM from GPU records."""
from functools import lru_cache
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'c_frontend.metal'


@lru_cache(maxsize=1)
def library():
    return torch.mps.compile_shader(SOURCE.read_text())


def compile_c_return(source: str) -> str:
    """Compile the first C slice using the MPS shader; source parsing stays on device."""
    if not isinstance(source, str):
        raise TypeError('C source must be text')
    if not torch.backends.mps.is_available():
        raise RuntimeError('actual MPS device required')
    shader = library()
    encoded = source.encode('ascii', errors='strict')
    chars = torch.tensor(list(encoded), dtype=torch.int32, device='mps')
    length = torch.tensor([len(encoded)], dtype=torch.int32, device='mps')
    records = torch.zeros((128, 8), dtype=torch.int32, device='mps')
    meta = torch.zeros(4, dtype=torch.int32, device='mps')
    shader.compile_return_expr(chars, length, records, meta)
    status, count, result_kind, result_value = map(int, meta.cpu().tolist())
    if status:
        raise ValueError('GPU C frontend: unsupported syntax or expression capacity exceeded')
    rows = records[:count].cpu().tolist()
    lines = ['.machine RNCA', '.version 0.1', '.entry main', 'main:']

    def operand(kind, value):
        return f'%t{value}' if kind == 1 else f'%v{value}' if kind == 2 else str(value)

    opnames = ('ADD', 'SUB', 'MUL', 'DIV', 'MOD', 'XOR')
    for opcode, lk, lv, rk, rv, dest, third_kind, third_value in rows:
        if opcode == 6:
            lines.append(f'    ADD %v{dest}, {operand(lk, lv)}, 0')
        elif opcode == 7:
            lines.append(f'    SELECT %t{dest}, {operand(lk, lv)}, {operand(rk, rv)}, {operand(third_kind, third_value)}')
        else:
            lines.append(f'    {opnames[opcode]} %t{dest}, {operand(lk, lv)}, {operand(rk, rv)}')
    result = operand(result_kind, result_value)
    lines.extend((f'    OUT {result}', '    HALT'))
    return '\n'.join(lines) + '\n'
