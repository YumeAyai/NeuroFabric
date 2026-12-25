"""Compile a restricted arithmetic expression to a guarded OpenGL SSA graph."""
import ast
import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
U = ct.c_uint32
NONE = 8
LIMIT = 10**24
FAULTS = {1: "empty or stale slot", 2: "overflow", 3: "modulus too large",
          4: "zero divisor", 5: "invalid opcode"}


class Fault(ArithmeticError):
    pass


def slot(name):
    if not re.fullmatch(r"r[0-7]", name):
        raise ValueError("expected r0..r7")
    return int(name[1])


@dataclass(frozen=True)
class Plan:
    owner: object
    dest: int
    version: int
    instructions: tuple


def pack(rows):
    """Fixed 32-bit instructions plus extra words for versions and long constants."""
    for op, guard, *args in rows:
        a,b,c = args[:3]
        head = op | guard << 4
        if op == 0 and any(args[1:]):
            yield head | 9
            for j in range(0,6,2):
                yield args[j] | args[j+1] << 16
        elif op == 1:
            yield head | a << 11
            yield b
        else:
            yield head | a << 11 | b << 18 | c << 25


class Compiler:
    def __init__(self, versions, factor):
        self.versions = versions
        self.factor = factor
        self.rows = []
        self.cache = {}

    def emit(self, op, guard, *args):
        row = (op, guard, *args, *((0,) * (6-len(args))))
        if row not in self.cache:
            if len(self.rows) >= 64:
                raise ValueError("more than 64 SSA nodes")
            self.rows.append(row)
            self.cache[row] = len(self.rows)
        return self.cache[row]

    def lower(self, x, guard=0):
        def child(y):
            return self.lower(y, guard)
        if isinstance(x, ast.Constant) and type(x.value) is int and 0 <= x.value < LIMIT:
            return self.emit(0, guard, *(x.value // 10000**j % 10000 for j in range(6)))
        if isinstance(x, ast.Name):
            s = slot(x.id)
            return self.emit(1, guard, s, self.versions[s])
        if isinstance(x, ast.BinOp) and type(x.op) in (ast.Add, ast.Mult, ast.Mod):
            op = {ast.Add: 2, ast.Mult: 3, ast.Mod: 4}[type(x.op)]
            return self.emit(op, guard, child(x.left), child(x.right))
        if isinstance(x, ast.Compare) and len(x.ops) == 1 and isinstance(x.ops[0], ast.Lt):
            return self.emit(5, guard, child(x.left), child(x.comparators[0]))
        if isinstance(x, ast.IfExp):
            cond = child(x.test)
            yes, no = x.body, x.orelse
            # Only pure expressions. At least one arm always needs the identical
            # left operand. Keep it under the parent guard, after the test.
            if (self.factor and isinstance(yes, ast.BinOp) and isinstance(no, ast.BinOp)
                    and isinstance(yes.op, ast.Mod) and isinstance(no.op, ast.Mod)
                    and ast.dump(yes.left) == ast.dump(no.left)):
                left = child(yes.left)
                inverse = self.emit(7, guard, cond)
                a = self.lower(yes.right, cond)
                b = self.lower(no.right, inverse)
                merged = self.emit(6, guard, cond, a, b)
                return self.emit(4, guard, left, merged)
            inverse = self.emit(7, guard, cond)
            a = self.lower(yes, cond)
            b = self.lower(no, inverse)
            return self.emit(6, guard, cond, a, b)
        raise ValueError("outside the unsigned guarded arithmetic subset")

    def compile(self, source, owner):
        if not 0 < len(source) <= 512 or not re.fullmatch(r"[0-9r+*%<()= ifels]+", source):
            raise ValueError("invalid syntax or size")
        tree = ast.parse(source.strip())
        if len(tree.body) != 1:
            raise ValueError("expected one statement")
        stmt = tree.body[0]
        dest = NONE
        if isinstance(stmt, ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
            dest = slot(stmt.targets[0].id)
        elif not isinstance(stmt, ast.Expr):
            raise ValueError("expected expression or one assignment")
        root = self.lower(stmt.value)
        if root != len(self.rows):
            self.emit(8, 0, root)
        return Plan(owner, dest, 0 if dest==NONE else self.versions[dest], tuple(self.rows))


class Session:
    """Single-writer trusted scheduler. Only text crosses the untrusted boundary."""
    def __init__(self, software=False):
        if software:
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        with TemporaryDirectory() as tmp:
            libpath = Path(tmp)/"guarded.so"
            subprocess.run(["cc","-std=c11","-O2","-shared","-fPIC","-Wall","-Wextra",
                            str(HERE.parent/"gpu/device.c"), str(HERE/"dispatch.c"),
                            "-lEGL","-lGL","-o",str(libpath)], check=True)
            self.lib = ct.CDLL(str(libpath))
        lib = self.lib
        lib.nf_info.restype = ct.c_char_p
        lib.nf_open.argtypes = [ct.c_char_p,ct.c_int]
        lib.conditional_run.argtypes = [ct.POINTER(U),U,ct.POINTER(U),U]
        if lib.nf_open((HERE/"conditional.comp").read_bytes(), int(software)):
            raise RuntimeError(lib.nf_info().decode())
        if lib.conditional_init():
            lib.nf_close()
            raise RuntimeError("cannot allocate buffers")
        self.info = lib.nf_info().decode()
        self.owner = object()
        self.seq = 0
        self.versions = [0]*8
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not self.closed:
            self.lib.conditional_free()
            self.lib.nf_close()
            self.closed = True

    def bind(self, source, factor=True):
        return Compiler(self.versions, factor).compile(source, self.owner)

    def run(self, source, factor=True):
        return self._submit(self.bind(source, factor))

    def _submit(self, plan):
        if self.closed or self.seq >= 0xffffffff or plan.owner is not self.owner:
            raise ValueError("invalid session")
        self.seq += 1
        n = len(plan.instructions)
        words = 9 if plan.dest == NONE else 3
        code = list(pack(plan.instructions))
        data = (U*(4+len(code)))(self.seq,n,plan.dest,plan.version,*code)
        reply = (U*words)()
        status = self.lib.conditional_run(data,len(code),reply,words)
        if status or reply[0]!=self.seq:
            self.__exit__()
            raise RuntimeError("invalid dispatch or reply, session discarded")
        self.last = dict(nodes=n, active=reply[2], upload=ct.sizeof(data),
                         readback=ct.sizeof(reply), dispatches=1)
        if reply[1]:
            raise Fault(FAULTS[reply[1]])
        if plan.dest != NONE:
            self.versions[plan.dest] += 1
            return "OK"
        if max(reply[3:]) >= 10000:
            self.__exit__()
            raise RuntimeError("invalid limb")
        return str(sum(x*10000**j for j,x in enumerate(reply[3:])))


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--software', action='store_true', help='Explicit Mesa software mode')
    parser.add_argument('expressions', nargs='+')
    opts = parser.parse_args()
    with Session(opts.software) as session:
        print(session.info)
        for q in opts.expressions:
            try:
                reply = session.run(q)
            except Fault as exc:
                reply = f"fault: {exc}"
            print(json.dumps(dict(expression=q, reply=reply, **session.last)))
