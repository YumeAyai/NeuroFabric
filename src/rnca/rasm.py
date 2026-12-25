"""RASM bring-up: exact i32 objects and Qwenputer weight-circuit microcode."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.circuit import ir, Circ, add_nibbles

MASK = 2**32 - 1


def bits(value):
    return np.array([(value >> i) & 1 for i in range(32)], dtype=float)


def signed(value):
    return value - 2**32 if value & (1 << 31) else value


ALU_ARITY = dict.fromkeys(("ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR", "SHL", "SHR", "SAR"), 2)
ALU_ARITY.update({"NOT": 1, "NEG": 1, "SELECT": 3})
for relation in ("EQ", "NE", "LT", "LE", "GT", "GE"):
    ALU_ARITY[f"CMP.{relation}"] = 2
    ALU_ARITY[f"CMP.U{relation}"] = 2


def lower_alu(circuit, operation, operands, name):
    a = operands[0]
    b = operands[1] if len(operands) > 1 else None

    def mux(flag, yes, no, label):
        return circuit.node(circuit.t_and([flag, yes])
                            + circuit.t_and([1-flag, no]), label)

    if operation in ("ADD", "SUB"):
        return lower_arithmetic(circuit, operation, a, b, name)
    if operation == "MUL":
        zero = circuit.one*0
        rows = [[zero]*j + [circuit.and_([a[i],b[j]],f"{name}.partial{j}.{i}")
                            for i in range(32-j)] for j in range(32)]
        stage = 0
        while len(rows) > 2:
            reduced = []
            for offset in range(0,len(rows)-2,3):
                total, carry = [], [zero]
                for i,(x,y,z) in enumerate(zip(*rows[offset:offset+3])):
                    label = f"{name}.reduce{stage}.{offset}.{i}"
                    high = circuit.node(circuit.t_ge(x+y+z,2,0,3),f"{label}.carry")
                    total.append(circuit.and_([x+y+z-2*high],f"{label}.sum"))
                    if i < 31:
                        carry.append(high)
                reduced.extend((total,carry))
            rows = reduced + rows[len(rows)//3*3:]
            stage += 1
        return add_nibbles(circuit,*rows,8,(),f"{name}.product")
    if operation in ("DIV","MOD"):
        # Restoring unsigned division over magnitudes, then signed truncation.
        zero = circuit.one*0

        def choose(flag, yes, no, label):
            return [mux(flag,x,y,f"{label}.{i}") for i,(x,y) in enumerate(zip(yes,no))]

        abs_a = choose(a[-1],lower_alu(circuit,"NEG",[a],f"{name}.neg_a"),a,f"{name}.abs_a")
        abs_b = choose(b[-1],lower_alu(circuit,"NEG",[b],f"{name}.neg_b"),b,f"{name}.abs_b")
        remainder = [zero]*32
        quotient = [zero]*32
        # |b| <= 2^31, so a shifted partial remainder fits in 32 bits.
        for i in reversed(range(32)):
            shifted = [abs_a[i]]+remainder[:-1]
            flag, = lower_alu(circuit,"CMP.UGE",[shifted,abs_b],f"{name}.compare{i}")
            trial = lower_arithmetic(circuit,"SUB",shifted,abs_b,f"{name}.trial{i}")
            remainder = choose(flag,trial,shifted,f"{name}.remainder{i}")
            quotient[i] = flag
        if operation == "MOD":
            return choose(a[-1],lower_alu(circuit,"NEG",[remainder],f"{name}.neg_r"),
                          remainder,f"{name}.signed_r")
        sign = a[-1]+b[-1]-2*circuit.and_([a[-1],b[-1]],f"{name}.sign_and")
        signed_q = choose(sign,lower_alu(circuit,"NEG",[quotient],f"{name}.neg_q"),
                          quotient,f"{name}.signed_q")
        divisor_zero = circuit.and_([1-bit for bit in b],f"{name}.divisor_zero")
        return choose(divisor_zero,[circuit.one]*32,signed_q,f"{name}.zero_q")
    if operation == "NEG":
        return lower_arithmetic(circuit, "SUB", [circuit.one*0]*32, a, name)
    if operation == "NOT":
        return [1-x for x in a]
    if operation in ("AND", "OR", "XOR"):
        both = [circuit.and_([x,y], f"{name}.both{i}") for i,(x,y) in enumerate(zip(a,b))]
        if operation == "AND":
            return both
        scale = 1 if operation == "OR" else 2
        return [x+y-scale*z for x,y,z in zip(a,b,both)]
    if operation in ("SHL", "SHR", "SAR"):
        result = list(a)
        for level in range(5):
            distance = 1 << level
            fill = a[-1] if operation == "SAR" else circuit.one*0
            shifted = ([fill]*distance+result[:-distance] if operation == "SHL"
                       else result[distance:]+[fill]*distance)
            result = [mux(b[level], y, x, f"{name}.shift{level}.{i}")
                      for i,(x,y) in enumerate(zip(result,shifted))]
        return result
    if operation == "SELECT":
        zero = circuit.and_([1-bit for bit in a], f"{name}.zero")
        return [mux(zero,no,yes,f"{name}.select{i}")
                for i,(yes,no) in enumerate(zip(b,operands[2]))]
    relation = operation.split(".")[1]
    unsigned = relation.startswith("U")
    relation = relation.removeprefix("U")
    if relation in ("EQ", "NE"):
        difference = lower_alu(circuit,"XOR",operands,f"{name}.diff")
        equal = circuit.and_([1-bit for bit in difference],f"{name}.equal")
        return [equal if relation=="EQ" else 1-equal]
    if relation in ("LT", "GE"):
        a,b=b,a
    if unsigned:
        a,b=list(a),list(b)
        a[-1],b[-1]=1-a[-1],1-b[-1]
    greater, = lower_arithmetic(circuit,"CMP.GT",a,b,name)
    return [1-greater if relation in ("LE","GE") else greater]


def lower_arithmetic(circuit,operation,a,b,name):
    if operation == "ADD":
        result=add_nibbles(circuit,a,b,8,(),f"{name}.add")
    elif operation in {"SUB","CMP.GT"}:
        left,right=(b,a) if operation=="CMP.GT" else (a,b)
        # a-b = NOT(NOT(a)+b), modulo 2^32.
        diff=add_nibbles(circuit,[1-bit for bit in left],right,8,(),f"{name}.sub")
        if operation=="SUB":
            result=[1-bit for bit in diff]
        else:
            # a>b iff b-a is negative for equal signs, otherwise b is negative.
            result=[circuit.node(circuit.t_and([1-a[31],b[31]])
                +circuit.t_and([a[31],b[31],1-diff[31]])
                +circuit.t_and([1-a[31],1-b[31],1-diff[31]]),f"{name}.gt")]
    else:
        raise ValueError(operation)
    return result


@lru_cache
def compile_circuit(operation):
    circuit = Circ()
    operands = [[circuit.token_feature(f"operand{j}.{i}",
                 lambda packet, offset=32*j+i:(packet>>offset)&1,full=True)
                 for i in range(32)] for j in range(ALU_ARITY[operation])]
    result=lower_alu(circuit,operation,operands,"scalar")
    columns=[circuit.ffn(circuit.t_and([bit]),f"out{i}") for i,bit in enumerate(result)]
    return circuit,[next(iter(expr.terms)) for expr in columns]


class Microcode:
    def __init__(self, device):
        self.device=device
        self.executors={}

    def run(self,operation,*operands):
        graph,columns=compile_circuit(operation)
        packet=sum((value&MASK)<<(32*i) for i,value in enumerate(operands))
        if self.device=="cpu":
            # The reference IR uses signed int64 to carry features.
            if packet>=2**63:
                # Split out the sign bit by embedding directly into the residual.
                x=np.zeros((1,len(graph.dims)))
                x[0,0]=1
                for index in graph.token_fns:
                    x[0,index]=graph.feature_value(index,packet)
                for node in graph.nodes:
                    ir.eval_ffn(node,x,np.ones(1,dtype=bool),True)
            else:
                x=ir.evaluate(graph,[packet])
            output=x[0,columns]
        else:
            from rasm_gpu import WeightExecutor
            if operation not in self.executors:
                self.executors[operation]=WeightExecutor(graph)
            executor=self.executors[operation]
            output=executor.step(executor.embed([packet]))[0,columns].tolist()
        if any(bit not in (0,1) for bit in output):
            raise RuntimeError("weight circuit returned a non-bit")
        return signed(sum(int(bit)<<i for i,bit in enumerate(output)))


@lru_cache(maxsize=128)
def assemble(source):
    slots,labels,instructions={}, {}, []
    entry="main"
    contract=False
    for number,line in enumerate(source.splitlines(),1):
        line=line.split(";",1)[0].strip()
        if not line:
            continue
        if contract:
            if line=="}":
                contract=False
            elif line!="semantics = exact":
                raise ValueError(f"line {number}: unsupported contract clause")
            continue
        if re.fullmatch(r"\.contract \w+ \{",line):
            contract=True
        elif match:=re.fullmatch(r"\.object (@\w+) : i32 exact",line):
            name=match[1]
            if name in slots:
                raise ValueError(f"line {number}: duplicate object")
            slots[name]=len(slots)
        elif line.startswith(".entry "):
            entry=line.split()[1]
        elif line in (".machine RNCA",".version 0.1"):
            continue
        elif re.fullmatch(r"\w+:",line):
            if line[:-1] in labels:
                raise ValueError(f"line {number}: duplicate block")
            labels[line[:-1]]=len(instructions)
        else:
            opcode, _, operands=line.partition(" ")
            args=tuple(part.strip() for part in operands.split(",")) if operands else ()
            arity={"READ":2,"WRITE":2,"ADD":3,"SUB":3,"CMP.GT":3,
                   "BR":3,"JMP":1,"IN":1,"OUT":1,"UPDATE":1,"PROJECT":0,"QUERY.GT":3,"ALLOC":3,"FREE":1,"LOAD":3,"STORE":3,"RUPDATE":1,"RPROJECT":1,"RRECALL":1,"COMMIT":0,"HALT":0}
            arity.update({op: count+1 for op,count in ALU_ARITY.items()})
            if opcode not in arity or len(args)!=arity[opcode]:
                raise ValueError(f"line {number}: unsupported or malformed instruction")
            instructions.append((opcode,args))
    if contract or entry not in labels:
        raise ValueError("unclosed contract or missing entry block")
    for op,args in instructions:
        targets=args[1:] if op=="BR" else args if op=="JMP" else ()
        if any(target not in labels for target in targets):
            raise ValueError("undefined block")
    return slots,labels,instructions,entry


def run(source,device="cpu",limit=10000,input_bytes=b"",speculate=False,metrics=None,engine="legacy"):
    if engine not in {"legacy", "fused", "persistent"}:
        raise ValueError("unknown execution engine")
    if device == "mps":
        if engine not in {"legacy", "persistent"} or speculate:
            raise ValueError("Metal supports device control without speculation")
        backend_dir = Path(__file__).resolve().parent / "metal"
        if not backend_dir.is_dir():
            raise ValueError("Metal backend is not installed alongside rasm.py")
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        from metal_backend import run as run_metal
        result = run_metal(source, limit=limit, input_bytes=input_bytes, metrics=metrics)
        if result["error"]:
            raise ValueError(f"Metal machine error {result['error']}")
        return result["output"]
    if device != "cuda" and engine != "legacy":
        raise ValueError("GPU engines require device=cuda")
    if engine == "persistent" and speculate:
        raise ValueError("persistent control executes one branch; disable speculate")
    if device == "cuda" and engine == "persistent":
        from fused_gpu import run_persistent
        return run_persistent(source, limit, input_bytes, metrics)
    slots,labels,program,entry=assemble(source)
    if any(op in {"UPDATE","PROJECT","QUERY.GT","ALLOC","FREE","LOAD","STORE","RUPDATE","RPROJECT","RRECALL"} for op,_ in program):
        raise ValueError("UPDATE and PROJECT require a persistent hybrid state bank")
    if device=="cuda":
        from rasm_gpu import run_blocks
        from compiler.ir import build_rasm_ir
        shared_ir=build_rasm_ir(source)
        return run_blocks(slots,labels,program,entry,limit,input_bytes,speculate,metrics,engine,shared_ir)
    # Exact values live as bit vectors read by a representation direction.
    state=np.zeros((32,len(slots)))
    keys=np.eye(len(slots))
    pending={}
    temps={}
    output=[]
    position=labels[entry]
    microcode=Microcode(device)
    incoming=iter(input_bytes)

    def operand(token):
        if token.startswith("%"):
            return temps[token]
        value=int(token)
        if not -(2**31)<=value<2**31:
            raise ValueError("i32 literal out of range")
        return value

    for _ in range(limit):
        opcode,args=program[position]
        position+=1
        if opcode in {"READ","WRITE"}:
            destination,source=args
            if opcode=="READ":
                read=state@keys[:,slots[source]]
                temps[destination]=signed(sum(int(bit)<<i for i,bit in enumerate(read)))
            else:
                pending[slots[destination]]=bits(operand(source))
        elif opcode=="COMMIT" and pending:
            columns=list(pending)
            k=keys[:,columns]
            v=np.column_stack(list(pending.values()))
            # Unit-gain Gated DeltaNet update with no forgetting.
            state=state+(v-state@k)@k.T
            pending.clear()
        elif opcode in ALU_ARITY:
            destination,*sources=args
            temps[destination]=microcode.run(opcode,*(operand(source) for source in sources))
        elif opcode=="BR":
            value,yes,no=args
            position=labels[yes if operand(value) else no]
        elif opcode=="JMP":
            position=labels[args[0]]
        elif opcode=="IN":
            temps[args[0]]=next(incoming,-1)
        elif opcode=="OUT":
            output.append(operand(args[0]))
        elif opcode=="HALT":
            if pending:
                raise ValueError("halt with uncommitted writes")
            return output
    raise ValueError("execution budget exhausted")


def representation_demo():
    """Exercise the same machine boundary for an approximate object bank."""
    from neural_state_ir import Contract, Representation, Transform, lower

    state = np.column_stack(([2., 4.], [6., 8.], [0., 0.]))
    keys = np.eye(3)
    write = Transform(slot=2, value=np.array([10., 20.]), protect=(0, 1))
    updated, schedule = lower(Representation(state, keys), [write], Contract(1e-6, 1e-8))
    query = .5 * keys[:, 0] + .5 * keys[:, 1]
    np.testing.assert_array_equal(updated[:, :2], state[:, :2])
    np.testing.assert_array_equal(updated @ keys[:, 2], [10., 20.])
    return updated @ query, schedule


if __name__=="__main__":
    sys.modules.setdefault("rasm",sys.modules[__name__])
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda","mps"),default="cpu")
    parser.add_argument("--engine", choices=("legacy", "fused", "persistent"), default="legacy")
    parser.add_argument("--input",type=Path,help="raw byte input stream")
    parser.add_argument("--speculate",action="store_true",help="merge eligible short CUDA branches")
    parser.add_argument("--tensor",action="store_true",help="run the approximate tensor instruction profile")
    args=parser.parse_args()
    if args.tensor:
        if args.engine != "legacy" or args.speculate or args.input:
            parser.error("--tensor supports --device; integer engine and input options do not apply")
        import json
        from rasm_tensor import run_tensor
        output,commits=run_tensor(args.program.read_text(),args.device)
        print(json.dumps({"output":output,"commits":commits}))
        raise SystemExit(0)
    for value in run(args.program.read_text(),args.device,input_bytes=args.input.read_bytes() if args.input else b"",speculate=args.speculate,engine=args.engine):
        print(value)
