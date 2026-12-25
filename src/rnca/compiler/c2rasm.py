"""Compile a bounded freestanding C integer subset directly to RNCA RASM.

Clang supplies the C AST. No assembly, object file, ELF, or RV decoder is used.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


class CompileError(ValueError):
    pass


class Compiler:
    def __init__(self):
        self.lines=['.machine RNCA','.version 0.1','.entry main']
        self.symbols={}
        self.counter=0
        self.producer_counter=0
        self.loop_stack=[]
        self.definitions={}
        self.uses=[]
        self.control_roots=[]
        self.temp_producer={}
        self.register_definitions={}
        self.current_control=False
        self.branch_mode=False
        self.return_label=None
        self.return_value=None
        self.return_seen=False

    def fresh(self,stem='t'):
        self.counter+=1
        return f'%{stem}{self.counter}'

    def label(self,stem='L'):
        self.counter+=1
        return f'{stem}{self.counter}'

    def emit(self,text): self.lines.append('    '+text)

    @staticmethod
    def children(node): return node.get('inner',[])

    @staticmethod
    def integer(node):
        try: return int(node.get('value','0'),0)
        except ValueError: return int(node.get('value','0'))

    def literal(self,value):
        value &= 0xffffffff
        return value if value<2**31 else value-2**32

    def expr(self,node):
        kind=node.get('kind')
        if kind=='IntegerLiteral': return str(self.literal(self.integer(node)))
        if kind=='DeclRefExpr':
            name=node.get('referencedDecl',{}).get('name')
            if name not in self.symbols: raise CompileError(f'unknown scalar {name}')
            return self.symbols[name]
        if kind=='ParenExpr': return self.expr(self.children(node)[0])
        if kind=='ImplicitCastExpr' or kind=='CStyleCastExpr':
            if node.get('castKind') in ('LValueToRValue','NoOp','IntegralCast','IntegralToBoolean'):
                return self.expr(self.children(node)[0])
            raise CompileError('only integer casts are supported')
        if kind=='UnaryOperator':
            child=self.children(node)[0];op=node.get('opcode')
            value=self.expr(child)
            if op=='+': return value
            if op=='-':
                out=self.fresh();self.emit(f'SUB {out}, 0, {value}');self.define(out,[value]);return out
            if op=='~':
                out=self.fresh();self.emit(f'NOT {out}, {value}');self.define(out,[value]);return out
            if op=='!': return self.compare('EQ',value,'0',[value])
            if op in ('++','--'):
                name=child.get('referencedDecl',{}).get('name')
                old=self.symbols[name];out=self.fresh(name) if self.branch_mode else old
                self.emit(f'{"ADD" if op=="++" else "SUB"} {out}, {old}, 1')
                self.define(out,[old])
                self.symbols[name]=out
                return old if node.get('isPostfix') else out
            raise CompileError(f'unsupported unary operator {op}')
        if kind=='BinaryOperator' or kind=='CompoundAssignOperator':
            op=node.get('opcode');left,right=self.children(node)
            if op=='=':
                name=left.get('referencedDecl',{}).get('name')
                if name not in self.symbols: raise CompileError(f'unknown scalar {name}')
                value=self.expr(right);out=self.fresh(name) if self.branch_mode else self.symbols[name]
                self.emit(f'ADD {out}, {value}, 0');self.define(out,[value]);self.symbols[name]=out;return out
            if op in ('+=','-=','*=','/=','%=','&=','|=','^=','<<=','>>='):
                name=left.get('referencedDecl',{}).get('name');a=self.symbols[name];b=self.expr(right)
                base=op[0]
                opname={'+':'ADD','-':'SUB','*':'MUL','/':'DIV','%':'MOD','&':'AND','|':'OR','^':'XOR','<':'SHL','>':'SHR'}[base]
                out=self.fresh(name) if self.branch_mode else self.symbols[name];self.emit(f'{opname} {out}, {a}, {b}');self.define(out,[a,b]);self.symbols[name]=out;return out
            a=self.expr(left);b=self.expr(right)
            if op in ('+','-','*','/','%','&','|','^','<<','>>'):
                opname={'+':'ADD','-':'SUB','*':'MUL','/':'DIV','%':'MOD','&':'AND','|':'OR','^':'XOR','<<':'SHL','>>':'SAR'}[op]
                out=self.fresh();self.emit(f'{opname} {out}, {a}, {b}');self.define(out,[a,b]);return out
            if op in ('==','!=','<','<=','>','>='):
                relation={'==':'EQ','!=':'NE','<':'LT','<=':'LE','>':'GT','>=':'GE'}[op]
                return self.compare(relation,a,b,[a,b])
            if op in ('&&','||'):
                ca=self.compare('NE',a,'0',[a]);cb=self.compare('NE',b,'0',[b])
                out=self.fresh();self.emit(f'{"AND" if op=="&&" else "OR"} {out}, {ca}, {cb}')
                self.define(out,[ca,cb]);return out
            raise CompileError(f'unsupported binary operator {op}')
        if kind=='ConditionalOperator':
            cond,yes,no=self.children(node);c=self.expr(cond);yesv=self.expr(yes);nov=self.expr(no)
            return self.select(c,yesv,nov)
        if kind=='CXXBoolLiteralExpr': return '1' if node.get('value') else '0'
        raise CompileError(f'unsupported expression node {kind}')

    def define(self,dest,operands):
        self.producer_counter+=1
        producer=self.producer_counter
        self.temp_producer[dest]=producer
        self.definitions[producer]=dict(op=self.lines[-1].strip().split()[0],dest=dest,
                                        operands=list(operands),control=self.current_control)
        self.register_definitions.setdefault(dest,[]).append(producer)
        for value in operands:
            if value.startswith('%') and value in self.temp_producer:
                self.uses.append((self.temp_producer[value],producer))

    def compare(self,relation,a,b,operands):
        out=self.fresh();self.emit(f'CMP.{relation} {out}, {a}, {b}');self.define(out,operands);return out

    def select(self,condition,yes,no):
        out=self.fresh();self.emit(f'SELECT {out}, {condition}, {yes}, {no}');self.define(out,[condition,yes,no]);return out

    def condition(self,node):
        value=self.expr(node)
        if value.startswith('%') and value in self.temp_producer:
            self.control_roots.append(self.temp_producer[value])
        return value

    def statement(self,node):
        kind=node.get('kind')
        if kind=='CompoundStmt':
            for child in self.children(node): self.statement(child)
        elif kind=='DeclStmt':
            for decl in self.children(node):
                if decl.get('kind')!='VarDecl': continue
                name=decl['name'];ctype=decl.get('type',{}).get('qualType','')
                if name in self.symbols: raise CompileError(f'{name}: shadowing or redeclaration is not supported in v0')
                if '*' in ctype or '[' in ctype or 'float' in ctype or 'double' in ctype or 'unsigned' in ctype or 'long' in ctype or 'short' in ctype:
                    raise CompileError(f'{name}: v0 supports signed 32-bit int scalars only')
                initial=self.children(decl)
                value=self.expr(initial[-1]) if initial else '0'
                dest=f'%var_{name}';self.emit(f'ADD {dest}, {value}, 0')
                self.symbols[name]=dest;self.define(dest,[value])
        elif kind=='IfStmt':
            children=self.children(node)
            cond=children[0];yes=children[1];no=children[2] if len(children)>2 else {'kind':'NullStmt'}
            if self.speculatable_if(cond,yes,no):
                self.compile_if_diamond(cond,yes,no)
            else:
                value=self.condition(cond);otherwise=self.label('else');end=self.label('endif')
                then=self.label('then')
                self.emit(f'BR {value}, {then}, {otherwise}')
                self.lines.append(f'{then}:');self.statement(yes)
                if no.get('kind')!='NullStmt':self.emit(f'JMP {end}')
                self.lines.append(f'{otherwise}:')
                if no.get('kind')!='NullStmt':self.statement(no)
                self.lines.append(f'{end}:')
        elif kind in ('WhileStmt','ForStmt','DoStmt'):
            self.loop(node,kind)
        elif kind=='BreakStmt':
            if not self.loop_stack: raise CompileError('break outside loop')
            self.emit(f'JMP {self.loop_stack[-1][1]}')
        elif kind=='ContinueStmt':
            if not self.loop_stack: raise CompileError('continue outside loop')
            self.emit(f'JMP {self.loop_stack[-1][0]}')
        elif kind=='ReturnStmt':
            value=self.expr(self.children(node)[0]) if self.children(node) else '0'
            out=self.fresh('return');self.emit(f'ADD {out}, {value}, 0');self.define(out,[value])
            self.emit(f'OUT {out}');self.emit('HALT');self.return_seen=True
        elif kind=='NullStmt': return
        elif kind=='BinaryOperator' or kind=='CompoundAssignOperator' or kind=='UnaryOperator': self.expr(node)
        elif kind=='CallExpr': raise CompileError('function calls are not supported in v0')
        else: raise CompileError(f'unsupported statement node {kind}')

    def safe_value_expr(self,node):
        kind=node.get('kind')
        if kind in {'IntegerLiteral','DeclRefExpr','CXXBoolLiteralExpr'}: return True
        if kind in {'ParenExpr','ImplicitCastExpr','CStyleCastExpr'}:
            return all(self.safe_value_expr(x) for x in self.children(node))
        if kind=='UnaryOperator':
            return node.get('opcode') in {'+','-','~','!'} and all(self.safe_value_expr(x) for x in self.children(node))
        if kind=='BinaryOperator':
            return node.get('opcode') in {'+','-','*','/','%','&','|','^','<<','>>','==','!=','<','<=','>','>=','&&','||'} and all(self.safe_value_expr(x) for x in self.children(node))
        return False

    def assigned_names(self,node):
        out=set()
        if node.get('kind') in {'BinaryOperator','CompoundAssignOperator'} and node.get('opcode') in {'=','+=','-=','*=','/=','%=','&=','|=','^=','<<=','>>='}:
            lhs=self.children(node)[0]
            if lhs.get('kind')=='DeclRefExpr':out.add(lhs.get('referencedDecl',{}).get('name'))
        for child in self.children(node):out.update(self.assigned_names(child))
        return out

    def pure_assignment_arm(self,node):
        if node.get('kind')=='NullStmt':return True
        if node.get('kind')=='CompoundStmt':return all(self.pure_assignment_arm(x) for x in self.children(node))
        if node.get('kind') in {'BinaryOperator','CompoundAssignOperator'} and node.get('opcode') in {'=','+=','-=','*=','/=','%=','&=','|=','^=','<<=','>>='}:
            lhs,rhs=self.children(node)
            return lhs.get('kind')=='DeclRefExpr' and self.safe_value_expr(rhs)
        return False

    def speculatable_if(self,condition,yes,no):
        names=self.assigned_names(yes)|self.assigned_names(no)
        return (bool(names) and self.safe_value_expr(condition) and
                self.pure_assignment_arm(yes) and self.pure_assignment_arm(no) and
                all(name in self.symbols for name in names))

    def compile_if_diamond(self,condition,yes,no):
        names=sorted(self.assigned_names(yes)|self.assigned_names(no))
        before=dict(self.symbols)
        objects={name:'@phi_'+self.fresh('v').removeprefix('%') for name in names}
        for obj in objects.values():self.lines.insert(self.lines.index('.entry main'),f'.object {obj} : i32 exact')
        predicate=self.condition(condition)
        then=self.label('then');otherwise=self.label('else');join=self.label('join')
        self.emit(f'BR {predicate}, {then}, {otherwise}')
        self.lines.append(f'{then}:')
        self.symbols=dict(before);self.branch_mode=True;self.statement(yes);self.branch_mode=False
        then_values=dict(self.symbols)
        for name in names:self.emit(f'WRITE {objects[name]}, {then_values.get(name,before[name])}')
        self.emit(f'JMP {join}')
        self.lines.append(f'{otherwise}:')
        self.symbols=dict(before);self.branch_mode=True;self.statement(no);self.branch_mode=False
        else_values=dict(self.symbols)
        for name in names:self.emit(f'WRITE {objects[name]}, {else_values.get(name,before[name])}')
        self.emit(f'JMP {join}')
        self.lines.append(f'{join}:');self.emit('COMMIT')
        self.symbols=dict(before)
        for name in names:
            self.emit(f'READ {before[name]}, {objects[name]}')
            self.define(before[name],[])

    def loop(self,node,kind):
        children=self.children(node)
        if kind=='ForStmt':
            padded=children+[None]*(5-len(children));init,cond,inc,body=padded[0],padded[2],padded[3],padded[4]
            init=init or None;cond=cond or None;inc=inc or None;body=body or {'kind':'NullStmt'}
            if init and init.get('kind')!='NullStmt': self.statement(init)
        elif kind=='WhileStmt': cond,body=children
        else: body,cond=children
        head=self.label('loop');end=self.label('exit');step=self.label('step');body_label=self.label('body')
        self.lines.append(f'{head}:')
        if kind=='DoStmt':
            self.lines.append(f'{body_label}:')
            self.loop_stack.append((step,end));self.statement(body);self.loop_stack.pop()
        else:
            if cond and cond.get('kind')!='NullStmt':
                value=self.condition(cond);self.emit(f'BR {value}, {body_label}, {end}')
            self.lines.append(f'{body_label}:')
            self.loop_stack.append((step,end));self.statement(body);self.loop_stack.pop()
        self.lines.append(f'{step}:')
        if kind=='ForStmt' and inc and inc.get('kind')!='NullStmt': self.expr(inc)
        if kind=='DoStmt':
            value=self.condition(cond);self.emit(f'BR {value}, {head}, {end}')
        else:self.emit(f'JMP {head}')
        self.lines.append(f'{end}:')

    def compile(self,ast):
        main=None
        for node in ast.get('inner',[]):
            if node.get('kind')=='FunctionDecl' and node.get('name')=='main':main=node
        if main is None:raise CompileError('C source must define main')
        self.lines.append('main:')
        self.statement(self.children(main)[-1])
        if not self.return_seen:self.emit('HALT')
        # Backward classification: producers used only by control predicates stay on control side.
        control=set(self.control_roots)
        changed=True
        while changed:
            changed=False
            for producer,user in self.uses:
                if user in control and producer not in control:
                    control.add(producer);changed=True
            # Mutable scalar registers are loop-carried values. Include every
            # static write to a predicate input, not just the pre-loop write.
            for producer in list(control):
                for operand in self.definitions[producer]['operands']:
                    if operand in self.register_definitions:
                        for definition in self.register_definitions[operand]:
                            if definition not in control:
                                control.add(definition);changed=True
        streams={str(k):('control' if k in control or v['control'] else 'compute')
                 for k,v in self.definitions.items()}
        metadata=dict(version=1,source_kind='C',target='RASM',nodes=self.definitions,
                      dependencies=[list(edge) for edge in self.uses],streams=streams,
                      policy='backward control dependence; shared producers remain compute')
        return '\n'.join(self.lines)+'\n',metadata


def parse_c(path,clang='clang',flags=()):
    if shutil.which(clang) is None:raise CompileError(f'Clang not found: {clang}')
    command=[clang,*flags,'-Wno-main-return-type','-Xclang','-ast-dump=json','-fsyntax-only',str(path)]
    result=subprocess.run(command,capture_output=True,text=True)
    if result.returncode:raise CompileError(result.stderr.strip())
    try:return json.loads(result.stdout)
    except json.JSONDecodeError as exc:raise CompileError(f'Clang AST parse failed: {exc}') from exc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('-o','--output',type=Path)
    parser.add_argument('--graph',type=Path);parser.add_argument('--clang',default='clang')
    parser.add_argument('--frontend',choices=('clang','mps'),default='clang',help='run the C frontend on CPU Clang or on the MPS parser slice')
    parser.add_argument('--input-kind',choices=('c','rasm'),default='c',help='compile C or analyze/normalize existing RASM through the shared IR')
    parser.add_argument('--clang-arg',action='append',default=[])
    args=parser.parse_args()
    try:
        if args.input_kind=='rasm':
            rasm=args.source.read_text()
        elif args.frontend=='mps':
            from gpu.c_frontend import compile_c_return
            rasm=compile_c_return(args.source.read_text())
        else:
            ast=parse_c(args.source,args.clang,args.clang_arg)
            rasm,_legacy_graph=Compiler().compile(ast)
        # Every C and RASM path now enters the same CFG/SSA/dependence builder.
        from ir import build_rasm_ir
        program_ir=build_rasm_ir(rasm)
        plan=program_ir.schedule()
        if sum(len(region['nodes']) for region in plan)!=len(program_ir.nodes):
            raise CompileError('shared IR scheduler did not cover every instruction node')
        graph=program_ir.to_dict()
        if args.output:args.output.write_text(rasm)
        else:sys.stdout.write(rasm)
        if args.graph:args.graph.write_text(json.dumps(graph,indent=2)+'\n')
    except (CompileError,ValueError,RuntimeError) as exc:
        parser.error(str(exc))

if __name__=='__main__':main()
