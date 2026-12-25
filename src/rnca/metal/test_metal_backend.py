from pathlib import Path
import random
import unittest
import numpy as np
import torch
from metal_backend import Session,run,SOURCE,prepare,library
from cpu_reference import CPUReference
from rasm import ALU_ARITY,Microcode,run as original_run


def paired(**kwargs):
    return Session(**kwargs),CPUReference(**kwargs)


def execute_pair(test,sessions,source,**kwargs):
    gpu,cpu=sessions
    actual=gpu.execute(source,**kwargs)
    expected=cpu.execute(source,**kwargs)
    for name in ('error','output','instructions','integer_state'):
        test.assertEqual(actual[name],expected[name],name)
    np.testing.assert_array_equal(actual['projection'],expected['projection'])
    test.assertEqual(gpu.snapshot(),cpu.snapshot())
    test.assertEqual(actual['branch_readbacks'],0)
    return actual


class MetalAcceptance(unittest.TestCase):
    def test_all_alu_weight_parity(self):
        rng=random.Random(2301)
        reference=Microcode('cpu')
        lines=['main:']
        expected=[]
        for op,arity in ALU_ARITY.items():
            cases=[(-2**31,-1,5),(2**31-1,1,-7),(0,0,-1),(-7,3,1)]
            cases += [tuple(rng.randrange(-2**31,2**31) for _ in range(3)) for _ in range(4)]
            for args in cases:
                args=args[:arity]
                name=f'%r{len(expected)}'
                lines.extend([f'{op} {name}, '+', '.join(map(str,args)),f'OUT {name}'])
                expected.append(reference.run(op,*args))
        lines.append('HALT')
        result=run('\n'.join(lines))
        self.assertEqual(result['error'],0)
        self.assertEqual(result['output'],expected)
        self.assertEqual(result['machine_launches'],1)
        self.assertEqual(result['fp64_services'],0)

    def test_div_mod_extended_randomized(self):
        rng=random.Random(36023)
        pairs=[(-2**31,-1),(-2**31,0),(2**31-1,0),(0,0),(-7,3),(7,-3),
               (-2**31,2**31-1),(2**31-1,-2**31)]
        pairs += [(rng.randrange(-2**31,2**31),rng.randrange(-2**31,2**31)) for _ in range(248)]
        session=Session(slots=1,cells=1)
        for operation in ('DIV','MOD'):
            for offset in range(0,len(pairs),16):
                lines=['main:']
                expected=[]
                for index,(a,b) in enumerate(pairs[offset:offset+16]):
                    if b==0:
                        value=-1 if operation=='DIV' else a
                    else:
                        quotient=abs(a)//abs(b)*(-1 if (a<0)!=(b<0) else 1)
                        value=quotient if operation=='DIV' else a-quotient*b
                        value=(value+2**31)%2**32-2**31
                    lines.extend([f'{operation} %r{index}, {a}, {b}',f'OUT %r{index}'])
                    expected.append(value)
                result=session.execute('\n'.join(lines+['HALT']))
                self.assertEqual((result['error'],result['output']),(0,expected))
                self.assertEqual(result['machine_launches'],1)

    def test_gcd_dynamic_input(self):
        import math
        lines=['main:']
        for name in ('a','b'):
            for byte in range(4):
                lines.append(f'IN %{name}{byte}')
                if byte:
                    lines.append(f'SHL %{name}{byte}, %{name}{byte}, {8*byte}')
            lines.extend([f'OR %{name}, %{name}0, %{name}1',
                          f'OR %{name}, %{name}, %{name}2',f'OR %{name}, %{name}, %{name}3'])
        lines.extend(['CMP.EQ %zero, %b, 0','BR %zero, exit, loop','loop:',
                      'MOD %r, %a, %b','ADD %a, %b, 0','ADD %b, %r, 0',
                      'BR %b, loop, exit','exit:','OUT %a','HALT'])
        source='\n'.join(lines)
        rng=random.Random(36024)
        pairs=[(0,0),(0,1),(1,0),(2**31-1,1),(2**31-1,2**31-2),
               (1836311903,1134903170),(1071,462),(462,1071)]
        pairs += [(rng.randrange(2**31),rng.randrange(2**31)) for _ in range(24)]
        session=Session(slots=1,cells=1)
        for a,b in pairs:
            incoming=a.to_bytes(4,'little')+b.to_bytes(4,'little')
            result=session.execute(source,input_bytes=incoming)
            self.assertEqual((result['error'],result['output']),(0,[math.gcd(a,b)]))
            self.assertEqual((result['machine_launches'],result['branch_readbacks']),(1,0))

    def test_original_integer_programs(self):
        for name in ('fibonacci','factorial','gcd','bit_operations','decimal_lexer','bootstrap_calc'):
            source=(SOURCE/(name+'.rnca')).read_text()
            incoming=b'+12 34\n*123 456' if name=='bootstrap_calc' else b' 55,0\n123!'
            result=run(source,input_bytes=incoming)
            self.assertEqual(result['error'],0,name)
            self.assertEqual(result['output'],original_run(source,input_bytes=incoming),name)
            self.assertEqual(result['machine_launches'],1)
        for data in (b'\x07',b'\x00',b'\xff'):
            source=(SOURCE/'branch_diamond.rnca').read_text()
            result=run(source,input_bytes=data)
            self.assertEqual(result['output'],original_run(source,input_bytes=data))

    def test_array_and_linked_list(self):
        # Read literal test programs without importing the CUDA-only test module.
        import ast
        tree=ast.parse((SOURCE/'test_main_memory.py').read_text())
        programs={node.targets[0].id:ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant)}
        for name,want in [('ARRAY',[0,15]),('LIST',[42])]:
            result=execute_pair(self,paired(slots=3,cells=3),programs[name])
            self.assertEqual((result['error'],result['output']),(0,want))
            self.assertEqual(result['machine_launches'],1)

    def test_session_cross_program_and_rollback(self):
        sessions=paired(rows=1,dimension=3,slots=4,cells=2,
                        protected=[1.,0.,0.],query=[0.,1.,1.])
        gpu,cpu=sessions
        for session in sessions:
            session.add_direction([1.,1.,0.],[6.])
        address=gpu.objects.data_ptr()
        a='main:\nALLOC %a, 1, 1\nALLOC %b, 2, 0\nSTORE %a, 0, 41\nRUPDATE %b\nCOMMIT\nOUT %a\nOUT %b\nHALT'
        result=execute_pair(self,sessions,a)
        self.assertEqual(result['output'],[256,257])
        for session in sessions:
            session.add_direction([1.,0.,1.],[8.])
        # Pass the ordinary handles from A as a four-byte little-endian stream.
        read='IN %lo\nIN %hi\nSHL %hi, %hi, 8\nOR %a, %lo, %hi\nIN %lo2\nIN %hi2\nSHL %hi2, %hi2, 8\nOR %b, %lo2, %hi2\n'
        data=b''.join(v.to_bytes(2,'little') for v in result['output'])
        b='main:\n'+read+'LOAD %old, %a, 0\nADD %v, %old, 1\nSTORE %a, 0, %v\nALLOC %new, 2, 1\nRUPDATE %new\nCOMMIT\nRPROJECT %new\nOUT %v\nHALT'
        result=execute_pair(self,sessions,b,input_bytes=data)
        self.assertEqual((result['output'],result['projection']),([42],[8.]))
        self.assertEqual(gpu.objects.data_ptr(),address)
        self.assertEqual(gpu.snapshot()['state'],[[0.,6.,8.]])
        before=gpu.snapshot()
        for session in sessions:
            session.add_direction([1.,1.,1.],[70.])
            session.set_limits((1e-9,1e-9,0.))
        c='main:\n'+read+'STORE %a, 0, 99\nFREE %b\nALLOC %wrong, 2, 2\nRUPDATE %wrong\nCOMMIT\nHALT'
        result=execute_pair(self,sessions,c,input_bytes=data)
        self.assertEqual(result['error'],7)
        self.assertEqual(gpu.snapshot(),before)

    def test_prior_commit_survives_budget_and_traps(self):
        sessions=paired(slots=2,cells=2)
        source='main:\nALLOC %a, 1, 1\nSTORE %a, 0, 17\nCOMMIT\nSTORE %a, 0, 99\nloop:\nJMP loop'
        result=execute_pair(self,sessions,source,limit=12)
        self.assertEqual(result['error'],1)
        self.assertEqual(sessions[0].snapshot()['objects'][0][:4],[1,1,1,17])
        before=sessions[0].snapshot()
        for source,error in [('main:\nFREE 9999\nHALT',10),
                              ('main:\nLOAD %x, 256, 1\nHALT',11),
                              ('main:\nSTORE 256, 0, 19\nHALT',2)]:
            result=execute_pair(self,sessions,source)
            self.assertEqual(result['error'],error)
            self.assertEqual(sessions[0].snapshot(),before)

    def test_generation_types_and_exhaustion(self):
        for command,error in [('LOAD %bad, %a, 0',10),('FREE %a',10),('RPROJECT %b',11)]:
            source='main:\nALLOC %a, 1, 1\nCOMMIT\nFREE %a\nCOMMIT\nALLOC %b, 1, 1\nCOMMIT\n'+command+'\nHALT'
            result=execute_pair(self,paired(slots=1,cells=1),source)
            self.assertEqual(result['error'],error)
        result=execute_pair(self,paired(slots=1,cells=1),
            'main:\nALLOC %a, 1, 1\nCOMMIT\nALLOC %b, 1, 1\nHALT')
        self.assertEqual(result['error'],9)

    def test_nonorthogonal_strict_and_query(self):
        # Same bounded hybrid example; test both branches and equality at 10.
        source=(SOURCE/'bidirectional_hybrid.rnca').read_text()
        for first,second,expected in ((7.,8.,2),(5.,9.,0),(4.,10.,0)):
            sessions=paired(rows=1,dimension=4,protected=[1.,0.,0.,0.],query=[0.,1.,1.,0.],
                            limits=(1e-12,1e-12,100.))
            for session in sessions:
                session.bank.state[:]=[[2.,0.,0.,0.]]
                for key,value in zip(np.eye(4)[1:]+[1.,0.,0.,0.],[first,second,11.]):
                    session.add_direction(key,[value])
            result=execute_pair(self,sessions,source)
            self.assertEqual((result['error'],result['output']),(0,[expected]))
            self.assertGreater(result['fp64_services'],0)

    def test_dynamic_recall_and_strict_precision(self):
        sessions=paired(rows=1,dimension=3,slots=3,cells=2,
                        protected=[1.,0.,0.],query=[0.,0.,1.],limits=(1e-12,1e-12,100.))
        for session in sessions:
            session.bank.state[:]=[[2.,0.,0.]]
            session.add_direction([1.,1.,0.],[8.])
            session.add_direction([1.,0.,1.],[11.])
        source='main:\nALLOC %a, 2, -1\nALLOC %b, 2, -1\nRUPDATE %a\nRUPDATE %b\nCOMMIT\nRRECALL %match\nRPROJECT %match\nHALT'
        result=execute_pair(self,sessions,source)
        self.assertEqual((result['error'],result['projection']),(0,[11.]))
        self.assertEqual(sessions[0].snapshot()['state'],[[2.,6.,9.]])
        self.assertEqual(sessions[0].bank.state.dtype,np.float64)
        # Successful FREE/rebind preserves physical representation information.
        sessions=paired(rows=1,dimension=3,slots=3,cells=2,
                        protected=[1.,0.,0.],query=[0.,0.,1.],limits=(1e-12,1e-12,100.))
        for session in sessions:
            session.bank.state[:]=[[2.,0.,0.]]
            session.add_direction([1.,1.,0.],[8.])
        source='main:\nALLOC %a, 2, -1\nRUPDATE %a\nCOMMIT\nFREE %a\nCOMMIT\nALLOC %b, 2, -1\nCOMMIT\nRPROJECT %b\nOUT %a\nOUT %b\nHALT'
        result=execute_pair(self,sessions,source)
        self.assertEqual((result['output'],result['projection']),([256,512],[8.]))
        # A continuous and exact COMMIT survive a later same-launch budget trap.
        sessions=paired(rows=1,dimension=2,slots=2,cells=1,
                        protected=[1.,0.],query=[0.,1.])
        for session in sessions:
            session.add_direction([1.,1.],[6.])
        source='main:\nALLOC %a, 1, 1\nALLOC %b, 2, 0\nSTORE %a, 0, 17\nRUPDATE %b\nCOMMIT\nSTORE %a, 0, 99\nloop:\nJMP loop'
        result=execute_pair(self,sessions,source,limit=12)
        self.assertEqual(result['error'],1)
        self.assertEqual(sessions[0].snapshot()['state'],[[0.,6.]])
        self.assertEqual(sessions[0].snapshot()['objects'][0][:4],[1,1,1,17])

    def test_runtime_undefined_read_checks(self):
        sessions=paired()
        for data,error,want in [(b'\x00',0,[9]),(b'\x01',12,[])]:
            source='main:\nIN %p\nBR %p, bad, good\ngood:\nADD %x, 0, 9\nJMP join\nbad:\nJMP join\njoin:\nOUT %x\nHALT'
            result=execute_pair(self,sessions,source,input_bytes=data)
            self.assertEqual((result['error'],result['output']),(error,want))

    def test_fp64_predicate_below_float32_resolution(self):
        sessions=paired(rows=1,dimension=2,protected=[1.,0.],query=[0.,1.],
                        limits=(1e-12,1e-12,1.))
        for session in sessions:
            session.add_direction([1.,1.],[1.+1e-10])
        source='main:\nALLOC %r, 2, 0\nRUPDATE %r\nCOMMIT\nQUERY.GT %p, 0, 1\nBR %p, yes, no\nyes:\nOUT 1\nHALT\nno:\nOUT 0\nHALT'
        result=execute_pair(self,sessions,source)
        self.assertEqual(result['output'],[1])
        self.assertEqual(float(np.float32(1.+1e-10)),1.)
        self.assertEqual(sessions[0].snapshot()['state'],[[0.,1.+1e-10]])

    def test_commit_survives_later_strict_failure(self):
        sessions=paired(rows=1,dimension=3,slots=3,cells=1,
                        protected=[1.,0.,0.],query=[0.,1.,0.],limits=(1e-12,1e-12,0.))
        for session in sessions:
            session.add_direction([1.,1.,0.],[6.])
            session.add_direction([1.,1.,1.],[70.])
        # First update would disturb another physical direction under zero collateral;
        # commit exact state first, then reject the continuous transaction.
        source='main:\nALLOC %a, 1, 1\nSTORE %a, 0, 17\nCOMMIT\nSTORE %a, 0, 99\nALLOC %b, 2, 0\nRUPDATE %b\nCOMMIT\nHALT'
        result=execute_pair(self,sessions,source)
        self.assertEqual(result['error'],7)
        snapshot=sessions[0].snapshot()
        self.assertEqual(snapshot['objects'][0][:4],[1,1,1,17])
        self.assertEqual(snapshot['state'],[[0.,0.,0.]])

    def test_retired_generation_and_recall_tie(self):
        sessions=paired(slots=2,cells=1)
        for session in sessions:
            session.objects[0,0]=8388607
        result=execute_pair(self,sessions,'main:\nALLOC %a, 1, 1\nCOMMIT\nOUT %a\nHALT')
        self.assertEqual(result['output'],[257])
        sessions=paired(rows=1,dimension=3,slots=2,cells=1,query=[0.,0.,0.])
        for session in sessions:
            session.add_direction([1.,0.,0.],[1.])
            session.add_direction([0.,1.,0.],[2.])
        source='main:\nALLOC %a, 2, 0\nALLOC %b, 2, 1\nCOMMIT\nRRECALL %match\nOUT %match\nHALT'
        result=execute_pair(self,sessions,source)
        self.assertEqual(result['output'],[256])

    def test_empty_input_budget_and_uncommitted(self):
        for source,limit,error in [('main:\nIN %x\nOUT %x\nHALT',3,0),
                                   ('main:\nJMP main',8,1),
                                   ('.object @x : i32 exact\nmain:\nWRITE @x, 1\nHALT',8,2)]:
            result=execute_pair(self,paired(),source,limit=limit)
            self.assertEqual(result['error'],error)


if __name__=='__main__':
    unittest.main()
