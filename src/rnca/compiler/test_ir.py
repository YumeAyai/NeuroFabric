"""Shared backend-neutral C/RASM CFG, SSA and dependence tests."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
RNCA=HERE.parents[1]
sys.path.insert(0,str(RNCA))
sys.path.insert(0,str(HERE))
from c2rasm import Compiler, parse_c
from ir import build_rasm_ir


def test_c_and_rasm_share_identical_ir():
    c_path=HERE/'examples'/'branch.c'
    c_program,_=Compiler().compile(parse_c(c_path))
    c_ir=build_rasm_ir(c_program).to_dict()
    r_ir=build_rasm_ir((HERE/'examples'/'branch_equiv.rnca').read_text()).to_dict()
    assert c_ir==r_ir
    assert set(c_ir['blocks'])=={'main','then3','else4','join5'}
    # The C frontend lowers a branch join through an exact shadow object
    # and COMMIT, so the join is modelled by state edges, not SSA phis.
    assert c_ir['phis']=={}
    assert c_ir['contract_boundaries']
    assert any(edge[2]=='COMMIT' for edge in c_ir['edges'])
    assert any(edge[2]=='RAW' for edge in c_ir['edges'])
    assert any(edge[2] in {'br','jmp'} for edge in c_ir['edges'])


def test_ssa_join_exposes_phi():
    source='''.machine RNCA
.version 0.1
.entry main
main:
ADD %x, 1, 2
CMP.GT %c, %x, 0
BR %c, yes, no
yes:
ADD %x, 10, 1
JMP join
no:
ADD %x, 20, 2
JMP join
join:
OUT %x
HALT
'''
    graph=build_rasm_ir(source).to_dict()
    assert set(graph['phis'])=={'join'}
    assert '%x' in graph['phis']['join']
    assert sum(node['op']=='PHI' for node in graph['nodes'].values())==1
    assert any(edge[2]=='phi-input' for edge in graph['edges'])


def test_independent_compute_layers():
    source='''.machine RNCA
.version 0.1
.entry main
main:
ADD %a, 1, 2
ADD %b, 3, 4
MUL %c, %a, %b
OUT %c
HALT
'''
    ir=build_rasm_ir(source)
    layers=[r['layers'] for r in ir.schedule() if r['kind']=='pure'][0]
    assert layers[0]==['i0','i1']
    assert layers[1]==['i2']


def test_memory_effect_and_commit_edges():
    source='''.machine RNCA
.version 0.1
.object @x : i32 exact
.entry main
main:
ADD %a, 7, 0
WRITE @x, %a
COMMIT
READ %b, @x
OUT %b
HALT
'''
    ir=build_rasm_ir(source)
    kinds={e[2] for e in ir.edges}
    assert {'RAW','COMMIT'} <= kinds
    assert ir.contract_boundaries==[2]


if __name__=='__main__':
    test_c_and_rasm_share_identical_ir()
    test_ssa_join_exposes_phi()
    test_independent_compute_layers()
    test_memory_effect_and_commit_edges()
    print('shared CFG/SSA/compute layers/state dependencies: PASS')
