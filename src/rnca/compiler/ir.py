"""Backend-neutral CFG/SSA/dependence IR shared by C and RASM frontends.

The source ISA remains RASM. This module decodes assembled RASM into a common
control/data graph used for validation, scheduling-region discovery and backend
planning; it does not replace the existing weight ALU or state runtime.
"""
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path
import sys


TERMINATORS = {'BR', 'JMP', 'HALT'}
PURE_ALU = {'ADD','SUB','MUL','DIV','MOD','AND','OR','XOR','SHL','SHR','SAR','NOT','NEG','SELECT',
            'CMP.EQ','CMP.NE','CMP.LT','CMP.LE','CMP.GT','CMP.GE',
            'CMP.UEQ','CMP.UNE','CMP.ULT','CMP.ULE','CMP.UGT','CMP.UGE'}
STATE_READS = {'READ','LOAD','RRECALL','QUERY.GT','PROJECT','RPROJECT'}
STATE_WRITES = {'WRITE','STORE','ALLOC','FREE','UPDATE','RUPDATE'}
BARRIERS = {'COMMIT'}


@dataclass
class IRNode:
    id: str
    op: str
    args: tuple[str, ...]
    dest: str | None
    block: str
    index: int
    pure: bool
    effect: str | None = None
    deps: set[str] = field(default_factory=set)
    uses: dict[str, list[str]] = field(default_factory=dict)
    resource: str | None = None
    contract: str | None = None


@dataclass
class Block:
    name: str
    start: int
    stop: int
    successors: list[str] = field(default_factory=list)
    predecessors: list[str] = field(default_factory=list)


@dataclass
class ProgramIR:
    entry: str
    blocks: dict[str, Block]
    nodes: list[IRNode]
    phis: dict[str, dict[str, list[str]]]
    raw_code: list[tuple[str, tuple[str, ...]]]
    labels: dict[str, int]
    edges: list[tuple[str, str, str]]
    contract_boundaries: list[int]
    contract_definitions: dict[str, list[str]] = field(default_factory=dict)

    def schedule(self):
        """Build dependency-safe pure regions and topological compute layers."""
        regions=[]
        by_block={name:[] for name in self.blocks}
        for node in self.nodes: by_block[node.block].append(node)
        for block_name, block in self.blocks.items():
            current=[]
            def flush():
                if not current:return
                ids=list(current);idset=set(ids);levels={}
                for nid in ids:
                    node=next(n for n in self.nodes if n.id==nid)
                    levels[nid]=max((levels.get(dep,0)+1 for dep in node.deps if dep in idset),default=0)
                layers=[]
                for level in range(max(levels.values(),default=-1)+1):
                    layers.append([nid for nid in ids if levels[nid]==level])
                regions.append({'blocks':[block_name],'nodes':ids,'kind':'pure',
                                'layers':layers,'critical_path':len(layers)})
                current.clear()
            for node in by_block[block_name]:
                if node.pure: current.append(node.id)
                else:
                    flush()
                    regions.append({'blocks':[block_name],'nodes':[node.id],
                                    'kind':node.effect or 'control','layers':[[node.id]],'critical_path':1})
            flush()
        return regions

    def to_dict(self):
        return {
            'ir_version':1,'entry':self.entry,
            'blocks':{name:{'start':b.start,'stop':b.stop,'successors':b.successors,'predecessors':b.predecessors}
                      for name,b in self.blocks.items()},
            'nodes':{n.id:{'op':n.op,'args':list(n.args),'dest':n.dest,'block':n.block,
                           'index':n.index,'pure':n.pure,'effect':n.effect,
                           'deps':sorted(n.deps),'uses':n.uses,'resource':n.resource,'contract':n.contract} for n in self.nodes},
            'phis':self.phis,'edges':[list(x) for x in self.edges],
            'schedule':self.schedule(),'contract_boundaries':self.contract_boundaries,
            'contract_definitions':self.contract_definitions,
            'streams':{n.id:('compute' if n.pure else n.effect or 'control') for n in self.nodes},
            'raw_rasm_instructions':len(self.raw_code)
        }


def build_rasm_ir(source: str) -> ProgramIR:
    # Import the canonical assembler so C and handwritten RASM share validation.
    rasm_root=str(Path(__file__).resolve().parents[1])
    if rasm_root not in sys.path: sys.path.insert(0,rasm_root)
    from rasm import ALU_ARITY, assemble
    slots, labels, code, entry = assemble(source)
    del slots
    n=len(code)
    leaders={labels[entry]}
    leaders.update(labels.values())
    for i,(op,args) in enumerate(code):
        if op=='BR': leaders.update((labels[args[1]],labels[args[2]]))
        elif op=='JMP': leaders.add(labels[args[0]])
        if op in TERMINATORS and i+1<n: leaders.add(i+1)
    starts=sorted(leaders)
    blocks={}
    index_block={}
    for j,start in enumerate(starts):
        stop=starts[j+1] if j+1<len(starts) else n
        name=next((label for label,pc in labels.items() if pc==start),f'bb{start}')
        blocks[name]=Block(name,start,stop)
        for pc in range(start,stop): index_block[pc]=name
    label_block={label:index_block[pc] for label,pc in labels.items()}
    ordered=list(blocks.values())
    for block in ordered:
        op,args=code[block.stop-1]
        if op=='BR': targets=[label_block[args[1]],label_block[args[2]]]
        elif op=='JMP': targets=[label_block[args[0]]]
        elif op=='HALT': targets=[]
        else: targets=[index_block[block.stop]] if block.stop<n else []
        block.successors=list(dict.fromkeys(targets))
        for target in block.successors: blocks[target].predecessors.append(block.name)
    entry_block=label_block[entry]
    reachable_blocks=set();queue=[entry_block]
    while queue:
        current=queue.pop()
        if current in reachable_blocks: continue
        reachable_blocks.add(current);queue.extend(blocks[current].successors)

    # Reaching definitions are sets so joins and loop-carried values are explicit.
    regs=sorted({arg for _,args in code for arg in args if arg.startswith('%')})
    defs_by_pc={i:args[0] for i,(op,args) in enumerate(code) if op in ALU_ARITY or op in {'READ','IN','LOAD','QUERY.GT','ALLOC','RRECALL'}}
    in_defs={b.name:{r:set() for r in regs} for b in ordered}
    out_defs={b.name:{r:set() for r in regs} for b in ordered}
    changed=True
    while changed:
        changed=False
        for block in ordered:
            incoming={r:set() for r in regs}
            if block.predecessors:
                for pred in block.predecessors:
                    for r in regs: incoming[r] |= out_defs[pred][r]
            outgoing={r:set(v) for r,v in incoming.items()}
            for pc in range(block.start,block.stop):
                if pc in defs_by_pc:
                    dest=defs_by_pc[pc];outgoing[dest]={f'i{pc}'}
            if incoming!=in_defs[block.name] or outgoing!=out_defs[block.name]:
                in_defs[block.name]=incoming;out_defs[block.name]=outgoing;changed=True

    contracts={}; contract_definitions={}; active=None; contract_boundaries=[]; instruction_index=0
    for raw in source.splitlines():
        line=raw.split(';',1)[0].strip()
        if line.startswith('.contract ') and line.endswith('{'):
            active=line.split()[1];contract_definitions.setdefault(active,[])
        elif active:
            if line=='}': active=None
            elif line: contract_definitions[active].append(line)
        elif not line or line.startswith('.') or line.endswith(':'):
            continue
        else:
            contracts[instruction_index]=None
            if line=='COMMIT': contract_boundaries.append(instruction_index)
            instruction_index+=1
    phis={};nodes=[];edges=[];last_effect=[];read_effects=[];last_commit=None
    last_writer={}; readers_since_write={}; reg_writer={}; reg_readers={}
    for block in ordered:
        reaching={r:set(v) for r,v in in_defs[block.name].items()}
        for reg,defs in list(reaching.items()):
            if len(defs)>1:
                incoming=sorted(defs); phis.setdefault(block.name,{})[reg]=incoming
                phi_id=f'phi:{block.name}:{reg}'
                nodes.append(IRNode(phi_id,'PHI',tuple(incoming),reg,block.name,block.start,False,'phi',set(incoming),{}))
                for definition in incoming: edges.append((definition,phi_id,'phi-input'))
                reaching[reg]={phi_id}
        for pc in range(block.start,block.stop):
            op,args=code[pc];nid=f'i{pc}'
            if op in ALU_ARITY: dest=args[0]; operands=args[1:]
            elif op in {'READ','IN','LOAD','QUERY.GT','ALLOC','RRECALL'}: dest=args[0]; operands=args[1:]
            else: dest=None;operands=args
            uses={};deps=set()
            for arg in operands:
                if arg.startswith('%'):
                    defs=reaching[arg]
                    if not defs and index_block[pc] in reachable_blocks:
                        raise ValueError(f'undefined temporary {arg} at instruction {pc}')
                    uses[arg]=sorted(defs)
                    for definition in defs:
                        deps.add(definition)
                        edges.append((definition,nid,'RAW'))
                    reg_readers.setdefault(arg,set()).add(nid)
            effect=None
            if op in STATE_READS: effect='state_read'
            elif op in STATE_WRITES: effect='state_write'
            elif op in BARRIERS: effect='commit'
            elif op in {'BR','JMP','HALT'}: effect='control'
            pure=op in PURE_ALU
            resource=None
            if op in {'READ','WRITE'}: resource=args[1] if op=='READ' else args[0]
            elif op in {'LOAD','STORE','ALLOC','FREE','UPDATE','PROJECT','QUERY.GT','RUPDATE','RPROJECT','RRECALL'}: resource='*'
            if effect in {'state_read','state_write'}:
                keys=['*'] if resource=='*' else [resource,'*']
                if effect=='state_read':
                    for key in keys:
                        if key in last_writer:
                            deps.add(last_writer[key]);edges.append((last_writer[key],nid,'RAW'))
                        readers_since_write.setdefault(key,set()).add(nid)
                else:
                    for key in keys:
                        if key in last_writer:
                            deps.add(last_writer[key]);edges.append((last_writer[key],nid,'WAW'))
                        for reader in readers_since_write.get(key,set()):
                            deps.add(reader);edges.append((reader,nid,'WAR'))
                        last_writer[key]=nid;readers_since_write[key]=set()
            if effect=='commit':
                deps.update(last_writer.values())
                for prior in last_writer.values(): edges.append((prior,nid,'COMMIT'))
                for reads in readers_since_write.values():
                    deps.update(reads);edges.extend((reader,nid,'COMMIT') for reader in reads)
                last_writer={'*':nid};readers_since_write={'*':set()}
            node=IRNode(nid,op,tuple(args),dest,index_block[pc],pc,pure,effect,deps,uses,
                        resource,contracts.get(pc))
            # Conservative global state ordering preserves alias and transaction semantics.
            if effect in {'state_read','state_write','commit'}:
                for prior in last_effect: deps.add(prior)
                if effect=='state_read':
                    if last_commit: deps.add(last_commit)
                    read_effects.append(nid)
                elif effect=='state_write':
                    deps.update(read_effects);read_effects.clear()
                else:
                    deps.update(read_effects);read_effects.clear();last_commit=nid
                last_effect.append(nid)
            if dest:
                if dest in reg_writer: edges.append((reg_writer[dest],nid,'WAW'))
                for reader in reg_readers.get(dest,set()): edges.append((reader,nid,'WAR'))
                reg_writer[dest]=nid;reg_readers[dest]=set()
                reaching[dest]={nid}
            nodes.append(node)
            if op in TERMINATORS:
                for succ in blocks[node.block].successors: edges.append((node.block,succ,op.lower()))
    # Expose join values as explicit phi records and dependencies. These are used
    # by the scheduler to avoid fusing across ambiguous state versions.
    return ProgramIR(entry_block,blocks,nodes,phis,code,labels,edges,contract_boundaries,contract_definitions)
