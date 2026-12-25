"""Run a program through the Metal backend, optionally checking the CPU VM."""
import argparse
import json
from pathlib import Path
from metal_backend import Session
from cpu_reference import CPUReference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program',type=Path)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--geometry',type=Path,help='JSON: session constructor options and directions [{key,value}]')
    parser.add_argument('--limit',type=int,default=10000)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--snapshot',action='store_true')
    args=parser.parse_args()
    config=json.loads(args.geometry.read_text()) if args.geometry else {}
    directions=config.pop('directions',[])
    session=Session(**config)
    reference=CPUReference(**config) if args.check else None
    for direction in directions:
        session.add_direction(direction['key'],direction['value'])
        if reference is not None:
            reference.add_direction(direction['key'],direction['value'])
    source=args.program.read_text()
    incoming=args.input.read_bytes() if args.input else b''
    result=session.execute(source,input_bytes=incoming,limit=args.limit)
    if reference is not None:
        expected=reference.execute(source,input_bytes=incoming,limit=args.limit)
        for key in ('error','output','projection','integer_state','instructions'):
            if expected[key]!=result[key]:
                raise AssertionError((key,expected[key],result[key]))
        if session.snapshot()!=reference.snapshot():
            raise AssertionError('session snapshot mismatch')
        result['cpu_parity']=True
    if args.snapshot:
        result['snapshot']=session.snapshot()
    print(json.dumps(result,indent=2))
    if result['error']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
