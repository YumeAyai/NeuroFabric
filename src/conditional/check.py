"""Real shader execution. Text accounting only uses scripted calls."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys

from engine import Session, Fault, LIMIT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"research"))
from estimate_protocol import ROOT, Tokenizer, count_call, count_echo


def verify(s):
    rng = random.Random(12345)
    checks = Counter()

    def expect(q, wanted, factor=True):
        actual = s.run(q, factor)
        assert actual == str(wanted), (q, wanted, actual)
        checks['values_and_commits'] += 1
        return actual

    def error(q, wanted):
        try:
            s.run(q) if isinstance(q,str) else s._submit(q)
        except Fault as exc:
            assert str(exc)==wanted, (q, str(exc), wanted)
            checks[wanted] += 1
        else:
            raise AssertionError(q)

    error('r7','empty or stale slot')
    expect('r0=999999999999*999999999999','OK')
    expect('r0',999999999999**2)
    old_read = s.bind('r0')
    old_store = s.bind('r0=7')
    expect('r0=42','OK')
    error(old_read,'empty or stale slot')
    error(old_store,'empty or stale slot')
    expect('r0',42)
    expect('r0 if 1 else r7',42)
    expect('7 if 1 else 1%0',7)
    expect('7 if 1 else (4 if 0 else 1%0)',7)
    expect('(1%0 if 1 else 2) if 0 else 7',7)
    expect('123 if 0 else (4 if 0 else 5)',5)
    expect('r0%97 if 1 else r0%0',42)
    expect('r0%0 if 0 else r0%97',42)
    expect('0*999999999999999999999999',0)
    expect(f'{LIMIT-1}%9999',(LIMIT-1)%9999)
    expect(f'1 if 1 else {LIMIT-1}*2',1)
    for q, why in [('1%0','zero divisor'),('1%10000','modulus too large'),
                   (f'{LIMIT-1}+1','overflow'),(f'{LIMIT-1}*{LIMIT-1}','overflow'),
                   ('r0%0 if 1 else r0%7','zero divisor'),('r7','empty or stale slot')]:
        error('r0='+q,why)
        expect('r0',42)
    for q in ['r8','-1','1/2',str(LIMIT),'r1=r2=1','r0=1; r1=2','__import__("os")',
              'r0='+'+'.join(str(i) for i in range(40))]:
        try:
            s.bind(q)
        except (ValueError, SyntaxError):
            checks['parser_rejections'] += 1
        else:
            raise AssertionError(q)
    shadow = {}
    for i in range(1000):
        slot = f'r{i%8}'
        a,b = [rng.randrange(10**12) for _ in range(2)]
        m,t,x,y = (rng.randrange(1,10000) for _ in range(4))
        t %= m+1
        product = a*b
        expect(f'{slot}={a}*{b}','OK')
        shadow[slot] = product
        test = f'{slot}%{m}<{t}'
        q = f'{slot}%{x} if {test} else {slot}%{y}'
        choice = product%m < t
        checks['true' if choice else 'false'] += 1
        result = product%(x if choice else y)
        expect(q,result)
        expect(q,result,False)
        # Exactly one arm would fault. On failure the old value must survive.
        guarded = f'{slot}={slot}%{x} if {test} else {slot}%0'
        if choice:
            expect(guarded,'OK')
            shadow[slot] = result
        else:
            error(guarded,'zero divisor')
        expect(slot,shadow[slot])
        other = rng.choice(list(shadow))
        expect(f'{other}%97+{slot}%89',shadow[other]%97+shadow[slot]%89)
    for name, value in shadow.items():
        expect(name,value)
    return dict(sequences=1000, seed=12345, assertions=dict(checks), mismatches=0)


def compare(s):
    tok = Tokenizer.from_file(str(ROOT/'work/qwen-base/tokenizer.json'))
    with (HERE.parents[1]/'outputs/artifacts/calc_fast/qwen_calls.csv').open() as f:
        pairs = [list(map(int,row['expr'].split('*'))) for row in csv.DictReader(f)
                 if row['group']=='mul12']
    assert len(pairs)==100
    totals, examples = {}, {}
    python_counts = Counter()
    for a,b in pairs:
        p = a*b
        expected = str(p%(97 if p%7<3 else 89))
        # Stateful Python with precisely the same two expression strings.
        # Only execute these fixed operations, never eval model output.
        register = a*b
        python_answer = str(register%97 if register%7<3 else register%89)
        python_trace = [(f'r0={a}*{b}','OK'),('r0%97 if r0%7<3 else r0%89',python_answer)]
        for q, value in python_trace:
            python_counts['request_positions'] += count_call(tok,q)
            python_counts['reply_positions'] += count_echo(tok,value)
        for mode in ('split','guarded','factored','all_known'):
            costs = totals.setdefault(mode,Counter())
            trace = []

            def call(q):
                value = s.run(q, factor=(mode!='guarded'))
                costs.update(s.last)
                costs['request_positions'] += count_call(tok,q)
                costs['reply_positions'] += count_echo(tok,value)
                trace.append([q,value,s.last])
                return value

            if mode == 'all_known':
                # All information was disclosed at the outset. Repeated product
                # is shared by compiler CSE; one call, no persistent slot.
                actual = call(f'({a}*{b})%(97 if ({a}*{b})%7<3 else 89)')
            else:
                assert call(f'r0={a}*{b}')=='OK'
                # A *single* new user turn discloses both test and alternatives.
                if mode=='split':
                    rem = int(call('r0%7'))
                    assert rem==p%7
                    actual = call('r0%97' if rem<3 else 'r0%89')
                else:
                    actual = call('r0%97 if r0%7<3 else r0%89')
            assert actual==expected, (mode,trace,expected)
            if mode=='factored':
                assert [(q,v) for q,v,_ in trace] == python_trace
            examples.setdefault(mode,trace)
    for costs in totals.values():
        costs['positions'] = costs['request_positions']+costs['reply_positions']
        costs['transfer'] = costs['upload']+costs['readback']
    avg = {k:{field:v/len(pairs) for field,v in counts.items()} for k,counts in totals.items()}
    savings = {k: round(100*(1-avg['factored'][k]/v),2) for k,v in avg['split'].items()}
    python_counts['positions'] = sum(python_counts.values())
    python_mean = {k:v/len(pairs) for k,v in python_counts.items()}
    assert all(avg['factored'][k]==v for k,v in python_mean.items())
    return dict(cases=len(pairs), mean=avg, stateful_python=python_mean,
                saving_pct_vs_split=savings, first=examples,
                scope="Scripted P3 positions, actual GL API payload bytes. No LM inference or hardware speed claim.")


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--software',action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Assertions required")
    with Session(args.software) as session:
        result = dict(renderer=session.info, tests=verify(session), benchmark=compare(session),
                      shader_dispatches=session.seq)
        print(json.dumps(result,indent=2))
