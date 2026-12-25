import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
COMPILER = Path(__file__).with_name('c2rasm.py')
RASM = ROOT / 'src/rnca/rasm.py'
EXAMPLES = Path(__file__).with_name('examples')


def run_case(source, expected):
    import importlib.util
    spec = importlib.util.spec_from_file_location('rnca_rasm', RASM)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    compiled = subprocess.run([sys.executable, str(COMPILER), str(EXAMPLES / source), '--graph', '/tmp/rnca-c2rasm-graph.json'], check=True, capture_output=True, text=True)
    actual = module.run(compiled.stdout)
    assert actual == [expected], (source, actual, expected)
    graph = json.loads(Path('/tmp/rnca-c2rasm-graph.json').read_text())
    assert 'control' in graph['streams'].values()
    assert 'compute' in graph['streams'].values()


def test_sum_for_loop():
    run_case('sum.c', 15)


def test_branch():
    run_case('branch.c', 29)


if __name__ == '__main__':
    test_sum_for_loop()
    test_branch()
    print('c2rasm: PASS')
