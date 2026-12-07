"""Prepare the 0094 collector on Linux; preserve the original numerical gates.

This prepares files only. It neither repeats source transmission nor executes
oracles, a collector, or an index join.
"""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import sys


ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
PREVIOUS = Path('/home/lbin/rbf0094-cache8-collection-20261110')
FROZEN = Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    source = PREVIOUS / 'collect_cache8.py'
    assert sha(source) == 'e543b3f9b40a0ef48e07aaf5ce9fa36b37694ecee31afc97c1a5d3f0262ec6df'
    accept = FROZEN / 'source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py'
    assert sha(accept) == '7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
    original = source.read_text()
    anchor = "spec.loader.exec_module(common)\n"
    assert original.count(anchor) == 1
    mapping = " common.B=Path(" + repr(str(FROZEN)) + ")\n"
    candidate = original.replace(anchor, anchor + mapping)
    assert candidate.replace(mapping, '') == original
    compile(candidate, 'collect_cache8_mapped.py', 'exec')
    assert ast.dump(ast.parse(candidate.replace(mapping, '')), include_attributes=False) == ast.dump(ast.parse(original), include_attributes=False)
    ROOT.mkdir(exist_ok=True)
    output = ROOT / 'collect_cache8_mapped.py'
    with output.open('x') as stream:
        stream.write(candidate)
    proof = dict(
        at=datetime.datetime.now().astimezone().isoformat(),
        original_collector=dict(path=str(source), sha256=sha(source)),
        prepared_collector=dict(path=str(output), bytes=output.stat().st_size, sha256=sha(output)),
        frozen_accept=dict(path=str(accept), sha256=sha(accept)),
        only_frozen_postcondition_source_root_mapped=True,
        reverse_mapping_byte_identical=True,
        original_numerical_factor_source_and_container_gates_preserved=True,
        actual_collection_executed=False,
        source_transfer_repeated=False,
        numeric_execution=False,
        index_updated=False,
    )
    with (ROOT / '0094-collector-preparation.json').open('x') as stream:
        json.dump(proof, stream, indent=2)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
