"""Candidate only: preserve failed0010; reuse six reports, run original factors once.

Run only in the original frozen Linux image after a new explicit grant. This
does not turn the original failed container into a successful attempt and does
not authorize the separately conditional original-seven source transfer.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import signal
import sys
import time

CONTRACT_SHA = 'a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469'
RUNNER_SHA = '767e373b5d9e94b1d8315a53f3da301c05eb133f55305e97d5b7837570ced5d7'
ACCEPT_SHA = '7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
SCHEDULE_SHA = 'e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e'
DATABASE_SHA = '36a488223666ccdce415a3ff59e02a37d6a283d61b0871aaba80cf57ed6521d9'
ORIGIN = 1626159832101030
PINS = {
    'sequence-numeric-result.json': '5a58086b49a7f99952f7bcc666679ea1e967b4bd218954a271f677c6226dc5f6',
    'independent-storage.json': '5f9051b5c52412e46b59a290849aad9414dc981c67f6bb0f5208cb90692f70e3',
    'structural-parse-optimization.json': 'b246c5a9511bb7edca683c17aab35333aa674c3fe97b5077fcb77d60b4f5747f',
}


def sha(path):
    path = Path(path)
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    after = path.stat()
    assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
    return h.hexdigest()


def corrected_contract(contract, schedule):
    assert contract['sequence_id'] == '0010' and contract['seed'] == 1337
    assert contract['expected_events'] == 124
    assert contract['factor_origin_us'] == 1626159837199045
    origin = schedule['origin_us_by_sequence']['0010']
    assert type(origin) is int and origin == ORIGIN
    assert schedule['cache_manifest_sha256'] == '4882abe1c88c48559ba188afad45ef2d3be630dd5e79f90e265ea0bc6be39f7a'
    assert sum(e['sequence_id'] == '0010' for e in schedule['events']) == 124
    candidate = dict(contract)
    candidate['factor_origin_us'] = origin
    assert {key for key in candidate if candidate[key] != contract[key]} == {'factor_origin_us'}
    return candidate


def validate_grant(grant, entry_sha):
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == '0010_failed_attempt_factor_origin_only_repair_once'
    assert grant['entry_sha256'] == entry_sha
    assert grant['execution_count'] == 1 and grant['automatic_retry'] is False
    assert grant['original_failed_container'] == '6df35b02d4e69abc70eda246f400688ca1ab4e1a46490eb0455661fdef55bac1'
    assert grant['factor_rows'] == 2003 and grant['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert grant['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert grant['rerun_six_oracles'] is False and grant['delete_data'] is False
    assert grant['source7_transfer_authorized_by_this_grant'] is False


def six_report_postconditions(old, accept_source):
    v = old / 'output/verification'
    docs = {}
    for name, checksum in PINS.items():
        assert sha(v / name) == checksum
        docs[name] = json.loads((v / name).read_bytes())
    r = docs['sequence-numeric-result.json']
    assert r['contract_sha256'] == CONTRACT_SHA
    assert r['sequence_id'] == '0010' and r['seed'] == 1337
    assert r['original_six_checks_complete_with_source_bound_parser'] is True
    assert r['original_database_sha256'] == '1a42ed6988c9291678eabf8b190cc799327c0efe4e951c47f463554519dd1678'
    assert r['compact_database_sha256'] == DATABASE_SHA
    n = r['numeric']
    assert n['targets']['events'] == 124 and n['targets']['labels'] == 148075
    assert n['causal']['observations'] == 2003
    for key in ['structure', 'fresh_state', 'action', 'runtime_raw_cache203_context', 'targets']:
        assert n[key]['atol'] == n[key]['rtol'] == 1e-8
    s = docs['independent-storage.json']
    assert s['all_raw_witness_SHA_pass'] is True and s['witnesses'] == 24855 and s['typed_tables'] == 374
    assert sha(accept_source) == ACCEPT_SHA
    tree = ast.parse(accept_source.read_text())
    fn = next(x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == 'verify_sequence')
    body = [x for x in fn.body if isinstance(x, (ast.Assert, ast.For))][1:]
    assert len(body) == 3 and not any(isinstance(x, ast.Call) for z in body for x in ast.walk(z))
    env = dict(structure=n['structure'], causal=n['causal'], fresh=n['fresh_state'], action=n['action'], targets=n['targets'], features=n['runtime_raw_cache203_context'])
    exec(compile(ast.Module(body=body, type_ignores=[]), str(accept_source), 'exec'), env)
    return dict(original_six_report_postconditions_passed=True, original_accept_source_sha256=ACCEPT_SHA,
                reused_report_sha256=PINS, six_oracles_reexecuted=False)


def execute(args):
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert sha(args.authorization) == args.authorization_sha256
    validate_grant(json.loads(args.authorization.read_bytes()), sha(Path(__file__)))
    assert not args.output.exists()
    args.output.mkdir()
    started = time.monotonic()
    def save(name, value):
        with (args.output / name).open('x') as stream:
            json.dump(value, stream, indent=2)
    def timeout(*unused):
        raise TimeoutError('original 14400-second wall guard reached')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(14400)
    try:
        assert sha(args.old / 'sequence0010-payload-cache-retry-contract.json') == CONTRACT_SHA
        c = json.loads((args.old / 'sequence0010-payload-cache-retry-contract.json').read_bytes())
        assert sha(args.schedule) == SCHEDULE_SHA
        candidate = corrected_contract(c, json.loads(args.schedule.read_bytes()))
        post = six_report_postconditions(args.old, args.accept_source)
        save('six-report-reuse-postconditions.json', post)
        database = args.old / 'output/verification/rbf-one-database-awlahkuz/state.sqlite'
        assert database.stat().st_size == 1039708160 and sha(database) == DATABASE_SHA
        runner = args.old / 'run_sequence0010_payload_cache_retry.py'
        assert sha(runner) == RUNNER_SHA
        spec = importlib.util.spec_from_file_location('unchanged_original0010_factor_entry', runner)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        result = original.independent_original_factors(database, candidate)
        assert result['rows'] == 2003 and result['atol'] == result['rtol'] == 1e-4
        save('original-factors.json', dict(sequence='0010', source_task=c['task_id'],
             original_database_SHA='1a42ed6988c9291678eabf8b190cc799327c0efe4e951c47f463554519dd1678',
             factor_report=result, original_ATOL_RTOL=[1e-4, 1e-4],
             origin_from_original_frozen_schedule=ORIGIN, schedule_SHA256=SCHEDULE_SHA))
        assert sha(database) == DATABASE_SHA
        six_report_postconditions(args.old, args.accept_source)
        assert sha(runner) == RUNNER_SHA and sha(args.schedule) == SCHEDULE_SHA
        save('terminal.json', dict(status='completed', factor_rows=2003,
             elapsed_seconds=time.monotonic()-started, factor_report_sha256=sha(args.output/'original-factors.json'),
             original_container_still_failed=True, six_oracles_reexecuted=False,
             original_seven_source_SHA_join_still_required=True, full_sequence_qualified=False,
             data_deleted=False, new_resource_caps=False, GPU_disabled=False))
    except BaseException as exc:
        save('failure.json', dict(error_type=type(exc).__name__, error=str(exc),
             elapsed_seconds=time.monotonic()-started, automatic_retry=False, outputs_preserved=True))
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for name in ['old', 'schedule', 'accept-source', 'authorization', 'output']:
        ap.add_argument('--'+name, required=True, type=Path)
    ap.add_argument('--authorization-sha256', required=True)
    execute(ap.parse_args())
