"""Run both paused direct-CI units with indexed, sharded histories."""
import argparse
import ast
import base64
import inspect
import json

from prepare_a100_5_23_32_35 import assignment
from prepare_compact_charge_trio import ROOT, ClearML, constant, digest, encoded, read, save_once
from prepare_control_census import enqueue_on_idle_four, register_derived_task
from prepare_trio_resumed_ci import WORKERS, POOLS, choose_width
from start_revised_structure_causal import replace_once
from v2v_worker_batch import require_batch

UNITS = (8, 26)
ENTRY = 'optimized_direct_pair.py'
FOLDER = ROOT / 'a100-pending-quartets-20261127'
PARENT = FOLDER / 'mixed-without-68-62.json'
TRIO_PIN = 'd46b004f2fa574f067265a38fd5f978e41367c531101f2c3e559ce2d0cb8ea10'


def direct_main():
    def checked_scan(db, census, math_env):
        meta = {k: json.loads(v) for k,v in db.execute("SELECT k,v FROM meta WHERE k IN ('schema','state','config')")}
        assert meta['schema'] == 'persistent_exclusive_completion_component_identity_v1'
        config = meta['config']['state']
        assert config['ci_weight'] == .5 and config['process_noise'] == .1
        assert meta['state']['events'] == census['events']
        assert sorted(r['component'] for r in census['by_component']) == sorted(
            row[0] for row in db.execute('SELECT component FROM component_catalog'))
        totals, samples, mean, cov = REPLAY
        assert totals['histories'] == census['totals']['late_histories']
        assert totals['ci_steps'] + totals['histories'] == census['totals']['late_history_steps']
        return dict(late_histories=totals['histories'], intermediate_CI_calls=totals['ci_steps'],
                    nonpositive_intermediates=totals['nonpositive'], sampled_trigger_witnesses=samples,
                    triggers_checked_with_independent_QR=totals['corrected_qr_match'],
                    final_states_differing_at_bit_level=totals['non_bitwise_states'],
                    max_abs_mean_error=mean, max_abs_covariance_error=cov)

    parser = ArgumentParser(add_help=False)
    parser.add_argument('--unit', type=int, required=True)
    args, _ = parser.parse_known_args()
    assert args.unit in (8, 26)
    os.environ['QUARTET_CI_UNIT'] = str(args.unit)
    row, = [r for r in json.loads((direct.ROOT/'direct-ci-catalog.json').read_bytes())['units'] if r['unit']==args.unit]
    os.environ['RBF_DIRECT_CI_MANIFEST'] = row['production_manifest_sha256']
    census.inspect = run_parallel
    late.scan = checked_scan
    direct.main()


def build(parent):
    reg = json.loads(PARENT.read_bytes())
    body = parent['script']['diff']
    assert parent['id'] == reg['task'] and reg['units'] == list(UNITS)
    assert parent['status'] == 'created' and not parent.get('last_worker') and digest(body.encode()) == reg['source_sha256']
    source = constant(body, 'DIRECT_SOURCE')
    assert constant(source, 'UNITS') == UNITS
    trio = (FOLDER / f'trio-ci-{TRIO_PIN}.py').read_text()
    assert digest(trio.encode()) == TRIO_PIN
    files = constant(trio, 'RANK_FILES')
    pin, packed = files.pop('quartet_resumed_ci.py')
    engine = base64.b64decode(packed, validate=True)
    assert digest(engine) == pin
    engine = replace_once(engine.decode(), 'import resumed_ci_case as resumed', 'from argparse import ArgumentParser')
    engine = replace_once(engine, 'direct.environment(Path(direct.__file__).parent,direct.PREFILTER)',
                          "direct.environment(Path(direct.__file__).parent,os.environ['RBF_DIRECT_CI_MANIFEST'])")
    lo, hi = engine.index("    proof=json.loads((work.parent/'charges.json')"), engine.index('    ctx=multiprocessing.')
    engine = engine[:lo] + '    groups=balance_ci(catalog,charges,WIDTH)\n' + engine[hi:]
    engine = replace_once(engine, 'def run_parallel(db,case):',
                          'inspect_frozen = census.inspect\n\ndef run_parallel(db,case):')
    engine = replace_once(engine, 'summary=census.inspect(db,case)', 'summary=inspect_frozen(db,case)')
    engine = replace_once(engine, 'QUARTET_CI_STEP ', 'V2V_DIRECT_STEP ')
    engine = engine[:engine.index('def main():')] + inspect.getsource(direct_main) + "\nif __name__=='__main__':\n    direct_main()\n"
    compile(engine, 'pending_direct_rank_checks.py', 'exec')
    raw = engine.encode()
    files['pending_direct_rank_checks.py'] = digest(raw), base64.b64encode(raw).decode()
    source = replace_once(source, assignment(source, 'POOLS'), f'POOLS = {WORKERS!r}')
    source = replace_once(source, '    sample_sha = verify_predecessor()', """    assert UNITS==PARALLEL_UNITS
    group=set(worker.rsplit(':gpu',1)[1].split(','))
    response=Session().send_request('workers','get_all',json={})
    response.raise_for_status()
    for peer in response.json()['data']['workers']:
        if (peer.get('task') or {}).get('id') not in (None,task.id) and peer['id'].startswith(worker.split(':')[0]+':'):
            assert ':gpu' in peer['id'] and group.isdisjoint(peer['id'].rsplit(':gpu',1)[1].split(','))
    sample_sha = verify_predecessor()""")
    source = replace_once(source, '        assert list(UNITS) in catalog[\'batches\']',
                          "        assert [60,69,26,8] in catalog['batches'] and set(UNITS)<={60,69,26,8}")
    source = replace_once(source, "sum(r['archive']['bytes']+r['database']['bytes'] for r in rows)",
                          "sum(r['archive']['bytes']+3*r['database']['bytes'] for r in rows)")
    source = replace_once(source, '        extract_package(root)', """        extract_package(root)
        for name,(pin,body) in RANK_FILES.items():
            raw=base64.b64decode(body,validate=True)
            assert hashlib.sha256(raw).hexdigest()==pin
            (root/name).write_bytes(raw)
        sys.path.insert(0,str(root))
        os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                          SQLITE_TMPDIR=str(root))
        plan=choose_width()
        os.environ['RBF_NUMERICAL_WIDTH']=str(plan['width'])
        print('PAIR_DIRECT_RESOURCES',worker,plan,flush=True)""")
    source = replace_once(source, "        result = work/'result.json'", "        archive.unlink()\n        result = work/'result.json'")
    source = replace_once(source, '        report = json.loads(result.read_bytes())',
                          """        ranks=work/'ci-ranks.json'
        with publish:
            assert task.upload_artifact(f'unit{unit}-direct-ci-ranks',ranks,wait_on_upload=True)
        report = json.loads(result.read_bytes())""")
    cpu = next(ast.get_source_segment(trio, n) for n in ast.parse(trio).body if getattr(n,'name',None)=='cpu_headroom')
    source = replace_once(source, 'def main():', cpu+'\n\n'+inspect.getsource(choose_width)+'\n\ndef main():')
    source = 'PARALLEL_UNITS='+repr(UNITS)+'\nRANK_FILES='+repr(files)+'\n'+source
    compile(source, ENTRY, 'exec')
    require_batch(dict(name='V2V optimized direct CI 8 26', script=dict(diff=source)))
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--approved-sha')
    args = p.parse_args()
    client = ClearML()
    parent = read(client, json.loads(PARENT.read_bytes())['task'])
    source = build(parent)
    pin = digest(source.encode())
    save_once(FOLDER / f'optimized-direct-pair-{pin}.py', source.encode())
    print(json.dumps(dict(bytes=len(source.encode()), sha256=pin, units=UNITS, queues=list(POOLS))), flush=True)
    if args.approved_sha is None:
        return
    assert args.approved_sha == pin
    job = register_derived_task(client, parent, 'V2V optimized direct CI 8 26 '+pin[:14], ENTRY, source)
    assert job['parent'] == parent['id'] and job['container']==parent['container']
    save_once(FOLDER/'optimized-direct-8-26.json', encoded(dict(task=job['id'], parent=parent['id'],
              units=list(UNITS), source_sha256=pin, placement_workers=list(WORKERS))))
    queue = enqueue_on_idle_four(client, job['id'], pool_hosts=POOLS) if job['status']=='created' else None
    print(job['id'], read(client, job['id'])['status'], queue, flush=True)


if __name__=='__main__':
    main()
