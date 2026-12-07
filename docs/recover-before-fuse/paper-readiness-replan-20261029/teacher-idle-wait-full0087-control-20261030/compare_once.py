"""One local paired control of the frozen teacher3407 oracle idle-wait setting.

Original sealed 0087 bytes, current legacy-payload reader, complete raw-label
and trajectory oracles. Both arms use the same qualified per-tree jumps parse. Only the candidate
child environment sets OPENBLAS_THREAD_TIMEOUT=4; no thread counts change. Every label's returned value is byte-compared.
Timing instrumentation is identical in both fresh child processes. This is
neither an isolated resource benchmark nor a change to a running teacher.
"""
from pathlib import Path
import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

HERE = Path(__file__).resolve().parent
PLAN = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
REPO = PLAN.parents[2]
BASE = Path('/Volumes/Data/test/recover-before-fuse')
T = REPO / 'docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027'
SOURCE = T / 'relative-tolerance-contract-v2/control-inputs/source/independent-storage-v2'
READER = T / 'full46-source-preserving-candidate/a100-full46-payload-cache-preparation-20261028/entry/verification-reader.py'
JUMPS = PLAN / 'prefix-jumps-once-candidate/jumps_once.py'
CONTROLS = PLAN / 'prefix-jumps-once-candidate/synthetic-controls.json'
SEALED = BASE / 'teacher3407-hotpath-gpu4-7-20261023/report-name-fix/reuse-report-fix/sealed-sequence-readback/sequence0087'
ARCHIVE = SEALED / 'replay-rank3-sequence0087.tar.gz'
READBACK = SEALED / 'full-sequence-byte-readback.json'
REFERENCE = BASE / 'teacher3407-full0087-reference-complete-observation-20261028T0935/readback/output/independent-targets.json'
ARCHIVE_SHA = '74e32853cf9510d958461b2793e19df98881b9daf261d961843b0d78f4799c36'
DB_SHA = '6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
DB_BYTES = 104509440
SITE = BASE / 'V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/lib/python3.12/site-packages'
BLAS_LIBRARIES = [(SITE/'numpy/.dylibs/libopenblas64_.0.dylib','openblas_get_num_threads64_'),
                  (SITE/'scipy/.dylibs/libopenblas.0.dylib','openblas_get_num_threads')]
THREAD_ENV = ('OPENBLAS_NUM_THREADS','OPENBLAS_DEFAULT_NUM_THREADS','GOTO_NUM_THREADS',
              'OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')
PINS = {
    Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/lib/python3.12/site-packages/scipy/.dylibs/libopenblas.0.dylib'): '1be5c2040a97a276c90742470ce0f76073000d3a8cab4c9ed4d62c73cfcef304',
    Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/lib/python3.12/site-packages/numpy/.dylibs/libopenblas64_.0.dylib'): 'dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7',
    HERE / 'summary_contract.py': '82ba3253ffd33ead3b80389b208debdfb4c4f787336ead4a74e3876c2df6175f',
    SOURCE / 'oracle.py': '686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78',
    SOURCE / 'trajectory.py': '6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b',
    SOURCE / 'frozen_tree.py': '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8',
    SOURCE / 'frozen_action.py': '671b4e5f38d28efca254888ab47305a8b81bb2b17cb294902cfc2f0cc8b7487a',
    SOURCE / 'compact_teacher_live_oracle_adapter.py': '3e847f20f3951e8ae79f7fc874157788e0909418eed530c60dffa83ab79070d8',
    READER: '42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720',
    JUMPS: 'ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956',
    CONTROLS: '8a0dcabf6a078c9ab310f93cb42680624d13e5900968aa8e8d6967032d429808',
    REFERENCE: 'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3',
}


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def emit(**obj):
    print(json.dumps(dict(at=now(), **obj), ensure_ascii=False), flush=True)


def sources():
    for p, expected in PINS.items():
        assert p.is_file() and sha(p) == expected, str(p)
    control = json.loads(CONTROLS.read_bytes())
    assert control['all_synthetic_complete_results_equal']
    assert control['candidate_sha256'] == PINS[JUMPS]
    ref = json.loads(REFERENCE.read_bytes())
    assert ref['events'] == 20 and ref['numeric']['labels'] == ref['trajectory']['labels'] == 17307
    assert ref['database_sha256'] == DB_SHA
    return ref


def load(name, path, register=False):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    if register:
        assert name not in sys.modules
        sys.modules[name] = m
    s.loader.exec_module(m)
    return m


class Counters:
    def __init__(self):
        self.rows = {}

    def wrap(self, name, fn):
        def observed(*args, **kwargs):
            wall, cpu = time.perf_counter(), time.process_time()
            try:
                return fn(*args, **kwargs)
            finally:
                row = self.rows.setdefault(name, dict(calls=0, inclusive_wall_seconds=0., inclusive_CPU_seconds=0.))
                row['calls'] += 1
                row['inclusive_wall_seconds'] += time.perf_counter() - wall
                row['inclusive_CPU_seconds'] += time.process_time() - cpu
        return observed


def blas_runtime():
    import ctypes
    library_records = []
    for path, symbol in BLAS_LIBRARIES:
        getter = getattr(ctypes.CDLL(str(path)), symbol)
        getter.argtypes = []
        getter.restype = ctypes.c_int
        library_records.append(dict(path=str(path), sha256=sha(path), configured_threads=getter()))
    return dict(libraries=library_records,
        idle_wait=os.environ.get('OPENBLAS_THREAD_TIMEOUT'),
        thread_environment={k:os.environ.get(k) for k in THREAD_ENV},
        GPU_environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES')})


@contextmanager
def observed_functions(numeric, reader, mode, jumps, counts):
    original = numeric.RootTree
    assert original is numeric.tree_module.IndependentRootTree
    assert numeric.ATOL == numeric.RTOL == numeric.tree_module.ATOL == numeric.tree_module.RTOL == 1e-8
    derived, proof = jumps.checked_method(original._verify)
    assert proof['reverse_transform_full_AST_equals_original']
    observed = counts.wrap('root_verify', derived)
    tree_counts = dict(tree_verifications_started=0, tree_verifications_completed=0, prefix_rows=0)
    class ObservedTree(original):
        def _verify(self):
            tree_counts['tree_verifications_started'] += 1
            tree_counts['prefix_rows'] += len(self.p)
            observed(self)
            tree_counts['tree_verifications_completed'] += 1
    for k in ('__init__', 'cut', 'upper', 'ancestor'):
        assert getattr(ObservedTree, k) is getattr(original, k)
    old_funcs = {k: getattr(numeric, k) for k in ('snapshot', 'decision', 'operation_result', 'canonical')}
    old_payload = reader._ReadOnly._legacy_payload
    numeric.RootTree = numeric.tree_module.IndependentRootTree = ObservedTree
    for k, fn in old_funcs.items():
        setattr(numeric, k, counts.wrap(k, fn))
    reader._ReadOnly._legacy_payload = counts.wrap('legacy_payload', old_payload)
    try:
        yield dict(proof=proof, trees=tree_counts)
    finally:
        numeric.RootTree = numeric.tree_module.IndependentRootTree = original
        for k, fn in old_funcs.items():
            setattr(numeric, k, fn)
        reader._ReadOnly._legacy_payload = old_payload


def run_arm(out, mode):
    approval = json.loads((HERE/'direct-human-full0087-idle-wait-once.json').read_bytes())
    assert approval['approved'] is True and approval['scope'] == 'teacher3407_full0087_idle_wait_local_once'
    assert approval['entry_sha256'] == sha(__file__) and approval['output'] == str(out)
    attempt = json.loads((out/'attempt.json').read_bytes())
    assert attempt['entry_SHA'] == sha(__file__)
    reference = sources()
    policy = load("historical_summary_policy", HERE/"summary_contract.py")
    database = out / 'original0087.sqlite'
    assert database.stat().st_size == DB_BYTES and sha(database) == DB_SHA
    reader = load('compact_teacher_live_reader', READER, register=True)
    adapter = load('teacher3407_pair_adapter', SOURCE / 'compact_teacher_live_oracle_adapter.py')
    trajectory = load('teacher3407_pair_trajectory', SOURCE / 'trajectory.py')
    numeric = trajectory.numeric
    jumps = load('teacher3407_pair_jumps', JUMPS)
    save(out / (mode + '-start.json'), dict(at=now(), PID=os.getpid(), mode=mode,
         entry_sha256=sha(__file__), Python=sys.version, platform=sys.platform,
         original_sources={str(p): s for p, s in PINS.items()}, no_new_resource_caps=True,
         blas_runtime=blas_runtime()))
    for phase, module in [('numeric', numeric), ('trajectory', trajectory)]:
        counts = Counters()
        label_count = 0
        wall, cpu, begun = time.perf_counter(), time.process_time(), now()
        target = out / (mode + '-' + phase + '-label-digests.bin')
        expected_path = out / ('baseline-' + phase + '-label-digests.bin')
        compare = expected_path.open('rb') if mode == 'candidate' else None
        original_verify = numeric.verify_candidate
        canonical_result = numeric.canonical
        emit(mode=mode, phase=phase, status='begin')
        with target.open('xb') as stream:
            def record_label(record, context, config, witness):
                nonlocal label_count
                result = original_verify(record, context, config, witness)
                label_count += 1
                material = dict(ordinal=label_count, component=record['component'],
                                before=record['probe_witness']['before_sha256'],
                                after=record['probe_witness']['after_sha256'], result=result)
                digest = hashlib.sha256(canonical_result(material)).digest()
                if compare:
                    assert compare.read(32) == digest, (phase, label_count, 'label result differs')
                stream.write(digest)
                if label_count % 2000 == 0:
                    emit(mode=mode, phase=phase, labels=label_count,
                         wall_seconds=time.perf_counter()-wall, CPU_seconds=time.process_time()-cpu)
                return result
            numeric.verify_candidate = record_label
            try:
                with observed_functions(numeric, reader, mode, jumps, counts) as structural:
                    with adapter.bind_compact_sqlite(database, DB_SHA, [(module, PINS[Path(module.__file__)])]) as transport:
                        result = module.verify_database(database, DB_SHA,
                            progress=lambda x: emit(mode=mode, phase=phase, progress=x))
                        assert transport.open_count == 1
                    assert structural['trees']['tree_verifications_started'] == structural['trees']['tree_verifications_completed']
            finally:
                numeric.verify_candidate = original_verify
            if compare:
                assert compare.read(1) == b''
                compare.close()
            assert result['events'] == 20 and result['labels'] == label_count == 17307
            stream.flush(); os.fsync(stream.fileno())
            raw_receipt = dict(at=now(), mode=mode, phase=phase, frozen_result=result,
                full_original_oracle_returned=True, historical_differences=policy.differences(result, reference[phase]),
                timings=counts.rows, structural=structural, labels=label_count,
                wall_seconds=time.perf_counter()-wall, CPU_seconds=time.process_time()-cpu)
            save(out/(mode+'-'+phase+'-returned-before-summary-check.json'), raw_receipt)
            historical_check = policy.validate_historical_summary(result, reference[phase])
            stream.flush(); os.fsync(stream.fileno())
        report = dict(at=now(), started_at=begun, mode=mode, phase=phase,
             wall_seconds=time.perf_counter()-wall, CPU_seconds=time.process_time()-cpu,
             events=20, labels=label_count, frozen_result=result,
             structural=structural, timings=counts.rows,
             timing_rows_are_inclusive_and_must_not_be_added=True,
             per_label_digest_bytes=target.stat().st_size, per_label_digest_sha256=sha(target),
             historical_summary_comparison=historical_check,
             complete_frozen_nondiagnostic_summary_matches_qualified_reference=True,
             all_label_results_byte_equal_to_paired_baseline=(mode == 'candidate'),
             full46_qualified=False, running_tasks_modified=False)
        save(out / (mode + '-' + phase + '-result.json'), report)
        emit(mode=mode, phase=phase, status='complete', wall_seconds=report['wall_seconds'], CPU_seconds=report['CPU_seconds'])
    sources()
    assert sha(database) == DB_SHA
    save(out / (mode + '-exit.json'), dict(at=now(), exit_code=0, source_SHA_unchanged=True))


def prepare(out):
    assert out.is_absolute() and out.is_relative_to(BASE) and not out.exists()
    assert not any(p.is_symlink() for p in [out, *out.parents])
    sources()
    approval = json.loads((HERE/'direct-human-full0087-idle-wait-once.json').read_bytes())
    assert approval['approved'] is True
    assert approval['scope'] == 'teacher3407_full0087_idle_wait_local_once'
    assert approval['entry_sha256'] == sha(__file__)
    assert approval['output'] == str(out)
    assert os.environ.get('OPENBLAS_THREAD_TIMEOUT') is None
    pressure = subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True, check=True).stdout
    match = re.search(r'System-wide memory free percentage:\s*(\d+)%', pressure)
    assert match and int(match.group(1)) >= 30
    assert shutil.disk_usage(out.parent).free >= 2 * 1024**3
    assert sha(ARCHIVE) == ARCHIVE_SHA and ARCHIVE.stat().st_size == 38252385
    prior = json.loads(READBACK.read_bytes())
    assert prior['archive_sha256'] == ARCHIVE_SHA and prior['all_members_verified']
    out.mkdir()
    save(out/'attempt.json', dict(at=now(), PID=os.getpid(), entry_SHA=sha(__file__),
         scope='approved once local full0087 idle-wait paired qualification',
         authorized_by='specific once-only idle-wait control approval',
         source_publication=False, remote_execution=False, no_automatic_retry=True,
         no_teacher_or_production_changes=True, semantic_ATOL_RTOL=[1e-8,1e-8],
         memory_pressure=pressure, disk_free_bytes=shutil.disk_usage(out).free,
         concurrent_other_tasks_not_excluded=True, formal_same_resource_benchmark=False,
         expected_events=20, expected_labels_per_phase=17307))
    members = {}
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        for member in tar.getmembers():
            if member.isdir():
                continue
            assert member.isfile() and member.name in prior['members']
            h, size = hashlib.sha256(), 0
            dest = (out/'original0087.sqlite').open('xb') if member.name == 'rank-3/0087/sequence-0.sqlite' else None
            try:
                with tar.extractfile(member) as f:
                    for block in iter(lambda: f.read(4*1024**2), b''):
                        h.update(block); size += len(block)
                        if dest:
                            dest.write(block)
            finally:
                if dest:
                    dest.close()
            assert dict(bytes=size, sha256=h.hexdigest()) == prior['members'][member.name]
            assert member.name not in members
            members[member.name] = dict(bytes=size, sha256=h.hexdigest())
    assert set(members) == set(prior['members']) and len(members) == 7
    assert sha(out/'original0087.sqlite') == DB_SHA
    save(out/'source-preflight.json', dict(at=now(), archive=str(ARCHIVE), archive_SHA=ARCHIVE_SHA,
         all_seven_original_members_SHA_readback=True, members=members,
         frozen_sources={str(p): s for p, s in PINS.items()}, original_database_SHA=DB_SHA))


def collect(out):
    a_runtime = json.loads((out/'baseline-start.json').read_bytes())['blas_runtime']
    b_runtime = json.loads((out/'candidate-start.json').read_bytes())['blas_runtime']
    assert a_runtime['libraries'] == b_runtime['libraries']
    assert a_runtime['thread_environment'] == b_runtime['thread_environment']
    assert a_runtime['GPU_environment'] == b_runtime['GPU_environment']
    assert a_runtime['idle_wait'] is None and b_runtime['idle_wait'] == '4'
    pairs = {}
    for phase in ['numeric', 'trajectory']:
        a = json.loads((out/('baseline-'+phase+'-result.json')).read_bytes())
        b = json.loads((out/('candidate-'+phase+'-result.json')).read_bytes())
        for arm in ['baseline','candidate']:
            assert json.loads((out/(arm+'-exit.json')).read_bytes())['exit_code'] == 0
        ap, bp = [out/(arm+'-'+phase+'-label-digests.bin') for arm in ['baseline','candidate']]
        assert ap.read_bytes() == bp.read_bytes() and ap.stat().st_size == 17307*32
        assert sha(ap) == a['per_label_digest_sha256'] == sha(bp) == b['per_label_digest_sha256']
        assert {k:v for k,v in a['frozen_result'].items() if k!='elapsed_seconds'} == {
            k:v for k,v in b['frozen_result'].items() if k!='elapsed_seconds'}
        assert a['structural']['trees'] == b['structural']['trees']
        pairs[phase] = dict(baseline_wall_seconds=a['wall_seconds'], candidate_wall_seconds=b['wall_seconds'],
            baseline_CPU_seconds=a['CPU_seconds'], candidate_CPU_seconds=b['CPU_seconds'],
            observed_wall_reduction_fraction=1-b['wall_seconds']/a['wall_seconds'],
            exact_per_label_results=True, complete_frozen_summary_equal_except_elapsed=True,
            events=20, labels=17307, digest_SHA=sha(bp), structural=b['structural'])
    total_a = sum(v['baseline_wall_seconds'] for v in pairs.values())
    total_b = sum(v['candidate_wall_seconds'] for v in pairs.values())
    save(out/'complete-paired-control.json', dict(at=now(), phases=pairs,
        full_two_phase_baseline_wall_seconds=total_a, full_two_phase_candidate_wall_seconds=total_b,
        observed_two_phase_wall_reduction_fraction=1-total_b/total_a,
        original_input_SHA=DB_SHA, semantic_ATOL_RTOL=[1e-8,1e-8],
        only_algorithmic_change='none; same qualified per-tree parser and frozen arithmetic in both arms; candidate only OPENBLAS_THREAD_TIMEOUT=4',
        arithmetic_and_checks_independently_recomputed=True,
        timing_instrumented_both_arms=True, timing_nonisolated_single_pair=True,
        Linux_same_environment_qualification_complete=False,
        four_live_large_sequences_bottleneck_proven=False,
        full46_qualified=False, new_scientifically_qualified_sequences=0,
        source_data_deleted=False, running_teacher_modified=False, automatic_retry=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',choices=['baseline','candidate']);args=p.parse_args();out=args.output
    try:
        if args.arm:
            run_arm(out,args.arm)
        else:
            prepare(out)
            for mode in ['baseline','candidate']:
                env = dict(os.environ)
                assert env.get('OPENBLAS_THREAD_TIMEOUT') is None
                if mode == 'candidate':
                    env['OPENBLAS_THREAD_TIMEOUT'] = '4'
                started = time.perf_counter()
                result = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--output',str(out),'--arm',mode], env=env)
                save(out/(mode+'-actual-process-exit.json'), dict(at=now(), exit_code=result.returncode, process_wall_seconds=time.perf_counter()-started))
                assert result.returncode == 0, 'Preserve failed arm; do not retry'
            collect(out)
            emit(complete=True,report=str(out/'complete-paired-control.json'),sha256=sha(out/'complete-paired-control.json'))
    except BaseException as error:
        if out.is_dir():
            path=out/((args.arm+'-' if args.arm else '')+'failure.json')
            if not path.exists():
                save(path,dict(at=now(),error=repr(error),traceback=traceback.format_exc(),automatic_retry=False,
                              original_and_failed_data_preserved=True))
        raise


if __name__ == '__main__':
    main()
