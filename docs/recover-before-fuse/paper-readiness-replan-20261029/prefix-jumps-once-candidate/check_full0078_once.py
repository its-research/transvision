"""First control of the per-tree jumps candidate on qualified0078, using sealed label hashes.

This is not a retry of failed0010. It executes one complete trajectory oracle,
preserving all frozen checks, while reusing the already collected baseline.
Timing against the older baseline is explicitly noncontemporaneous.
"""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BASE=Path('/Volumes/Data/test/recover-before-fuse')
OLD=ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/independent-snapshot-tree-cache-source-bound-v2-20261028'
SEALED=OLD/'full0078-trajectory-comparison-20261028T1802'
ORIGINAL_ENTRY_SHA='befeebac992f755acabc336d7e895f2fa60340bd958b21f26d72a6f84c60ed6f'
BASELINE_SHA='b14f2669f40e615873706df37868a01297d232e61fad3bb65b938f820a35ab72'
DIGEST_SHA='f17cf38febe7333b4a4601612b967a9c6a80f5dfc75f4b502623dc6dcda3fd58'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output
    assert out.is_absolute() and out.is_relative_to(BASE) and not out.exists()
    assert not any(p.is_symlink() for p in [out,*out.parents])
    out.mkdir()
    begun=dt.datetime.now().astimezone()
    save(out/'attempt.json',dict(at=begun.isoformat(),PID=os.getpid(),entry_sha256=sha(Path(__file__)),
         kind='first_full0078_per_tree_jumps_candidate_control_under_current_goal',
         scope='qualified40events26352labels, one unchanged frozen trajectory oracle, exact sealed per-label baseline',
         new0010_retry=False,source_publication=False,source_deletion=False,no_automatic_retry=True))
    try:
        assert sha(OLD/'compare_full0078_trajectory.py')==ORIGINAL_ENTRY_SHA
        baseline_file=SEALED/'baseline-result.json';digest_file=SEALED/'baseline-per-label-digests.bin'
        assert sha(baseline_file)==BASELINE_SHA and sha(digest_file)==DIGEST_SHA
        baseline=json.loads(baseline_file.read_bytes())
        assert baseline['labels_digest_bytes']==digest_file.stat().st_size==26352*32
        controls=json.loads((HERE/'synthetic-controls.json').read_bytes())
        assert controls['candidate_sha256']==sha(HERE/'jumps_once.py')
        assert controls['all_synthetic_complete_results_equal']
        pressure=subprocess.run(['memory_pressure','-Q'],text=True,capture_output=True,check=True).stdout
        import re
        available=re.search(r'System-wide memory free percentage:\s*(\d+)%',pressure)
        assert available and int(available.group(1))>=30
        assert shutil.disk_usage(out).free>=2*1024**3
        original=load('sealed0078_control_source',OLD/'compare_full0078_trajectory.py')
        reference=original.source_checks()
        reader,adapter,unused_snapshot_module,trajectory=original.module_bundle()
        candidate=load('prefix_jumps_once_first0078_candidate',HERE/'jumps_once.py')
        helper=load('full0078_jumps_original_binding',OLD/'snapshot_cache.py')
        numeric=trajectory.numeric
        original_verify=numeric.verify_candidate
        helper._bound_function(original_verify,Path(numeric.__file__),('verify_candidate',))
        numeric.snapshot_original_identity=numeric.snapshot
        started=dt.datetime.now().astimezone();wall=time.perf_counter();cpu=time.process_time()
        save(out/'preflight.json',dict(at=started.isoformat(),original_input_SHA=original.DB_SHA,
             original_input_bytes=original.DB.stat().st_size,source_report_SHA=original.PINS[original.REF],
             pins={str(k):v for k,v in original.PINS.items()},candidate_SHA=sha(HERE/'jumps_once.py'),
             software_control_SHA=sha(HERE/'synthetic-controls.json'),baseline_SHA=BASELINE_SHA,
             baseline_label_SHA=DIGEST_SHA,semantic_atol=numeric.ATOL,semantic_rtol=numeric.RTOL,
             memory_pressure=pressure,disk_free=shutil.disk_usage(out).free,
             Python=sys.version,platform=sys.platform,CPU_count=os.cpu_count(),
             new_resource_caps=False,concurrent_source_transfer_present=True,
             timing_is_not_isolated_or_contemporaneous_with_original_baseline=True))
        count=0
        target=out/'candidate-per-label-digests.bin'
        with digest_file.open('rb') as expected,target.open('xb') as actual:
            def verify_and_compare(record,context,config,witness):
                nonlocal count
                result=original_verify(record,context,config,witness)
                count+=1
                material=dict(ordinal=count,component=record['component'],
                              before=record['probe_witness']['before_sha256'],
                              after=record['probe_witness']['after_sha256'],result=result)
                digest=hashlib.sha256(numeric.canonical(material)).digest()
                assert expected.read(32)==digest,('label_result_differs',count)
                actual.write(digest)
                if count%2000==0:
                    print(json.dumps(dict(at=dt.datetime.now().astimezone().isoformat(),labels_checked=count,
                         elapsed_seconds=time.perf_counter()-wall,CPU_seconds=time.process_time()-cpu)),flush=True)
                return result
            numeric.verify_candidate=verify_and_compare
            try:
                with candidate.installed(numeric,helper) as memo:
                    with adapter.bind_compact_sqlite(original.DB,original.DB_SHA,[(trajectory,original.PINS[original.TRAJECTORY])]) as transport:
                        result=trajectory.verify_database(original.DB,original.DB_SHA,
                            progress=lambda x:print(json.dumps(dict(at=dt.datetime.now().astimezone().isoformat(),progress=x)),flush=True))
                        assert transport.open_count==1
                    stats=memo.stats()
                    assert stats['verification_calls']==stats['full_tree_verifications_completed']
                    assert stats['transformation']['reverse_transform_full_AST_equals_original']
            finally:numeric.verify_candidate=original_verify
            assert expected.read(1)==b'' and count==result['labels']==26352 and result['events']==40
            assert {k:v for k,v in result.items() if k!='elapsed_seconds'}=={k:v for k,v in baseline['frozen_result'].items() if k!='elapsed_seconds'}
            assert original.without_timing_and_physical_identity(result)==original.without_timing_and_physical_identity(reference)
            actual.flush();os.fsync(actual.fileno())
        helper.verify_frozen_numeric(numeric)
        assert numeric.snapshot is numeric.snapshot_original_identity and numeric.tree_module.json is json
        assert sha(original.DB)==original.DB_SHA and sha(target)==DIGEST_SHA
        report=dict(at=dt.datetime.now().astimezone().isoformat(),numeric_started_at=started.isoformat(),
                    wall_seconds=time.perf_counter()-wall,CPU_seconds=time.process_time()-cpu,
                    events=40,labels=count,frozen_result=result,per_label_digest_sha256=sha(target),
                    per_label_digest_bytes=target.stat().st_size,all_original_per_label_return_bytes_equal=True,
                    whole_frozen_summary_equal_except_elapsed=True,input_SHA_unchanged=True,structural_parse_stats=stats,
                    reused_baseline_path=str(baseline_file),reused_baseline_SHA=BASELINE_SHA,
                    historical_baseline_wall_seconds=baseline['wall_seconds'],
                    timing_comparison_not_contemporaneous_or_isolated=True,
                    full0010_repair_proven=False,full_six_oracle_acceptance=False,
                    production_or_remote_tasks_modified=False,no_automatic_retry=True)
        save(out/'candidate-result.json',report)
        save(out/'exit.json',dict(at=dt.datetime.now().astimezone().isoformat(),exit_code=0,result_sha256=sha(out/'candidate-result.json')))
        print(json.dumps(dict(complete=True,report=str(out/'candidate-result.json'),sha256=sha(out/'candidate-result.json'),
                             wall_seconds=report['wall_seconds'],labels=count)),flush=True)
    except BaseException as error:
        save(out/'failure.json',dict(at=dt.datetime.now().astimezone().isoformat(),error=repr(error),traceback=traceback.format_exc(),
                                     no_automatic_retry=True,source_data_preserved=True,full0010_repair=False))
        raise


if __name__=='__main__':main()
