"""Four-process independent factor pass, then complete semantic pass.

Run only after separate Linux CPU/input/shared-resource admission. This reader
does not grant that admission or launch tasks. All real bytes must come from a
qualified completed-task member index. Per-rank failures are preserved, and the
semantic phase cannot start until all 46 factor reports have passed.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit
import uuid

from bind_semantic_database import digest
from inspect_terminal_storage import TASK_ID
from join_semantic_reports import join
from load_recovery_off_oracles import load
from verify_indexed_archive import verify_stream,write_new
from verify_semantic_sequence import verify

HERE=Path(__file__).resolve().parent
FACTOR_SHA='e80e39200dc67dbb836cd0ac78a4dfd580b1cea7ded514889f9397a2f465e9cc'
SUBMISSION_SHA='e253b73c316a086923d585eb2a02fc41adbd1df065ae2c8015c88a76033f4eb4'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def groups_for(job):
    path=Path(job['events_path'])
    assert digest(path)==job['plan']['events']['sha256']
    groups={}
    for event in json.loads(path.read_text())['events']:
        groups.setdefault(event['sequence_id'],[]).append(event)
    assert len(groups)==46 and sum(map(len,groups.values()))==7445
    return groups


def validate_job(job):
    assert job['task_id']==TASK_ID and job['producer_status']=='completed'
    plan,receipt=job['plan'],job['receipt']
    assert digest(HERE/'full-submission.json')==SUBMISSION_SHA
    assert plan==json.loads((HERE/'full-submission.json').read_text())['plan']
    assert receipt['task_id']==TASK_ID and receipt['plan']==plan and receipt['failure'] is None
    assert receipt['all_46_sequences_7445_events_completed'] is True
    assert plan['seed']==2027 and plan['world_size']==4
    assert plan['configuration']['backend']=='exclusive_event_boundary_recovery_off_v1'
    groups=groups_for(job)
    assert len(receipt['ranks'])==4 and {r['rank'] for r in receipt['ranks']}==set(range(4))
    assert {uuid.UUID(r['gpu_uuid'].removeprefix('GPU-')) for r in receipt['ranks']}=={
        uuid.UUID(v.removeprefix('GPU-')) for v in plan['threaded_optimization']['expected_GPU_UUIDs']}
    for rank in receipt['ranks']:
        assert rank['all_sequences_completed'] is True
        assert rank['capability']==[8,0] and 'sm_80' in rank['native_architectures']
        assert rank['TF32_matmul'] is rank['TF32_cudnn'] is False
        assigned=sorted(groups)[rank['rank']::4]
        assert [r['sequence_id'] for r in rank['sequences']]==assigned
        assert rank['events_committed']==sum(len(groups[s]) for s in assigned)
        for row in rank['sequences']:
            assert row['completed'] is True and row['failure'] is None
            assert row['committed_events']==row['expected_events']==len(groups[row['sequence_id']])
            parity=row['factor_parity']
            assert parity['full_original_factor_row_numeric_parity'] is True
            assert parity['atol']==parity['rtol']==1e-4
    indexes=job['member_index']['ranks']
    assert job['member_index']['task_id']==TASK_ID and len(indexes)==4
    assert {r['rank'] for r in indexes}==set(range(4))
    for index in indexes:
        registered=job['registered_artifacts'][f"replay-rank{index['rank']}"]
        assert index['archive_sha256']==registered['hash'] and index['archive_bytes']==registered['content_size']
        assert set(index['databases'])==set(sorted(groups)[index['rank']::4])
    assert job['source_files']
    assert all(digest(Path(path))==value for path,value in job['source_files'].items())
    assert job['source_files'][str(Path(__file__).resolve())]==digest(Path(__file__))
    assert digest(HERE/'factor_rows.py')==FACTOR_SHA
    return groups


def validate_remote(job):
    from clearml import Task
    task=Task.get_task(task_id=TASK_ID)
    assert str(task.status)=='completed'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==job['plan']['bootstrap_sha256']
    registered={a.key:{k:a.to_dict()[k] for k in ('uri','hash','content_size')}
                for a in task.data.execution.artifacts}
    assert registered==job['registered_artifacts']


@contextmanager
def open_rank(job,rank):
    import requests
    from clearml.backend_api.session import Session
    row=job['registered_artifacts'][f'replay-rank{rank}']
    url=urlsplit(row['uri'])
    assert url.scheme=='http' and url.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        with http.get(row['uri'],headers={'Accept-Encoding':'identity'},stream=True,
                      timeout=(15,120),allow_redirects=False) as response:
            response.raise_for_status();assert response.status_code==200
            assert response.headers.get('Content-Encoding','identity').lower()=='identity'
            response.raw.decode_content=False
            yield response.raw


def admission_for(job,groups):
    loaded=load()
    admission=loaded['cache_module'].CacheAdmission(2027,Path(job['checkpoint_path']))
    assert admission.events==groups
    for key,expected in (
        ('checkpoint_sha256',job['plan']['checkpoint']['sha256']),
        ('cache_manifest_sha256',job['plan']['cache_manifest']['sha256']),
        ('schedule_sha256',job['plan']['events']['sha256']),
        ('final_model_sha256',job['plan']['final_refit_model_sha256']),
    ):
        assert admission.binding[key]==expected
    return admission,loaded


def factor_rank(job,rank,output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    groups=validate_job(job)
    admission,_=admission_for(job,groups)
    assigned=sorted(groups)[rank::4]
    expected={s:[] for s in assigned}
    assert len(job['forward_paths'])==len(job['plan']['forward_outputs'])==4
    for raw_path,spec in zip(job['forward_paths'],job['plan']['forward_outputs']):
        path=Path(raw_path)
        assert path.stat().st_size==spec['bytes'] and digest(path)==spec['sha256']
        with path.open('rb') as stream:
            for line in stream:
                row=json.loads(line)
                if row['sequence_id'] in expected:
                    assert row['row']==len(expected[row['sequence_id']])
                    expected[row['sequence_id']].append(row)
    assert all(len(expected[s])==admission.proof['per_sequence_rows'][s] for s in assigned)
    spec=importlib.util.spec_from_file_location('_original_teacher_factor_arithmetic',HERE/'factor_rows.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    index=next(r for r in job['member_index']['ranks'] if r['rank']==rank)
    origins=json.loads(Path(job['events_path']).read_text())['origin_us_by_sequence']
    output=Path(output);results=[]
    def callback(database,member):
        sid=member['sequence_id']
        with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
            assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
            meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')}
            assert meta['sequence_id']==sid and meta['schema']=='persistent_exclusive_event_boundary_recovery_off_v1'
            assert meta['config']==dict(job['plan']['configuration']['limits'],state=job['plan']['configuration']['state'])
            assert [r[0] for r in db.execute('SELECT event_id FROM events ORDER BY ordinal')]==[e['event_id'] for e in groups[sid]]
            assert db.execute('SELECT count(*) FROM potentials p LEFT JOIN observations o ON p.i=o.i WHERE o.i IS NULL').fetchone()==(0,)
        value=module.verify_factors(database,expected[sid],origins[sid])
        row=dict(rank=rank,sequence=sid,events=len(groups[sid]),database_sha256=member['sha256'],
                 database_bytes=member['bytes'],archive_sha256=index['archive_sha256'],
                 factor_rows=value['rows'],max_absolute_error=value['max_abs_error'])
        path=output/f'factor-{sid}.json';write_new(path,row);results.append(row)
        print(json.dumps(dict(stage='independent_factor_sequence',rank=rank,sequence=sid,rows=value['rows'])),flush=True)
        return path
    with open_rank(job,rank) as source:
        proof=verify_stream(source,index,output/f'factor-rank{rank}-scratch',callback)
    assert len(results)==len(assigned)
    return dict(rank=rank,sequences=results,archive_stream=proof,input_binding=admission.binding)


def semantic_rank(job,rank,output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    groups=validate_job(job)
    factors=json.loads(Path(job['factor_report_path']).read_text())
    assert digest(Path(job['factor_report_path']))==job['factor_report_sha256']
    assert factors['full_46_sequence_factor_parity'] is True
    admission,_=admission_for(job,groups)
    index=next(r for r in job['member_index']['ranks'] if r['rank']==rank)
    output=Path(output);reports={}
    def callback(database,member):
        sid=member['sequence_id'];rows=[r for r in factors['sequences'] if r['sequence']==sid]
        assert len(rows)==1 and rows[0]['rank']==rank
        report=verify(database,rows[0],plan=job['plan'],factors=factors,groups=groups,
                      admission=admission,observer=lambda p:print(json.dumps(dict(p,rank=rank)),flush=True))
        path=output/f'semantic-{sid}.json';write_new(path,report);reports[sid]=report
        return path
    with open_rank(job,rank) as source:
        proof=verify_stream(source,index,output/f'semantic-rank{rank}-scratch',callback)
    return dict(rank=rank,reports=reports,archive_stream=proof)


def dispatch(worker,job,output):
    results=[]
    # Separate processes preserve module-local SQLite and oracle alias isolation.
    # This is work division, not a CPU affinity, memory or cgroup hard cap.
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(worker,job,rank,str(output)):rank for rank in range(4)}
        failures=[]
        for future in as_completed(futures):
            try:results.append(future.result())
            except BaseException as error:
                record=dict(rank=futures[future],stage=worker.__name__,error_type=type(error).__name__,
                            error=str(error),scientific_acceptance=False)
                write_new(output/f"{worker.__name__}-rank{futures[future]}-failure.json",record)
                failures.append(record)
        if failures:raise RuntimeError('Independent rank verification failed; existing reports and failed scratch retained')
    assert len(results)==4 and {r['rank'] for r in results}==set(range(4))
    return results


def run(job,output):
    """The outer launcher must first establish actual CPU/input/resource admission."""
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    output=Path(output).absolute()
    assert not output.exists() and not any(p.is_symlink() for p in (output,*output.parents))
    groups=validate_job(job)
    validate_remote(job)
    output.mkdir()
    driver_sha=digest(Path(__file__))
    write_new(output/'binding.json',dict(task_id=TASK_ID,driver_sha256=driver_sha,
        source_files=job['source_files'],semantic_phase_requires_full_factor_pass=True,scientific_acceptance=False))
    phase='factors'
    try:
        ranks=dispatch(factor_rank,job,output)
        rows=[row for rank in ranks for row in rank['sequences']]
        assert len(rows)==46 and {r['sequence'] for r in rows}==set(groups)
        assert sum(r['events'] for r in rows)==7445
        binding=ranks[0]['input_binding']
        assert all(r['input_binding']==binding for r in ranks)
        assert sum(r['factor_rows'] for r in rows)==binding['rows']
        factors=dict(task_id=TASK_ID,world_size=4,
            plan_sha256=hashlib.sha256(canonical(job['plan'])).hexdigest(),checkpoint=job['plan']['checkpoint'],
            verifier_sha256=driver_sha,factor_arithmetic_sha256=FACTOR_SHA,
            full_46_sequence_factor_parity=True,sequences=rows,atol=1e-4,rtol=1e-4,
            archive_stream_proofs=[r['archive_stream'] for r in ranks],full_scientific_acceptance=False)
        factor_path=output/'independent-full-factor-verification.json';write_new(factor_path,factors)
        phase='semantics'
        semantic_job=dict(job,factor_report_path=str(factor_path),factor_report_sha256=digest(factor_path))
        semantic_ranks=dispatch(semantic_rank,semantic_job,output)
        reports={}
        for rank in semantic_ranks:
            assert not reports.keys() & rank['reports'].keys()
            reports.update(rank['reports'])
        result=join(factors,reports,plan=job['plan'],groups=groups,verifier_sha256=driver_sha)
        assert digest(Path(__file__))==driver_sha
        assert all(digest(Path(path))==value for path,value in job['source_files'].items())
        validate_remote(job)
        write_new(output/'full-semantic-report-coverage.json',dict(result,
            archive_stream_proofs=[r['archive_stream'] for r in semantic_ranks]))
        return result
    except BaseException as error:
        write_new(output/'failure.json',dict(phase=phase,error_type=type(error).__name__,error=str(error),
            failed_scratch_and_reports_preserved=True,semantic_acceptance=False))
        raise
