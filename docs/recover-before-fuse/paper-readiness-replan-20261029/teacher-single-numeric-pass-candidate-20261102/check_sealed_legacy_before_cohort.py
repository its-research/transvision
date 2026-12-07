"""Recheck staged legacy reports against live SDK and original30 source gates.

Linux only, no downloads, model/oracle execution or Task mutation. The caller
must source-lock this component and provide separately authorized cohort scope.
Neither a child success flag nor a saved SDK JSON is treated as a live query.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

TASK='18abed2123c14d63ac411ec7ea6ba611'
WORKER='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
CHECKER='8098445cc6e63e14824ebafe2c423110d32d4ee96ae267ed2a19f6db636e59ba'
BINDING='76a7a6e407432c62717e8bc590140239d243b2f609585cb16c6dcc79b41bd69c'
CLOSURE='42c1bd27f6166f472a641a0f28273c2c428455c602cd51bb8c4ecda5bebfe9c2'

def ordinary(path):
    path=Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    return path

def digest(path):
    path=ordinary(path);before=path.stat();h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024**2),b''):h.update(block)
    after=path.stat()
    fields=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert fields(before)==fields(after)
    return h.hexdigest()

def saved(root,name,pin):
    rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
    path=ordinary(root/rel);assert digest(path)==pin
    return json.loads(path.read_bytes())

def live_snapshot(task,ids):
    task.reload()
    assert task.id==TASK and task.data.last_worker==WORKER
    status=getattr(task.status,'value',str(task.status))
    assert status in ('stopped','completed'), 'predecessor still owns live work; never stop it here'
    artifacts={}
    for sid in ids:
        for prefix in ('execution','independent-targets','process','log'):
            key=prefix+'-'+sid;value=task.artifacts[key]
            assert value.url.startswith('http://10.100.34.118:8081/')
            artifacts[key]=dict(key=key,task_id=TASK,url=value.url,bytes=value.size,sha256=value.hash)
    return dict(task_id=TASK,worker_id=WORKER,task_status=status,artifacts=artifacts,
                source='direct_readonly_SDK_reload',not_a_producer_report=True)

def compare_registered(snapshot,observations):
    assert snapshot['source']=='direct_readonly_SDK_reload'
    for observation in observations:
        assert observation['task_id']==TASK and observation['worker_id']==WORKER
        for key,row in observation['artifacts'].items():
            assert snapshot['artifacts'][key]==row, 'saved registration differs from live SDK'

def verify(task,groups,*,base_entry,source_lock,checker,output):
    assert sys.platform=='linux' and not sys.flags.optimize
    assert type(groups) is list and groups
    assert digest(source_lock)==CLOSURE
    closure=json.loads(Path(source_lock).read_bytes())
    base_entry=Path(base_entry).absolute()
    for name,pin in closure['base_files'].items():
        assert Path(name).name==name and digest(base_entry/name)==pin
    checker=ordinary(checker);assert digest(checker)==CHECKER
    binding_path=ordinary(Path(__file__).absolute().parent/'legacy_subset_registration_binding.py')
    assert digest(binding_path)==BINDING
    spec=importlib.util.spec_from_file_location('_frozen_saved_subset_binding',binding_path)
    binding=importlib.util.module_from_spec(spec);spec.loader.exec_module(binding)
    prepared=[];ids=[];immutable=[]
    for group in groups:
        root=Path(group['root']).absolute()
        receipt=saved(root,'complete-saved-subset-binding.json',group['receipt_SHA256'])
        before=saved(root,'first-attempt.json',group['before_SHA256'])['before']
        after=saved(root,'SDK-after.json',group['after_SHA256'])
        records=receipt['sequences']
        assert receipt['all_saved_files_reverse_SHA_verified_on112'] is True
        assert receipt['original30_source_check_report_saved_and_SHA_verified'] is True
        assert receipt['full_teacher_scientific_acceptance'] is False
        binding.validate(records,root,before,after,WORKER)
        ids.extend(row['sequence_id'] for row in records)
        prepared.append((root,records,before,after))
        for name,pin in [('complete-saved-subset-binding.json',group['receipt_SHA256']),
                         ('first-attempt.json',group['before_SHA256']),('SDK-after.json',group['after_SHA256'])]:
            immutable.append((root/name,pin))
    assert len(ids)==len(set(ids)) and 0<len(ids)<=45 and '0087' not in ids
    first=live_snapshot(task,ids)
    for _,_,before,after in prepared:compare_registered(first,[before,after])
    output=Path(output).absolute()
    assert output.parent.is_dir() and not output.exists()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    output.mkdir();proofs=[]
    try:
        for ordinal,(root,records,_,_) in enumerate(prepared):
            folder=output/('source-family-'+str(ordinal));folder.mkdir()
            entry=folder/'entry';entry.mkdir()
            for name,pin in closure['base_files'].items():
                shutil.copyfile(base_entry/name,entry/name);assert digest(entry/name)==pin
            cp=folder/'audit_registered_partial_targets.py';shutil.copyfile(checker,cp)
            snapshot=dict(kind='teacher3407_registered_partial_bytes_preservation_v1',task_id=TASK,
                final_completed_task_collection_still_required=True,full46_source_join_still_required=True,
                scientific_acceptance=False,sequences={},downloaded={})
            for row in records:
                sid=row['sequence_id'];snapshot['sequences'][sid]=dict(quartet_complete=True,
                    reported_sequence_matches=True,child_reports_success=True)
                for prefix,item in row['quartet'].items():
                    path=ordinary(root/item['relative_path']);assert digest(path)==item['sha256']
                    snapshot['downloaded'][prefix+'-'+sid]=dict(path=str(path),bytes=item['bytes'],sha256=item['sha256'])
            sp=folder/'snapshot.json';sp.write_text(json.dumps(snapshot))
            run=subprocess.run([sys.executable,'-B',str(cp),'--snapshot',str(sp),'--output',str(folder/'checked')],
                               capture_output=True,text=True)
            (folder/'stdout.log').write_text(run.stdout);(folder/'stderr.log').write_text(run.stderr)
            assert run.returncode==0, 'original30 source check failed; preserve, no retry'
            proof=folder/'checked/unchanged-original30-partial-source-check.json'
            value=json.loads(proof.read_bytes())
            assert value['original_per_report_assertions_preserved']==30
            assert value['original_loop_AST_identical_in_this_interpreter'] is True
            assert set(value['checked_subset']['sequences'])=={r['sequence_id'] for r in records}
            proofs.append(dict(path=str(proof),sha256=digest(proof)))
        last=live_snapshot(task,ids);assert first==last
        for path,pin in immutable:assert digest(path)==pin
        for root,records,before,after in prepared:binding.validate(records,root,before,after,WORKER)
        assert digest(source_lock)==CLOSURE and digest(checker)==CHECKER
    except BaseException as error:
        with (output/'failure.json').open('x') as handle:
            json.dump(dict(failure_type=type(error).__name__,automatic_retry=False,partial_outputs_preserved=True),handle)
        raise
    result=dict(kind='teacher_single_pass_staged_legacy_live_source_recheck_v1',
        predecessor_task_id=TASK,sequences=sorted(ids),live_SDK_before=first,live_SDK_after=last,
        original30_source_checks=proofs,all_saved_bytes_and_live_registration_rechecked=True,
        predecessor_stopped_or_completed=True,predecessor_modified=False,
        input_archives_or_numeric_results_recomputed=False,
        native0087_and_live_resources_and_execution_authority_still_required=True,
        full46_teacher_scientific_acceptance=False)
    with (output/'legacy-source-recheck.json').open('x') as handle:json.dump(result,handle,indent=2)
    return result
