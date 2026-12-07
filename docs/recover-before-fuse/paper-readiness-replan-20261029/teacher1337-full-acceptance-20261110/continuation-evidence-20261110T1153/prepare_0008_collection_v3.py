"""Bind independent ClearML readback code and reject provenance substitutions."""
from pathlib import Path
import copy
import datetime
import hashlib
import importlib.util
import json
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2)
        stream.write('\n')


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    for name in ['collect_0008_clearml.py','clearml_collection_transport_adapter.py','verify_complete_artifact_archive.py']:
        compile((ROOT/name).read_bytes(),name,'exec')
    a=load_module('explicit_transport',ROOT/'clearml_collection_transport_adapter.py')
    good=dict(sequence='0008',transport_kind='ClearML_complete_registered_artifacts',legacy_SSH_transport_used=False,
        ClearML_task_status='completed',ClearML_task_id='1'*32,ClearML_worker='ubuntu26-2:gpu0,1,2,3',
        actual_preflight_child_exit_code=0,actual_numeric_child_exit_code=0,
        ClearML_entry_SHA256='a'*64,complete_registered_readback_SHA256='b'*64,source_stream_proof_SHA='c'*64,
        stage_complete_readback_SHA256='d'*64,source_location='current_registered_original_ClearML_archive',
        Mac_current_files_SHA_checked=False,independent_collection_completed_without_oracle_execution=True,
        actual_collection_client_terminal_checked_separately_before_join=True)
    a.transport_gate(good)
    other=copy.deepcopy(good);other['ClearML_worker']='ubuntu26-2:gpu4,5,6,7';a.transport_gate(other)
    a.transport_gate(dict(sequence='0004',actual_container_exit_code=0,actual_SSH_exit_code=0))
    changes=[('transport_kind','legacy'),('legacy_SSH_transport_used',True),('ClearML_task_status','in_progress'),
        ('ClearML_task_status','failed'),('ClearML_task_id','not-a-task'),('ClearML_worker','10.100.34.130-5090:gpu4,5,6,7'),
        ('actual_preflight_child_exit_code',1),('actual_numeric_child_exit_code',23),
        ('actual_numeric_child_exit_code',False),('actual_preflight_child_exit_code',False),
        ('ClearML_entry_SHA256','x'*64),('complete_registered_readback_SHA256',''),('source_stream_proof_SHA','missing'),
        ('stage_complete_readback_SHA256','not-hashed'),('source_location','Mac_current_files'),
        ('Mac_current_files_SHA_checked',True),('independent_collection_completed_without_oracle_execution',False),
        ('actual_collection_client_terminal_checked_separately_before_join',False),
        ('actual_container_exit_code',0),('actual_SSH_exit_code',0)]
    rejected=[]
    for i,(key,value) in enumerate(changes):
        bad=copy.deepcopy(good);bad[key]=value
        try:a.transport_gate(bad)
        except (AssertionError,KeyError):rejected.append(dict(field=key,case=i))
        else:raise AssertionError('accepted changed provenance: '+key)
    bad=copy.deepcopy(good);del bad['transport_kind'];bad.update(actual_container_exit_code=0,actual_SSH_exit_code=0)
    try:a.transport_gate(bad)
    except (AssertionError,KeyError):rejected.append(dict(field='legacy_bypass_after_removing_transport_kind',case=len(changes)))
    else:raise AssertionError('legacy bypass accepted')
    collector=load_module('prepared_collector_without_running',ROOT/'collect_0008_clearml.py')
    assert sha(collector.INDEX)=='34464ca10fed71e3b1042553511d978261aa8efc87491c6ffd96a27036936f59'
    assert sha(collector.P/'audit_collected_teacher1337_receipt.py')==a.ORIGINAL_SHA
    audit=load_module('original_audit_for_source_reverse',collector.P/'audit_collected_teacher1337_receipt.py')
    patch=a.install(audit,collector.P/'audit_collected_teacher1337_receipt.py')
    control=json.loads((ROOT/'complete-artifact-archive-controls-on112.json').read_bytes())
    assert control['actual_exit_code']==0
    controls=json.loads(control['stdout'])
    assert controls['passed'] is True and len(controls['negative_controls'])==16
    assert controls['reader_SHA256']==sha(ROOT/'verify_complete_artifact_archive.py')
    archive_reader=load_module('admitted_archive_reader',ROOT/'verify_complete_artifact_archive.py')
    with tarfile.open(collector.STAGE,'r:') as archive:
        manifest_raw=archive.extractfile('candidate-stage-manifest.json').read()
    assert hashlib.sha256(manifest_raw).hexdigest()=='3d60a6ea32b8c5ec771fa080d8a6a5f2da53c10e2867a959e18e74bf9f3de685'
    stage=json.loads(manifest_raw)
    pins={p['name']:dict(bytes=p['bytes'],sha256=p['sha256']) for p in stage['files']}
    pins['candidate-stage-manifest.json']=dict(bytes=len(manifest_raw),sha256=hashlib.sha256(manifest_raw).hexdigest())
    with collector.STAGE.open('rb') as stream:
        source=archive_reader.verify(stream,578181120,'ef843977951f8b10ea8441b51186261a77ac99585b8acfb6ab3a788bfbf72e7e',pins)
    save(ROOT/'0008-existing-stage-whole-archive-v3-reader-check.json',source)
    dispatch=json.loads((ROOT/'0008-four-gpu-preparation-v3.json').read_bytes())
    assert dispatch['entry_SHA256']=='6da98c6ee900d5a4cd5db874b3bf0eceb675bc2ba936c2cab92a7177b2eaf185'
    result=dict(at=datetime.datetime.now().astimezone().isoformat(),collector_SHA256=sha(ROOT/'collect_0008_clearml.py'),
        archive_reader_SHA256=sha(ROOT/'verify_complete_artifact_archive.py'),
        transport_adapter_SHA256=sha(ROOT/'clearml_collection_transport_adapter.py'),
        producer_entry_SHA256=dispatch['entry_SHA256'],positive_transport_controls=3,
        negative_transport_controls=rejected,transport_source_reverse=patch,
        actual_original_stage_full_SHA_and_all20_members_passed=True,
        archive_reader_controls_SHA256=sha(ROOT/'complete-artifact-archive-controls-on112.json'),
        actual_source7_and_numeric_outputs_not_yet_collected=True,Task_created=False,
        numeric_oracle_called=False,final_sequence_accepted=False)
    save(ROOT/'0008-collection-preparation-v3.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
