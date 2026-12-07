"""Package and prepare release scripts on112; never contact experiment APIs."""
from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent
OLD=H.parent/'fork-gc-memory-candidate-20261030'
REMOTE=r"""
from pathlib import Path
import sys,json,base64,hashlib,ast,tarfile,io,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-SparseCoop-fetch-heap-pipeline-preparation-20261102');sha=lambda b:hashlib.sha256(b).hexdigest();sources={n:base64.b64decode(v).decode() for n,v in p['sources'].items()}
expected={'boot':'eaa8a9436a753b9ed94a4b6d62a30fdfe3b5adc6ac3b500776da2992c29504df','publisher':'bb79fe1452e9b3a0dc319b1233c4a779145745ca567f93ea528ae8189e8e27c4','dispatcher':'b1d9709b7780eeafb1829cb6ca23ebfc5934f8754af75231dd19062a9ff8de56','collector':'df42ab621cd07094f8769184d5355f03ead8f95af7c47cf7384604fe6d0dcfad'}
for n,s in sources.items():assert sha(s.encode())==expected[n],n
plan=base64.b64decode(p['plan']);assert sha(plan)=='eb1b14fe46aa99e7696e9fbfe1832fc00cb5b0a6ce1edc3ba6a0440000eb2c62';(root/'execution-plan.json').write_bytes(plan)
protocol=json.loads((root/'software-controls.json').read_bytes());reader=json.loads((root/'heap-reader-software-controls.json').read_bytes());integration=json.loads((root/'heap-integration-mock-controls-v2.json').read_bytes());assert protocol['control_count']==21 and reader['control_count']==29 and integration['control_count']==11
assert protocol['actual_SparseCoop_pipeline_executed'] is False and reader['actual_new_Linux_pipeline_executed'] is False and integration['actual_Torch_or_native_pipeline_imported'] is False
control_summary=dict(kind='software_preparation_evidence_not_runtime_qualification',protocol_controls=21,author_Torch113_source_admission_controls=6,reader_controls=29,mock_integration_controls=11,total_controls=67,actual_new_Py38_pipeline_executed=False,model_executed=False,full_training_admitted=False,source_proof_SHA256={n:sha((root/n).read_bytes()) for n in ['software-controls.json','heap-reader-software-controls.json','heap-integration-mock-controls-v2.json']})
(root/'cpu-control-preparation-proof.json').write_text(json.dumps(control_summary,indent=2)+'\n')
pins=json.loads((root/'heap-control-source-pins.json').read_bytes());assert len(pins['sources'])==11
names=sorted(list(pins['sources'])+['heap-control-source-pins.json','validate_heap_worker_evidence.py','heap_evidence_contract.py','execution-plan.json','cpu-control-preparation-proof.json']);assert len(names)==16 and len(set(names))==16
members={n:dict(bytes=(root/n).stat().st_size,sha256=sha((root/n).read_bytes())) for n in names}
archive=root/'gc-worker-pipeline-candidate.tar';assert not archive.exists()
with tarfile.open(archive,'x',format=tarfile.GNU_FORMAT) as ar:
 for n in names:
  raw=(root/n).read_bytes();info=tarfile.TarInfo(n);info.size=len(raw);info.mode=0o444;info.mtime=0;ar.addfile(info,io.BytesIO(raw))
seen=set()
with tarfile.open(archive,'r|') as ar:
 for m in ar:
  assert m.isfile() and m.name in members and m.name not in seen
  raw=ar.extractfile(m).read();assert len(raw)==members[m.name]['bytes'] and sha(raw)==members[m.name]['sha256'];seen.add(m.name)
assert seen==set(names)
asset=dict(name='gc-worker-pipeline-candidate',bytes=archive.stat().st_size,sha256=sha(archive.read_bytes()),members=members)
boot=sources['boot'];node=next(n for n in ast.parse(boot).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BOUNDARY_ASSET' for t in n.targets));old_asset=ast.get_source_segment(boot,node);new_asset='BOUNDARY_ASSET = '+repr(asset)
boot=boot.replace(old_asset,new_asset,1)
changes=[('from validate_gc_worker_evidence import validate_gc_evidence,strict_json','from validate_heap_worker_evidence import validate_gc_evidence,strict_json'),("candidate/'gc-control-source-pins.json'","candidate/'heap-control-source-pins.json'"),('report.update(gc_worker_pipeline_control_qualified=True,','report.update(heap_fetch_pipeline_control_qualified=True,gc_worker_pipeline_control_qualified=True,')]
for a,b in changes:assert boot.count(a)==1;boot=boot.replace(a,b)
restored=boot.replace(new_asset,old_asset,1)
for a,b in changes:restored=restored.replace(b,a)
assert restored==sources['boot']
(root/'gc-only-clearml-bootstrap.py').write_text(boot);boot_sha=sha(boot.encode())
authority='''def validate_heap_authority(grant):
    assert grant['scope']=='SparseCoop_original64_batch_heap_fetch_control_once'
    assert grant['human_approved'] is True and grant['publication_once'] is True and grant['CPU_GC_worker_control_once'] is True
    assert grant['CPU_heap_fetch_control_once'] is True
    assert type(grant['maximum_CPU_control_attempts']) is int and grant['maximum_CPU_control_attempts']==1
    assert grant['automatic_retry'] is False and grant['new_native_model_retry_authorized'] is False and grant['full_training_authorized'] is False
    assert grant['package_sha256']==PACKAGE_LITERAL and grant['package_bytes']==BYTES_LITERAL and grant['destination']=='http://10.100.34.118:8081'
'''.replace('PACKAGE_LITERAL',repr(asset['sha256'])).replace('BYTES_LITERAL',str(asset['bytes']))
publisher=sources['publisher'].replace('69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303',asset['sha256']).replace('112640',str(asset['bytes']))
publisher=publisher.replace('def main():',authority+'\n\ndef main():',1)
anchor="    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'";assert publisher.count(anchor)==1;publisher=publisher.replace(anchor,'    validate_heap_authority(grant)\n'+anchor)
publisher=publisher.replace('SparseCoop fork GC24worker pipeline source publication once 20261030','SparseCoop original64 heap-fetch control source publication once 20261102').replace('artifact_object=str(path), wait_on_upload=True)','artifact_object=str(path), wait_on_upload=True, retries=0)')
(root/'publish_gc_control_once.py').write_text(publisher)
dispatch=sources['dispatcher'].replace("PARENT = '8dd3bf0dcf064ac8b9e9fcbbea248'","PARENT = '49b7ee412456475d9514b7f78ccbada6'")
# Bind to the actually qualified CPU predecessor, not a new numerical attempt.
dispatch=dispatch.replace("PARENT = '8dd3bf0dcf064ac8b9e77606f80fd542'","PARENT = '49b7ee412456475d9514b7f78ccbada6'")
dispatch=dispatch.replace('69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303',asset['sha256']).replace('112640',str(asset['bytes'])).replace('eaa8a9436a753b9ed94a4b6d62a30fdfe3b5adc6ac3b500776da2992c29504df',boot_sha)
dispatch=dispatch.replace("assert str(parent.status) == 'failed', 'original diagnostic failure must remain preserved'","assert str(parent.status) == 'completed', 'qualified original CPU control must remain preserved'")
dispatch=dispatch.replace("== 'd31ba818ad8ebac4512390798d63e9dfc7cac5242c3ec608a7ffa32523644687'","== 'eaa8a9436a753b9ed94a4b6d62a30fdfe3b5adc6ac3b500776da2992c29504df'")
dispatch=dispatch.replace('def main():',authority+'\n\ndef main():',1);assert dispatch.count(anchor)==1;dispatch=dispatch.replace(anchor,'    validate_heap_authority(grant)\n'+anchor)
dispatch=dispatch.replace('fused versus GC Linux24workers per logical rank,64unique batches384samples each; up to9984prefetch sample fetches; no model or optimizer; not192concurrent','original versus GC and fetch-heap-release Linux24workers per logical rank,64unique batches384samples each; up to9984prefetch sample fetches; no model or optimizer; not192concurrent')
dispatch=dispatch.replace('SparseCoop fused versus fork GC24worker Linux pipeline report-path-fix once 20261101','SparseCoop original versus heap-fetch Linux24worker pipeline control once 20261102')
old_gate=next(n for n in ast.parse(sources['dispatcher']).body if isinstance(n,ast.FunctionDef) and n.name=='worker_gate');new_gate=next(n for n in ast.parse(dispatch).body if isinstance(n,ast.FunctionDef) and n.name=='worker_gate');assert ast.dump(old_gate,include_attributes=False)==ast.dump(new_gate,include_attributes=False)
(root/'dispatch_gc_control_once.py').write_text(dispatch)
collector=sources['collector'].replace('validate_gc_worker_evidence','validate_heap_worker_evidence').replace('gc-control-source-pins.json','heap-control-source-pins.json')
collector=collector.replace("    assert summary['gc_worker_pipeline_control_qualified'] is True","    assert summary['gc_worker_pipeline_control_qualified'] is True and summary['heap_fetch_pipeline_control_qualified'] is True")
collector=collector.replace('def main():',authority+'\n\ndef main():',1)
anchor2="    assert grant['human_approved'] is True and grant['CPU_GC_worker_control_once'] is True and grant['publication_once'] is True";assert collector.count(anchor2)==1;collector=collector.replace(anchor2,anchor2+'\n    validate_heap_authority(grant)')
oldfailure="    assert status=='completed','failed terminal preserved; no automatic retry or qualification'"
newfailure='''    if status!='completed':
        members=[]
        with tarfile.open(out/'partial-or-complete-rank-reports.tar.gz') as archive:
            for m in archive:
                path=Path(m.name);assert not path.is_absolute() and '..' not in path.parts
                if m.isdir():continue
                assert m.isfile();raw=archive.extractfile(m).read();assert len(raw)==m.size
                members.append(dict(name=m.name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        (out/'failed-control-preserved.json').write_text(json.dumps(dict(task_id=a.task_id,status=status,all_three_registered_artifacts_SHA_passed=True,archive_members=members,qualified=False,automatic_retry=False),indent=2)+'\\n')
        print(json.dumps(dict(task_id=a.task_id,status=status,failed_control_preserved=True,qualified=False,automatic_retry=False)))
        return'''
assert collector.count(oldfailure)==1;collector=collector.replace(oldfailure,newfailure)
collector=collector.replace('complete825file_scope=proof','complete_original_and_heap_file_scope=proof').replace('complete-GC24worker-control-readback.json','complete-heap-fetch-control-readback.json')
(root/'collect_gc_outputs.py').write_text(collector)
for n in ['publish_gc_control_once.py','dispatch_gc_control_once.py','collect_gc_outputs.py','gc-only-clearml-bootstrap.py']:compile((root/n).read_bytes(),n,'exec')
prep=dict(at=datetime.datetime.now().astimezone().isoformat(),asset=asset,package=dict(bytes=asset['bytes'],sha256=asset['sha256']),bootstrap=dict(bytes=len(boot.encode()),sha256=boot_sha),publisher=dict(sha256=sha(publisher.encode())),dispatcher=dict(sha256=sha(dispatch.encode())),registered_collector=dict(sha256=sha(collector.encode())),reader=dict(sha256=sha((root/'validate_heap_worker_evidence.py').read_bytes())),evidence_contract=dict(sha256=sha((root/'heap_evidence_contract.py').read_bytes())),software_controls_before_release=67,package_all16_members_full_SHA_passed=True,bootstrap_all_original_runtime_input_resource_and_timeout_statements_retained=True,worker_gate_AST_unchanged=True,release_controls_not_yet_run=True,publication_authorized=False,CPU_control_authorized=False,actual_pipeline_or_model_executed=False,publication_attempt_used=0,CPU_control_attempt_used=0,new_native_model_retry_authorized=False)
(root/'held-gc-package-preparation.json').write_text(json.dumps(prep,indent=2)+'\n')
files=[]
for n in ['gc-worker-pipeline-candidate.tar','gc-only-clearml-bootstrap.py','publish_gc_control_once.py','dispatch_gc_control_once.py','collect_gc_outputs.py','held-gc-package-preparation.json']:
 raw=(root/n).read_bytes();files.append(dict(name=n,bytes=len(raw),sha256=sha(raw),data=base64.b64encode(raw).decode()))
print(json.dumps(dict(preparation=prep,files=files)))
"""
paths={'boot':OLD/'report-source-path-fix-20261101/gc-only-clearml-bootstrap.py','publisher':OLD/'publish_gc_control_once.py','dispatcher':OLD/'report-source-path-fix-20261101/dispatch_gc_control_once.py','collector':OLD/'collect_gc_outputs.py'}
p=dict(sources={n:base64.b64encode(f.read_bytes()).decode() for n,f in paths.items()},plan=base64.b64encode((OLD/'execution-plan.json').read_bytes()).decode())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
(H/'release-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
for row in v['files']:
 with (H/row['name']).open('xb') as f:f.write(base64.b64decode(row['data']))
(H/'release-preparation-on112.json').write_text(json.dumps(v['preparation'],indent=2)+'\n');print(json.dumps({k:x for k,x in v['preparation'].items() if k!='asset'}))
