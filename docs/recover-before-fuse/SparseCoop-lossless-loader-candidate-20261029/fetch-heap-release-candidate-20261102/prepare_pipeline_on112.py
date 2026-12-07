"""Derive CPU control/source reader on112; no publication or experiment here."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
OLD=H.parent/'fork-gc-memory-candidate-20261030'
REMOTE=r"""
from pathlib import Path
import sys,json,base64,hashlib,ast,subprocess
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-SparseCoop-fetch-heap-pipeline-preparation-20261102');root.mkdir(exist_ok=False);old=Path('/home/lbin/rbf-SparseCoop-GC-original8rank-candidate-20261102')
sha=lambda b:hashlib.sha256(b).hexdigest()
original=base64.b64decode(p['producer']).decode();reader=base64.b64decode(p['reader']).decode();oldpins=json.loads(base64.b64decode(p['pins']))
assert sha(original.encode())=='f0d01ed30cd96377185acc470ff180be345935ab8d76a92ed33cc81428d115d0'
assert sha(reader.encode())=='db60fc0cdecf3afdd4ce674405ba902dad70248dcf71b7f88b341d3c7931f519'
for name,row in oldpins['sources'].items():
 if name=='run_gc_fork_pipeline_control.py':continue
 raw=(old/name).read_bytes();assert len(raw)==row['bytes'] and sha(raw)==row['sha256'];(root/name).write_bytes(raw)
for name,data in p['new_sources'].items():
 assert Path(name).name==name;raw=base64.b64decode(data);compile(raw,name,'exec');(root/name).write_bytes(raw)
# Preserve the original numerical comparison functions, all original run guards,
# sampler loops, batch loops, shutdown, seeding and RNG comparisons.
old_import='from gc_native_loader import bind_gc_original_native_builder'
new_import='from heap_gc_native_loader import bind_heap_gc_original_native_builder\nfrom torch113_source_gate import require_original_torch_sources'
candidate=original.replace(old_import,new_import).replace('else bind_gc_original_native_builder(build_dataloader)','else bind_heap_gc_original_native_builder(build_dataloader)')
anchor='    os.chdir(args.dataset_root);records='
before="    result['heap_Torch_source_gate_before']=require_original_torch_sources(torch)\n"
assert candidate.count(anchor)==1;candidate=candidate.replace(anchor,before+anchor)
anchor='    assert not torch.cuda.is_initialized()\n'
after="    result['heap_Torch_source_gate_after']=require_original_torch_sources(torch)\n    assert result['heap_Torch_source_gate_before']==result['heap_Torch_source_gate_after']\n"
assert candidate.count(anchor)==1;candidate=candidate.replace(anchor,anchor+after)
oldlist="'readonly_memory_attribution.py','run_gc_fork_pipeline_control.py']"
newlist="'readonly_memory_attribution.py','run_gc_fork_pipeline_control.py','fetch_heap_release.py','heap_gc_native_loader.py','torch113_source_gate.py']"
assert candidate.count(oldlist)==1;candidate=candidate.replace(oldlist,newlist)
candidate=candidate.replace('GC-fork control;no model;not192simultaneous','GC-fork and child fetch-heap-release control;no model;not192simultaneous')
restored=candidate.replace(new_import,old_import).replace('else bind_heap_gc_original_native_builder(build_dataloader)','else bind_gc_original_native_builder(build_dataloader)').replace(before,'').replace(after,'').replace(newlist,oldlist).replace('GC-fork and child fetch-heap-release control;no model;not192simultaneous','GC-fork control;no model;not192simultaneous')
assert restored==original and ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False)
(root/'run_gc_fork_pipeline_control.py').write_text(candidate)
source_names=list(oldpins['sources'])+['fetch_heap_release.py','heap_gc_native_loader.py','torch113_source_gate.py'];assert len(source_names)==11
pins=dict(kind='heap_release_original_full_pipeline_sources_v1',sources={n:dict(bytes=(root/n).stat().st_size,sha256=sha((root/n).read_bytes())) for n in source_names})
(root/'heap-control-source-pins.json').write_text(json.dumps(pins,indent=2)+'\n')
# Only metadata source cardinality and explicit extra policy-file coverage change.
head='import hashlib,json,math';newhead=head+'\nfrom heap_evidence_contract import validate_heap_files'
oldline='    assert set(files)==expected_files and len(expected_files)==825'
newline='    heap_files=validate_heap_files(r,files,pins)\n    expected_files.update(heap_files)\n    assert set(files)==expected_files and len(expected_files)==828+len(heap_files)'
newreader=reader.replace(head,newhead).replace('assert len(sources)==8','assert len(sources)==11').replace(oldline,newline).replace('source_files=8,complete_output_files=825','source_files=11,complete_output_files=len(expected_files)')
back=newreader.replace(newhead,head).replace('assert len(sources)==11','assert len(sources)==8').replace(newline,oldline).replace('source_files=11,complete_output_files=len(expected_files)','source_files=8,complete_output_files=825')
assert back==reader
(root/'validate_heap_worker_evidence.py').write_text(newreader)
for q in root.glob('*.py'):compile(q.read_bytes(),q.name,'exec')
# Re-run the small protocol checks only because the install proof was corrected
# to say forwarding enabled, rather than claiming a factory call already happened.
r=subprocess.run(['python3','-B','check_protocol.py'],cwd=root,capture_output=True)
(root/'protocol-v2-execution.json').write_text(json.dumps(dict(exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode()),indent=2)+'\n');assert r.returncode==0,r.stderr.decode()
proof=dict(old_control_SHA256=sha(original.encode()),old_independent_reader_SHA256=sha(reader.encode()),all_original_batch_layout_RNG_and_sampler_loops_AST_retained=True,source_list_explicitly_extended_from8to11=True,all_original_reader_numeric_and_RNG_assertions_byte_retained=True,extra_metadata_files_must_be_explicitly_bound=True,source_pins=pins,protocol21_controls_current_source_passed=True,heap_integration_real_Torch_controls_not_yet_run=True,heap_evidence_contract_controls_not_yet_run=True,actual_Linux64_batch_execution=False,publication_attempts_used=0,model_executed=False,Mac_computation=False)
(root/'pipeline-source-preparation.json').write_text(json.dumps(proof,indent=2)+'\n')
names=['run_gc_fork_pipeline_control.py','validate_heap_worker_evidence.py','heap-control-source-pins.json','software-controls.json']
files=[]
for n in names:
 raw=(root/n).read_bytes();files.append(dict(name=n,bytes=len(raw),sha256=sha(raw),data=base64.b64encode(raw).decode()))
print(json.dumps(dict(proof=proof,files=files)))
"""
names=['fetch_heap_release.py','heap_gc_native_loader.py','torch113_source_gate.py','heap_evidence_contract.py','check_protocol.py']
p=dict(producer=base64.b64encode((OLD/'run_gc_fork_pipeline_control.py').read_bytes()).decode(),reader=base64.b64encode((OLD/'validate_gc_worker_evidence.py').read_bytes()).decode(),pins=base64.b64encode((OLD/'gc-control-source-pins.json').read_bytes()).decode(),new_sources={n:base64.b64encode((H/n).read_bytes()).decode() for n in names})
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
(H/'pipeline-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
for row in v['files']:
 with (H/row['name']).open('xb') as f:f.write(base64.b64decode(row['data']))
(H/'pipeline-source-preparation-on112.json').write_text(json.dumps(v['proof'],indent=2)+'\n');print(json.dumps(v['proof']))
