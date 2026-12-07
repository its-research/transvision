"""Small-file consumer gates and unchanged source/launch body controls only."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json,tempfile
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('source17_current_index_reader_controls',P/'read_current_storage_index.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
gate=reader.load_gate();checks=[]
def ok(name):checks.append(name)
def reject(name,fn):
 try:fn()
 except (AssertionError,FileNotFoundError,KeyError):ok(name)
 else:raise AssertionError(name)
with tempfile.TemporaryDirectory(prefix='current-storage-index-controls-') as temporary:
 q=Path(temporary).resolve()/'tiny';q.write_bytes(b'complete SHA proven bytes');pin=gate.ref(q);identity=gate.identity(q)
 proof=dict(file=pin,current_identity=identity,prior_identity=identity,complete_byte_SHA_recomputed=False,unchanged_original_final_SHA_proof_reused=True)
 assert reader.validate_file_proof(proof,pin,identity,gate);ok('exact original full stat proof reusable')
 old=identity.copy();old[0]+=1;rebound=dict(file=pin,current_identity=identity,prior_identity=old,complete_byte_SHA_recomputed=True,unchanged_original_final_SHA_proof_reused=False)
 assert reader.validate_file_proof(rebound,pin,old,gate);ok('device change admitted only with collected complete expected byte proof')
 no_prior=dict(file=pin,current_identity=identity,prior_identity=None,complete_byte_SHA_recomputed=True,unchanged_original_final_SHA_proof_reused=False)
 assert reader.validate_file_proof(no_prior,pin,None,gate);ok('baseline no-stat case requires collected full byte proof')
 for key,value,label in [('complete_byte_SHA_recomputed',False,'changed identity cannot reuse old proof'),('unchanged_original_final_SHA_proof_reused',True,'contradictory full-byte and reused flags rejected'),('prior_identity',None,'original qualified stat provenance cannot be discarded')]:
  bad=copy.deepcopy(rebound);bad[key]=value;reject(label,lambda bad=bad:reader.validate_file_proof(bad,pin,old,gate))
 bad=copy.deepcopy(proof);bad['file']['sha256']='0'*64;reject('different original expected SHA rejected',lambda:reader.validate_file_proof(bad,pin,identity,gate))
 q.write_bytes(b'changed');reject('post-index current bytes/stat change blocks release',lambda:reader.validate_file_proof(proof,pin,identity,gate))
 q.unlink();reject('deleted original file blocks release',lambda:reader.validate_file_proof(proof,pin,identity,gate))
result=reader.admit();assert result['admitted'] is False and {v['sequence'] for v in result['missing']}=={'0005','0004'};ok('actual source-aware predecessor keeps0005 and0004 missing gates')
observed,_=gate.inspect();reject('incomplete actual predecessor cannot be admitted by arbitrary index',lambda:reader.validate_index({},observed,gate))
assert not reader.INDEX.exists();ok('no real complete-byte index fabricated')
proof=json.loads((P/'source-aware-downstream-adapter-proof.json').read_bytes())
for row in proof['adapters']:
 original=Path(row['original_entry']['path']);candidate=Path(row['new_entry']['path'])
 assert gate.ref(original)==row['original_entry'] and gate.ref(candidate)==row['new_entry']
 old=original.read_text();new=candidate.read_text();start=' manifest=json.loads(MANIFEST.read_bytes())'
 assert old[old.index(start):]==new[new.index(start):];ok(row['rank']+' original source/authority/resource/predecessor/once-launch body byte-identical')
 assert 'current.admit(args.current17_index_sha256)' in new and proof['reader']['sha256']==reader.sha(P/'read_current_storage_index.py');ok(row['rank']+' immutable current-index reader bound')
 manifest=json.loads((original.parent/'six-source-bound-storage-preparation.json').read_bytes())
 assert all(not (Path(v['entry']['path']).parent/'attempt-once').exists() and not (Path(v['entry']['path']).parent/'launch.json').exists() for v in manifest['entries']);ok(row['rank']+' all6 original attempt slots remain unused')
assert proof['original_entries_retained'] and proof['no_actual_storage_numeric_or_transfer_execution'];ok('old entries and all existing attempts preserved')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='source_aware17_downstream_current_byte_consumer_controls_v1',passed=len(checks),checks=checks,reader=gate.ref(P/'read_current_storage_index.py'),adapter_proof=gate.ref(P/'source-aware-downstream-adapter-proof.json'),actual_predecessor=result,large_real_source_SHA_scans=0,new_storage_or_numeric_or_transfer_execution=False,complete_real_index_consumption_not_yet_executed=True)
with (P/'downstream-consumer-controls.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),actual_predecessor_admitted=False,real_storage_started=False)))
