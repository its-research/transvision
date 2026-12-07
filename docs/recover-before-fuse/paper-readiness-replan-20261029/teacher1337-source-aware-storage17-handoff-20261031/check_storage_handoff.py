"""Small-file controls only. Never execute the real final byte-index collection."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json,os,tempfile
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('current_storage_gate',P/'collect_current_storage17.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
def passed(name):checks.append(name)
def rejected(name,fn):
 try:fn()
 except (AssertionError,FileNotFoundError):passed(name)
 else:raise AssertionError(name)
with tempfile.TemporaryDirectory(prefix='storage-handoff-controls-') as d:
 d=Path(d).resolve();p=d/'tiny';p.write_bytes(b'original witness bytes');pin=m.ref(p);old=m.identity(p)
 out=m.validate_current_file(pin,old);assert out['unchanged_original_final_SHA_proof_reused'] and not out['complete_byte_SHA_recomputed'];passed('exact full stat identity retains original complete SHA proof')
 altered=old.copy();altered[0]+=1
 out=m.validate_current_file(pin,altered);assert out['complete_byte_SHA_recomputed'] and not out['unchanged_original_final_SHA_proof_reused'];passed('device-only change forces actual full SHA reread')
 assert m.validate_current_file(pin,None)['complete_byte_SHA_recomputed'];passed('baseline without stat proof requires full bytes')
 for i,label in [(1,'inode'),(2,'size'),(3,'mtime'),(4,'ctime')]:
  x=old.copy();x[i]+=1;assert m.validate_current_file(pin,x)['complete_byte_SHA_recomputed'];passed(label+' difference forces full bytes')
 bad=dict(pin,sha256='0'*64);rejected('different full byte SHA rejected after device change',lambda:m.validate_current_file(bad,altered))
 p.write_bytes(b'bad');rejected('changed file size rejected',lambda:m.validate_current_file(pin,old))
 link=Path(d)/'link';link.symlink_to(p);rejected('file symlink rejected',lambda:m.regular(link))
 nested=Path(d)/'nested';nested.mkdir();(nested/'file').write_bytes(b'abc');alias=Path(d)/'alias';alias.symlink_to(nested,target_is_directory=True);rejected('symlink parent rejected',lambda:m.regular(alias/'file'))
 p.write_bytes(b'original witness bytes');pin=m.ref(p);real=m.sha
 def changed_during_hash(q):
  value=real(q);os.utime(q,ns=(q.stat().st_atime_ns,q.stat().st_mtime_ns+1000000));return value
 m.sha=changed_during_hash
 rejected('file instability during complete SHA rejected',lambda:m.validate_current_file(pin,None));m.sha=real
manifest,_=m.contract();assert len(manifest['entries'])==17;passed('actual source map retains other16 and exact new0005 same source entry')
seen,helper=m.inspect();assert not seen['all17_plus_baseline_terminal_and_final_collectors']
missing={r['sequence'] for r in seen['rows'] if r['state']!='complete_storage_only' or not r['final_collector_exists']};assert missing=={'0005','0004'};passed('real inspection holds exactly current0005 and unstarted0004')
assert next(r for r in seen['rows'] if r['sequence']=='0005')['folder']==str(m.NEW);passed('new0005 never resolved to old interrupted directory')
count=0
for row in seen['rows']:
 if row['final_collector_exists']:
  prep=m.read_ref(row['preparation']);record=json.loads((Path(row['folder'])/'complete-storage-qualified-followup.json').read_bytes());m.validate_final_record(record,prep,row['sequence']=='0055');count+=1
assert count==16;passed('baseline0055 and15 actual final receipts keep original distinct schemas and flags')
real_validator=m.validate_current_file
planned=[]
def metadata_only(pin,prior):
 q=m.regular(pin['path']);assert q.stat().st_size==pin['bytes']
 planned.append(dict(file=pin,prior_identity=prior,current_identity=m.identity(q)))
 return dict(file=pin,current_identity=m.identity(q),metadata_preparation_only_not_complete_SHA=True)
m.validate_current_file=metadata_only
for row in seen['rows']:
 if row['final_collector_exists']:
  item=m.collect_one(row);assert len(item['files'])==13
m.validate_current_file=real_validator
assert len(planned)==16*13
passed('all16 real completed receipts metadata linkage and exact13 paths validate without large byte scans')
r=json.loads((m.OLD/'sequence0062/complete-storage-qualified-followup.json').read_bytes());prep=m.read_ref(r['source_preparation'])
for field,value in [('new_numerical_acceptance',True),('full_stored_and_decoded_SHA_reread_on_terminal_collection',False),('all_schema_witness_key_order_and_original_witness_bytes_verified',False),('sequence','0005'),('source_task','wrong'),('original_source_SHA','0'*64)]:
 bad=copy.deepcopy(r);bad[field]=value;rejected(field+' tamper rejected',lambda bad=bad:m.validate_final_record(bad,prep,False))
assert not (P/'current17-plus0055-byte-qualified-index.json').exists();passed('real final index and all large file byte scans never executed by controls')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='source_aware17_storage_handoff_small_file_controls_v1',passed=len(checks),checks=checks,entry=m.ref(P/'collect_current_storage17.py'),real_predecessor_inspection=seen,large_real_data_hashes_executed=0,new_storage_or_numeric_or_transfer_execution=False,existing_attempts_mutated=False,goal_complete=False)
with (P/'small-file-controls-and-held-inspection-v2.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),held_sequences=sorted(missing),real_large_file_scans=0)))
