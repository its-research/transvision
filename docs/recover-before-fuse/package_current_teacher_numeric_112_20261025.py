"""Package current prepared source only; do not assemble full inputs or execute."""
import ast,datetime,gzip,hashlib,io,json,tarfile
from pathlib import Path
B=Path('/Volumes/Data/test/recover-before-fuse');P=B/'teacher3407-hotpath-gpu4-7-20261023/report-name-fix/reuse-report-fix'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
oldp=P/'unrestricted112-teacher-entry-prepared.json';old=json.loads(oldp.read_text());changes=[]
for name,pin in old['files'].items():
 current=P/name
 if name.startswith('prepare_'):
  before=P/(name+'.before-receipt-path-fix');assert sha(before)==pin
  a=b"serialization=d/'serialization-check/receipt.json'";z=b"serialization=d/'serialization-check/serialization-receipt.json'"
  raw=before.read_bytes();assert raw.count(a)==1 and raw.replace(a,z)==current.read_bytes();changes.append({'file':name,'before_sha256':pin,'after_sha256':sha(current),'only_change':'serialization receipt filename; original numeric/coverage gates unchanged'})
 else:assert sha(current)==pin
jc=json.loads((P/'unrestricted112-teacher-join-controls.json').read_text());assert sha(P/'join_mixed_teacher_numeric_112.py')==jc['candidate_sha256']
basep=P/'mixed-numeric-driver-readiness-v3.json';base=json.loads(basep.read_text());assert sha(Path(base['archive']))==base['archive_sha256']
for name,spec in base['members'].items():
 actual=P/name
 if name=='prepare_mixed_numeric_manifest.py':assert sha(P/(name+'.before-receipt-path-fix'))==spec['sha256']
 else:assert sha(actual)==spec['sha256'] and actual.stat().st_size==spec['bytes']
binding=P/'expected-runtime-sources-by-producer.json';bind=json.loads(binding.read_text());jtree=ast.parse((P/'join_mixed_teacher_numeric_112.py').read_text());oraclepins=ast.literal_eval(next(n.value for n in jtree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PINS' for t in n.targets)));assert len(oraclepins)==6
for name,pin in oraclepins.items():assert bind['frozen_runtime_files']['runtime/independent-storage-v2/'+name]==pin
statep=P/'sealed-sequence-readback/collection-state.json';state=json.loads(statep.read_text());tested=[]
for row in state['sequences']:
 if row['reused']:continue
 path=P/'sealed-sequence-readback'/('sequence'+row['sequence'])/'serialization-check/serialization-receipt.json';assert str(path)==row['serialization_receipt'] and sha(path)==row['serialization_receipt_sha256'];ser=json.loads(path.read_text());assert ser['sequence']==row['sequence'] and ser['producer']==row['source_task'] and ser['independent_serialization']['exact_export_features_and_targets_verified'];tested.append(row['sequence'])
assert len(tested)==18
names=['run_mixed_teacher_numeric_112.py','prepare_mixed_numeric_manifest_112.py','join_mixed_teacher_numeric_112.py','validate_mixed_teacher_receipt.py','validate_mixed_native_provenance.py','expected-runtime-sources-by-producer.json','mixed-native-provenance-controls.json','mixed-numeric-entry-controls.json','mixed-numeric-join-controls.json','unrestricted112-teacher-join-controls.json','teacher3407-factor-coverage-binding.json','teacher3407-reference-revalidation-20261023.json']
rows={}
for name in names:
 raw=(P/name).read_bytes()
 if name.endswith('.py'):compile(raw,name,'exec')
 else:json.loads(raw)
 rows[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
out=P/'numeric-112-source-package-v4-20261025';out.mkdir(exist_ok=False);archive=out/'sources.tar.gz'
with archive.open('xb') as f:
 with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as gz:
  with tarfile.open(fileobj=gz,mode='w|') as tar:
   for name in sorted(names):
    raw=(P/name).read_bytes();i=tarfile.TarInfo(name);i.size=len(raw);i.mtime=0;i.mode=0o644;tar.addfile(i,io.BytesIO(raw))
seen=set()
with tarfile.open(archive) as tar:
 for m in tar:
  assert m.isfile() and m.name in rows and m.name not in seen;raw=tar.extractfile(m).read();assert len(raw)==rows[m.name]['bytes'] and hashlib.sha256(raw).hexdigest()==rows[m.name]['sha256'];seen.add(m.name)
assert seen==set(names)
report={'at':datetime.datetime.now().astimezone().isoformat(),'kind':'current_112_teacher_numeric_source_candidate_v4','supersedes_stale_source_identity_receipt':{'path':str(oldp),'sha256':sha(oldp)},'historical_v3_source_package':{'path':base['archive'],'sha256':base['archive_sha256'],'preserved':True},'path_only_changes':changes,'existing_new_producer_serialization_receipts_path_SHA_rechecked':tested,'unchanged_frozen_math_oracle_pins':oraclepins,'members':rows,'archive':{'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'all_members_full_byte_readback_passed':True},'resource_policy':'inherit_host_resources','adds_CPU_RAM_limits':False,'original_full_scope':{'sequences':46,'events':7445,'factor_rows':223355,'target_ATOL_RTOL':1e-8,'factor_ATOL_RTOL':1e-4},'current_verified_sequences':29,'full46_transport_still_required':True,'full_manifest_assembled':False,'resource_admission_complete':False,'numerical_execution_performed':False,'same_resource_cost_accepted':False,'teacher_modified':False,'published':False,'full_teacher_accepted':False}
(out/'readiness.json').write_text(json.dumps(report,indent=2)+'\n');(out/'packager-source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({'report':str(out/'readiness.json'),'sha256':sha(out/'readiness.json'),'archive':report['archive'],'real_new_sequence_receipts_checked':len(tested),'full_manifest_assembled':False,'numeric_execution':False}))
