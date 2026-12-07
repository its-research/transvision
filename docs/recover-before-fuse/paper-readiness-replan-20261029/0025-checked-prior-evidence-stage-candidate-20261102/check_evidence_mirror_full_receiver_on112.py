"""End-to-end synthetic receiver test on112; never uses original payloads."""
from pathlib import Path
import json,shlex,subprocess
HERE=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import ast,base64,copy,datetime,hashlib,json,subprocess,sys,tempfile
raw=sys.stdin.buffer.read();tree=ast.parse(raw);compile(tree,'candidate','exec')
remote=next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REMOTE' for t in n.targets));original=ast.parse(remote)
root=Path(tempfile.mkdtemp(prefix='rbf-evidence-mirror-full-receiver-control-'));base='/Volumes/Data/test/recover-before-fuse'
source=root/'existing.bin';source.write_bytes(b'existing reference')
def ref(name,data):return dict(path=base+'/'+name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
existing=ref('existing.bin',source.read_bytes());new=ref('new.bin',b'new evidence bytes');empty=ref('empty.log',b'')
plan=dict(original_virtual_base=base,remote_owned_root='',existing112=[dict(reference=existing,existing112_path=str(source))],Mac_to112=[dict(reference=new),dict(reference=empty)])
controls=[];proofs=[]
def run(name,mutate=None,body=b'new evidence bytes',approved=True,wrong_manifest=False,optimize=False,repeat=False):
 owned=root/name;p=copy.deepcopy(plan);p['remote_owned_root']=str(owned)
 if mutate:mutate(p)
 manifest=(json.dumps(p,indent=2)+'\n').encode();sha=hashlib.sha256(manifest).hexdigest();auth=dict(kind='explicit_teacher1337_checked_prior_evidence_Mac_to112_once',manifest_sha256=sha,approved=approved,human_reply='SYNTHETIC ONLY - not an actual transport grant')
 header=dict(manifest=base64.b64encode(manifest).decode(),expected_manifest_sha256=('0'*64 if wrong_manifest else sha),authorization=auth)
 # Substitute ONLY two fixed deployment constants for this synthetic run.
 # All predicates, body reads/writes, authorization, SHA, EOF and receipts remain.
 replacements={'58c964019abdf472b13a7751eb4d6d16d00c3efaaee1ec16da29673654916d65':sha,'/home/lbin/rbf0025-checked-prior-evidence-stage-20261102':str(owned)}
 class Replace(ast.NodeTransformer):
  def __init__(self,m):self.m=m;self.count=0
  def visit_Constant(self,n):
   if isinstance(n.value,str) and n.value in self.m:self.count+=1;return ast.copy_location(ast.Constant(value=self.m[n.value]),n)
   return n
 swap=Replace(replacements);derived=swap.visit(copy.deepcopy(original));assert swap.count==2
 inverse=Replace({v:k for k,v in replacements.items()});restored=inverse.visit(copy.deepcopy(derived));assert inverse.count==2 and ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False)
 script=ast.unparse(ast.fix_missing_locations(derived));payload=(json.dumps(header)+'\n').encode()+body
 args=[sys.executable]+(['-O'] if optimize else [])+['-B','-c',script]
 r=subprocess.run(args,input=payload,capture_output=True,timeout=15)
 if repeat:
  assert r.returncode==0,r.stderr.decode();r=subprocess.run(args,input=payload,capture_output=True,timeout=15)
 success=name=='success'
 assert (r.returncode==0)==success,dict(name=name,exit=r.returncode,stderr=r.stderr.decode())
 if success:
  output=json.loads(r.stdout);receipt=(owned/'receipt.json').read_bytes();assert hashlib.sha256(receipt).hexdigest()==output['receipt_SHA256'] and len(receipt)==output['receipt_bytes']
  value=json.loads(receipt);assert value['file_count']==3 and value['all_saved_files_SHA_rechecked_after_whole_transfer'] and not value['full_teacher_qualified']
  for row in value['files']:
   saved=Path(row['mirrored_path']).read_bytes();assert hashlib.sha256(saved).hexdigest()==row['reference']['sha256'] and len(saved)==row['reference']['bytes']
  assert (owned/'mirror/empty.log').stat().st_size==0
 elif owned.exists() and not repeat:
  assert not (owned/'receipt.json').exists()
 controls.append(name);proofs.append(dict(case=name,exit=r.returncode,owned_synthetic_directory=str(owned),only_two_deployment_constants_changed=True,original_body_AST_reverse_equals_original=True))
run('success')
run('unapproved',approved=False)
run('manifest-tampered',wrong_manifest=True)
run('assertions-disabled',optimize=True)
run('truncated',body=b'new')
run('corrupt',body=b'NEW evidence bytes')
run('trailing-bytes',body=b'new evidence bytes!')
run('original-database-ref',mutate=lambda p:p['Mac_to112'][0]['reference'].update(path=base+'/source.sqlite'))
run('duplicate-destination',mutate=lambda p:p['Mac_to112'].append(copy.deepcopy(p['Mac_to112'][0])))
run('outside-base',mutate=lambda p:p['Mac_to112'][0]['reference'].update(path='/tmp/unauthorized.bin'))
run('parent-traversal',mutate=lambda p:p['Mac_to112'][0]['reference'].update(path=base+'/../outside.bin'))
run('repeat-existing-root',repeat=True)
print(json.dumps(dict(kind='teacher3407_evidence_mirror_full_receiver_synthetic_end_to_end_controls_on112',at=datetime.datetime.now().astimezone().isoformat(),source_bytes=len(raw),source_SHA256=hashlib.sha256(raw).hexdigest(),receiver_SHA256=hashlib.sha256(remote.encode()).hexdigest(),controls_passed=len(controls),controls=controls,proofs=proofs,original_evidence_payload_read_or_transferred=False,original_stage_once_marker_consumed=False,full_original_reader_or_scientific_check_executed=False,Mac_computation=False)))
'''
with (HERE/'stage_small_evidence_mirror_once.py').open('rb') as f:r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],stdin=f,text=True,capture_output=True,timeout=90)
with (HERE/'evidence-mirror-full-receiver-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
with (HERE/'evidence-mirror-full-receiver-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
v=json.loads(r.stdout);print(json.dumps({k:x for k,x in v.items() if k!='proofs'}))
