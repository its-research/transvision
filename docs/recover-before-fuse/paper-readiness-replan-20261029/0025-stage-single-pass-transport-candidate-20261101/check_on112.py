"""Source transport only on Mac; AST and synthetic receiver checks on112."""
from pathlib import Path
import json,shlex,subprocess
P=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path,PurePosixPath
import sys,json,ast,hashlib,io,tempfile,copy
p=json.load(sys.stdin);old=p['old'];new=p['new']
restored=new.replace("ROOT='/home/lbin/rbf-original1337-first0025-cache-numeric-20261030-transport-repair-20261101'","ROOT='/home/lbin/rbf-original1337-first0025-cache-numeric-20261030'").replace("marker=HERE/(a.mode+'-single-pass-transport-local-once-request.json')","marker=HERE/(a.mode+'-local-once-request.json')").replace("assert source.stat().st_size==spec['bytes']  # Full SHA stays mandatory in original remote stage receiver.","assert source.stat().st_size==spec['bytes'] and sha(source)==spec['sha256']")
assert restored==old
def literals(text):
 return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(text).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
a,b=literals(old),literals(new);assert a['REMOTE']==b['REMOTE'];compile(new,'candidate.py','exec');compile(b['REMOTE'],'REMOTE','exec')
tree=ast.parse(b['REMOTE']);stage=next(n for n in tree.body if isinstance(n,ast.If) and ast.unparse(n.test)=="mode == 'stage'" and len(n.body)>1)
loop=next(n for n in stage.body if isinstance(n,ast.For));i=stage.body.index(loop);eof=stage.body[i+1]
assert isinstance(eof,ast.Assert) and 'stream.read(1)' in ast.unparse(eof.test)
unit=ast.Module(body=[loop,eof],type_ignores=[]);program=compile(unit,'<unchanged-original-stage-file-loop>','exec')
count=0
def run(files,wire):
 with tempfile.TemporaryDirectory(prefix='rbf-synthetic-stage-only-') as d:
  root=Path(d)
  def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
  ns=dict(manifest={'files':files},stream=io.BytesIO(wire),root=root,PurePosixPath=PurePosixPath,hashlib=hashlib,sha=sha)
  exec(program,ns)
def reject(files,wire):
 global count
 try:run(files,wire)
 except (AssertionError,OSError,ValueError):count+=1
 else:raise AssertionError('invalid receiver input accepted')
raw=b'bounded synthetic source';files=[dict(name='runtime/file'+str(i),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()) for i in range(19)];wire=raw*19
run(files,wire);count+=1
for field,value in [('sha256','0'*64),('name','/absolute'),('name','../escape'),('name','runtime\\escape'),('bytes',-1),('bytes',True)]:
 bad=copy.deepcopy(files);bad[0][field]=value;reject(bad,wire)
reject(files,wire[:-1]);reject(files,wire+b'extra')
bad=copy.deepcopy(files);bad[1]['name']=bad[0]['name'];reject(bad,wire)
assert count==10
result=dict(candidate_bytes=len(new.encode()),candidate_SHA256=hashlib.sha256(new.encode()).hexdigest(),original_controller_SHA256=hashlib.sha256(old.encode()).hexdigest(),remote_receiver_byte_identical=True,three_explicit_source_edits_only=True,original_resource_authorization_manifest_image_and_oracle_gates_unchanged=True,original_remote_stage_file_loop_AST_preserved=True,synthetic_receiver_controls_passed=count,original_once_markers_not_removed=True,new_attempt_root_and_local_marker_required=True,duplicate_484402636_byte_precheck_stream_removed=True,actual_0025_source_payload_read=False,actual_stage_or_numeric_execution=False,authorization_received=False,timeout_root_cause_proven=False)
print(json.dumps(result))
'''
if __name__=='__main__':
    payload={'old':(P.parent/'teacher1337-series17-remote-SHA-candidates-20261031/sequence0025/control_first0025_once.py').read_text(),'new':(P/'control_first0025_single_pass_once.py').read_text()}
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=90)
    with (P/'source-and-receiver-controls-on112.json').open('x') as f:json.dump({'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
    assert r.returncode==0,r.stderr
    print(r.stdout)
