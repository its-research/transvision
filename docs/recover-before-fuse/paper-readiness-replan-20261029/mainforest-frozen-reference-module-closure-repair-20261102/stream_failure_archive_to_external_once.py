"""Mac byte transport only. Both complete SHA passes and tar inspection run112."""
from pathlib import Path
import json,base64,subprocess,shlex,argparse,datetime,shutil,os
from clearml import Task
from clearml.backend_api.session import Session
H=Path(__file__).absolute().parent
OUT=Path('/Volumes/Data/test/recover-before-fuse/mainforest2027-6291e528-full-failure-archive-readback-20261102');SIZE=35727575040;SHA='15f649531899bb0419e3f2b1a457aeef6becde71d3d2f2baa15e48f381717482'
REMOTE='/home/lbin/rbf-mainforest-reference-alias-bootstrap-preparation-20261102/archive_stream_worker.py'
def validate_proof(proof,grant):
 assert proof['saved_archive_bytes']==SIZE and proof['saved_archive_sha256']==SHA
 assert proof['all_member_SHA_verified'] is True and len(proof['members'])==234
 assert len({row['name'] for row in proof['members']})==234
 assert proof['source_HTTP_full_SHA_verified'] is True
 assert proof['source_task']=='6291e52825e245a08c9a113fd80d1707'
 assert proof['registered_index_sha256']=='6e673e34ce6286aefa17fb4d77f31acd3d85663bc4017b819362b4ffa5dd40ec'
 assert proof['entry_SHA256']==grant['entry_SHA256']
 assert proof['archive_payload_saved_on112'] is False and proof['Mac_computation'] is False
 assert proof['scientific_acceptance'] is False
def main():
 p=argparse.ArgumentParser();p.add_argument('--authorization',type=Path,required=True);args=p.parse_args();g=json.loads(args.authorization.read_bytes());assert g['approved'] is True and g['scope']=='mainforest6291_failure_archive_full_stream_readback_once' and g['destination']==str(OUT)
 assert not OUT.exists() and shutil.disk_usage(OUT.parent).free>SIZE+5*1024**3
 # Before the first HTTP GET, the remote worker revalidates the full exact grant.
 source=(H/'archive_stream_worker.py').read_bytes();code='import sys,hashlib;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())';r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=source,capture_output=True);assert r.returncode==0 and r.stdout.decode().strip()==g['entry_SHA256']
 code='from pathlib import Path;import hashlib;print(hashlib.sha256(Path('+repr(REMOTE)+').read_bytes()).hexdigest())';r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],capture_output=True);assert r.returncode==0 and r.stdout.decode().strip()==g['entry_SHA256']
 t=Task.get_task(task_id='6291e52825e245a08c9a113fd80d1707');t.reload();a=t.artifacts['attempt-preservation'];assert str(t.status)=='failed' and a.size==SIZE and a.hash==SHA
 OUT.mkdir();state=dict(started=datetime.datetime.now().astimezone().isoformat(),stage='source_forward_started',bytes_expected=SIZE,source_task=t.id,automatic_retry=False)
 def save():q=OUT/'state.json.tmp';q.write_text(json.dumps(state,indent=2)+'\n');q.replace(OUT/'state.json')
 save();grant64=base64.b64encode(json.dumps(g).encode()).decode();cmd=['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B '+shlex.quote(REMOTE)+' forward '+shlex.quote(grant64)];partial=OUT/'attempt-preservation.tar.part'
 payload=dict(url=a.url,source_task=t.id,status=str(t.status),script=base64.b64encode(t.data.script.diff.encode()).decode(),headers=Session().add_auth_headers({'Accept-Encoding':'identity'}))
 with partial.open('xb') as output:
  r=subprocess.run(cmd,input=json.dumps(payload).encode(),stdout=output,stderr=subprocess.PIPE);output.flush();os.fsync(output.fileno())
 (OUT/'forward-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr.decode()),indent=2)+'\n');assert r.returncode==0,r.stderr.decode();assert partial.stat().st_size==SIZE
 t.reload();a=t.artifacts['attempt-preservation'];assert str(t.status)=='failed' and a.size==SIZE and a.hash==SHA
 state.update(stage='saved_archive_full_SHA_and_members_started',forward_finished=datetime.datetime.now().astimezone().isoformat());save();before=partial.stat();cmd[-1]='python3 -B '+shlex.quote(REMOTE)+' verify_saved '+shlex.quote(grant64)
 with partial.open('rb') as stream:r=subprocess.run(cmd,stdin=stream,capture_output=True)
 (OUT/'verify-saved-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr.decode()),indent=2)+'\n');assert r.returncode==0,r.stderr.decode();after=partial.stat()
 assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 proof=json.loads(r.stdout);validate_proof(proof,g)
 (OUT/'full-failure-archive-readback.json').write_bytes(r.stdout);partial.rename(OUT/'attempt-preservation.tar');state.update(stage='complete_source_and_saved_archive_all234_member_SHA_passed',finished=datetime.datetime.now().astimezone().isoformat(),full_archive_SHA_verified=True,source_or_failed_results_deleted=False);save();print(json.dumps(state))
if __name__=='__main__':main()
