"""SDK metadata and opaque evidence transport only onMac."""
from pathlib import Path
import json,subprocess,shlex,argparse,datetime
from clearml.backend_api.session import Session
D=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import json,sys,hashlib,subprocess,datetime
p=json.load(sys.stdin);stage=p['stage'];assert stage in ['dispatch','collect'];R=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');P=R/'ubuntu26-source-bundle-preparation-20261102'
assert hashlib.sha256((P/'dispatch_collect_complete_source_disk_once.py').read_bytes()).hexdigest()=='f44681fa40c1f7da7aebf87d2f4df287713acb9376a75954cf3c0740c76ef28f'
assert hashlib.sha256((P/'ubuntu26_complete_source_disk_admission_once.py').read_bytes()).hexdigest()=='c019d283b9106e0918f61c5f5b6064b3ffd88298b6911a137e7d382f02fd8b3a'
auth=P/'complete-source-disk-admission-authorization.json'
if stage=='dispatch':
 with auth.open('x') as f:json.dump(dict(approved=True,maximum_attempts=1,automatic_retry=False,source_sha256='c019d283b9106e0918f61c5f5b6064b3ffd88298b6911a137e7d382f02fd8b3a',API='http://10.100.35.118:8008',FILES='http://10.100.34.118:8081',direct_user_reply='按当前聊天对完整来源及磁盘准入的具体授权执行'),f,indent=2)
O=P/('complete-source-disk-admission-SDK-'+stage);O.mkdir(exist_ok=False);(O/'tmp').mkdir();(O/'cache').mkdir()
bootstrap=r"""
import os,json,sys,runpy
p=json.load(sys.stdin);os.environ.update(CLEARML_AUTH_TOKEN=p['token'],CLEARML_API_HOST='http://10.100.35.118:8008',CLEARML_FILES_HOST='http://10.100.34.118:8081',CLEARML_CACHE_DIR='/control/cache',TMPDIR='/control/tmp')
sys.argv=['/candidate/dispatch_collect_complete_source_disk_once.py','--stage',p['stage']];runpy.run_path(sys.argv[0],run_name='__main__')
"""
cmd=['docker','run','-i','--name','rbf-complete-source-disk-admission-SDK-'+stage+'-20261102','--mount','type=bind,src='+str(R/'namespace')+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(P)+',dst=/candidate','--mount','type=bind,src='+str(O)+',dst=/control','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',bootstrap]
r=subprocess.run(cmd,input=json.dumps(p),capture_output=True,text=True);(O/'stdout.log').write_text(r.stdout);(O/'stderr.log').write_text(r.stderr)
out=dict(at=datetime.datetime.now().astimezone().isoformat(),stage=stage,exit=r.returncode,stdout=r.stdout,stderr=r.stderr,automatic_retry=False,credentials_saved=False)
(O/'execution.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['dispatch','collect'],required=True);a=ap.parse_args();marker=D/('complete-source-disk-admission-'+a.stage+'-local-request.json');assert not marker.exists()
 with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),stage=a.stage,automatic_retry=False),f)
 token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1]
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(dict(stage=a.stage,token=token)),capture_output=True,text=True)
 assert r.returncode==0,r.stderr
 out=json.loads(r.stdout);(D/('complete-source-disk-admission-'+a.stage+'-execution.json')).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));assert out['exit']==0
if __name__=='__main__':main()
