"""One separately authorized retry of namespace preflight; not cohort execution."""
from pathlib import Path
import argparse,json,subprocess,shlex,datetime
D=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import sys,json,hashlib,subprocess,datetime,shutil
p=json.load(sys.stdin);a=p['authorization'];assert a['kind']=='explicit_teacher3407_namespace_mount_anchor_preflight_retry_once' and a['approved'] is True and a['human_reply'] and a['source_inventory_sha256']=='891f8ce5427f87f60f43ae507bbbc1a4ff194fff0d66e224e41737da3c33bb5b'
root=Path('/home/lbin/rbf-teacher3407-final-sixscope-namespace-20261101');assert json.loads((root/'exit.json').read_bytes())['exit']==125;raw=(root/'source-inventory.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==a['source_inventory_sha256'];inventory=json.loads(raw)
for rel,r in inventory.items():
 q=root/'namespace'/rel;assert q.is_file() and not q.is_symlink() and q.stat().st_size==r['bytes'];assert hashlib.sha256(q.read_bytes()).hexdigest()==r['sha256']
assert shutil.disk_usage(root).free>2*1024**3
marker=root/'mount-anchor-repair-once-request.json';assert not marker.exists();anchor=root/'namespace/namespace-qualification-output'
if anchor.exists():assert anchor.is_dir() and not anchor.is_symlink() and not list(anchor.iterdir())
else:anchor.mkdir()
output=root/'mount-anchor-repair-output';output.mkdir();old=root/'qualification/out';command=json.loads((root/'preflight-start.json').read_bytes())['args'];assert command[command.index('--name')+1].startswith('rbf-final-sixscope-namespace-preflight-');command[command.index('--name')+1]='rbf-final-sixscope-mount-anchor-repair-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')
old_mount='type=bind,src='+str(old)+',dst=/Volumes/Data/test/recover-before-fuse/namespace-qualification-output';new_mount='type=bind,src='+str(output)+',dst=/Volumes/Data/test/recover-before-fuse/namespace-qualification-output';assert command.count(old_mount)==1;command[command.index(old_mount)]=new_mount
with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),authorization=a,command=command,source_files_modified=False,automatic_retry=False),f,indent=2)
r=subprocess.run(command,capture_output=True,text=True);(root/'mount-anchor-repair.stdout.log').write_text(r.stdout);(root/'mount-anchor-repair.stderr.log').write_text(r.stderr)
for rel,r0 in inventory.items():assert hashlib.sha256((root/'namespace'/rel).read_bytes()).hexdigest()==r0['sha256']
result=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,only_empty_mount_anchor_and_new_attempt_output_added=True,all731_frozen_source_SHA_unchanged_before_after=True,source_families_zero_report_preflight_passed=r.returncode==0,full46_target_or_five_scope_join_executed=False,numeric_or_model_execution=False,full_teacher_qualified=False)
(root/'mount-anchor-repair-result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));raise SystemExit(r.returncode)
'''
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);args=ap.parse_args();a=json.loads(args.authorization.read_text());assert a['approved'] is True and a['kind']=='explicit_teacher3407_namespace_mount_anchor_preflight_retry_once';marker=D/'mount-anchor-repair-local-once-request.json';assert not marker.exists()
 with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),authorization=str(args.authorization),automatic_retry=False),f,indent=2)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(dict(authorization=a)),capture_output=True,text=True,timeout=120)
 with (D/'mount-anchor-repair-remote-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
 assert r.returncode==0,r.stderr;print(r.stdout)
