"""Mac byte transport only. Requires exact manifest-bound one-shot authority."""
from pathlib import Path
import argparse,json,subprocess,shlex,datetime
D=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
Q=D.parents[1]/'V2V-fresh-state-query-cache-candidate-20261027'

def manifest():
 proof=Q/'full-unit0-control-terminal-readback.json'
 rows=json.loads(proof.read_bytes())['all_files_full_SHA_readback']
 files=[r for r in rows if r['sha256']!='439eb4dc5e38dded28512bc986d9633e9c58274af625a6889315d0e0f4b27dc4']
 files.append(dict(path=str(proof),bytes=proof.stat().st_size,sha256='a5de6c5a062f2692ea17642107add9bdfa9678e48496436bab5087a8de9d57a7'))
 archive=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/nominal-path-fix/collected-20261026T102258/complete-unit-archive.tar.gz'
 return dict(request_id='V2V_unit6_Linux_historical_qualification_source_stage_once',files=files,archive=dict(path=str(archive),bytes=285917529,sha256='94d2f042d2550814136522e983a74861380b2de81f9522d0fe980f558713a2f4'),database=dict(member='complete-unit-0000/replay/sequence-0.sqlite',bytes=1667805184,sha256='439eb4dc5e38dded28512bc986d9633e9c58274af625a6889315d0e0f4b27dc4'),numeric_or_model_execution=False,original_source_deleted=False)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);ap.add_argument('--execute-authorized-once',action='store_true',required=True);a=ap.parse_args()
 m=manifest()
 for row in m['files']+[m['archive']]:assert Path(row['path']).stat().st_size==row['bytes']
 grant=a.authorization.read_bytes()
 root='/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/historical-transfer-source'
 # Both scripts must have been software-qualified and staged on112 before this entry is used.
 pre='import sys;sys.path.insert(0,'+repr(root)+');from stage_historical_sources_remote import resource_gate;resource_gate();print("resource_gate_passed")'
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(pre)],capture_output=True,text=True,timeout=30)
 assert r.returncode==0,r.stderr
 with (D/'historical-source-transfer-local-once.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),Mac_SHA_or_numeric_computation=False,automatic_retry=False),f)
 with (D/'historical-source-transfer.stdout.log').open('xb') as out,(D/'historical-source-transfer.stderr.log').open('xb') as err:
  proc=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 '+shlex.quote(root+'/stage_historical_sources_remote.py')],stdin=subprocess.PIPE,stdout=out,stderr=err)
  try:
   proc.stdin.write((json.dumps(dict(manifest=m,authorization_hex=grant.hex(),authorization_sha256=a.authorization_sha256))+'\n').encode())
   for row in m['files']+[m['archive']]:
    with Path(row['path']).open('rb') as body:
     while True:
      block=body.read(1024**2)
      if not block:break
      proc.stdin.write(block)
   proc.stdin.close()
  except BaseException:
   proc.stdin.close();proc.wait();raise
  status=proc.wait()
 with (D/'historical-source-transfer-terminal.json').open('x') as f:json.dump(dict(exit=status,Mac_computation=False,automatic_retry=False),f)
 assert status==0

if __name__=='__main__':main()
