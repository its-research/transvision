"""Full terminal readback of the one0047 attempt; never runs numerical code."""
from pathlib import Path
import argparse,datetime,json,hashlib,base64,subprocess,shlex
P=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
REMOTE=r"""
from pathlib import Path
import json,hashlib,base64,subprocess
root=Path('/home/lbin/rbf-teacher1337-sequence0047-original-prepared-20261027T2320');term=root/'numeric-supervisor-terminal.json'
a=json.loads(subprocess.check_output(['docker','inspect','rbf-teacher1337-seq0047-original-numeric-20261027'],text=True))[0]
if not term.exists():
 print(json.dumps({'terminal':False,'container_state':a['State'],'task_modified':False}));raise SystemExit(0)
files={}
for f in list(root.glob('*.json'))+list(root.glob('*.py'))+list(root.glob('numeric-*.log'))+list((root/'output/verification').rglob('*')):
 if not f.is_file():continue
 assert not f.is_symlink()
 raw=f.read_bytes();st=f.stat();assert len(raw)==st.st_size
 files[str(f.relative_to(root))]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
print(json.dumps({'terminal':True,'container_state':a['State'],'files':files,'source_deleted':False}))
"""
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.absolute()
 assert out.is_relative_to(BASE) and not any(f.is_symlink() for f in (out,*out.parents)) and not out.exists()
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True)
 assert r.returncode==0,'observation/transport failed; do not rerun the numeric attempt'
 data=json.loads(r.stdout)
 if not data['terminal']:print(json.dumps(data));return
 out.mkdir();pins={}
 for name,row in data['files'].items():
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  raw=base64.b64decode(row['base64'],validate=True);assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
  f=out/rel;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw);assert sha(f)==row['sha256'];pins[name]={'bytes':row['bytes'],'sha256':row['sha256']}
 (out/'complete-output-file-SHA-readback.json').write_text(json.dumps(pins,indent=2)+'\n')
 terminal=json.loads((out/'numeric-supervisor-terminal.json').read_text());status=data['container_state']
 if terminal['observed_container_exit_code']!=0:
  (out/'failed-attempt-retained.json').write_text(json.dumps({'terminal':terminal,'container_state':status,'all_downloaded_SHA_passed':True,'automatic_retry':False},indent=2)+'\n');raise RuntimeError('Numeric failure retained; no automatic retry')
 assert status['Status']=='exited' and status['ExitCode']==0
 contract=json.loads((P/'sequence0047-original-numeric-contract.json').read_text());assert sha(out/'sequence0047-original-numeric-contract.json')==sha(P/'sequence0047-original-numeric-contract.json')
 assert sha(out/'run_sequence0047_frozen_numeric.py')==contract['runner']['sha256']
 v=out/'output/verification';end=json.loads((v/'terminal.json').read_text());numeric=json.loads((v/'sequence-numeric-result.json').read_text());storage=json.loads((v/'independent-storage.json').read_text())
 assert end['status']=='completed' and end['sequence_numeric_passed'] and end['verified_scratch_released']
 assert end['contract_sha256']==sha(P/'sequence0047-original-numeric-contract.json')
 assert sha(v/'sequence-numeric-result.json')==end['numeric_result_sha256'] and sha(v/'independent-storage.json')==end['independent_storage_sha256']
 assert numeric['unchanged_six_oracles_complete'] is True and numeric['numeric']['targets']['events']==139
 assert numeric['numeric']['runtime_raw_cache203_context']['complete_original_sequence'] is True
 assert numeric['numeric']['action']['capacity_undecided_counted_as_optimal'] is False
 assert storage['all_raw_witness_SHA_pass'] is True and storage['witnesses']==16331 and storage['typed_tables']==394
 assert numeric['original_database_sha256']=='81ca8de54da01b9b00595fe4f6926648fb7abf6e74ad0d078c2989c48fdaf724'
 assert numeric['compact_database_sha256']=='2ab56df42dbfccc8ff576bfe866e899524d6e143615180389fc31031ffcad6aa'
 for rowname,pin in pins.items():assert sha(out/rowname)==pin['sha256']
 receipt={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0047','seed':1337,'events':139,'source_task':'da292c8e4a084b689f8b1daedbc42cbd','original_six_numeric_oracles_passed':True,'all_outputs_full_SHA_readback':True,'actual_supervisor_container_exit_code':0,'SSH_observed_exit_code':r.returncode,'physical_compact_identity_not_original_database_bytes':True,'ATOL_RTOL':[1e-8,1e-8],'contract_sha256':sha(P/'sequence0047-original-numeric-contract.json'),'source_aware_full46_join_still_required':True,'factor_reference_export_and_parity_not_accepted_by_this_receipt':True,'full46_accepted':False,'full_A_K_complete':False,'teacher3407_modified':False,'source_deleted':False,'automatic_retry':False}
 (out/'sequence0047-terminal-independent-readback.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
