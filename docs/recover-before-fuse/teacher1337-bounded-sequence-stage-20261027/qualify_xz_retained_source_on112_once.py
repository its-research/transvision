"""One storage-only Linux qualification; no model, task mutation or retry."""
from pathlib import Path
import datetime,hashlib,json,shlex,subprocess,os
P=Path(__file__).resolve().parent
REMOTE = r"""
from pathlib import Path
import sys,types,json,hashlib,io,gzip,tarfile,time,shutil,os
p=json.load(sys.stdin);root=Path(p['root']);assert not root.exists()
for n,v in p['sources'].items():assert hashlib.sha256(v['text'].encode()).hexdigest()==v['sha256']
assert shutil.disk_usage(root.parent).free>8*1024**3+100*1024**2
root.mkdir();(root/'source-code-pins.json').write_text(json.dumps({n:v['sha256'] for n,v in p['sources'].items()},indent=2))
for name in ('strict_single_xz_range_reader','original','candidate'):
 m=types.ModuleType(name);sys.modules[name]=m;exec(compile(p['sources'][name]['text'],name+'.py','exec'),m.__dict__)
o=sys.modules['original'];m=sys.modules['candidate']
source=Path('/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225/selected0084/sequence-0.sqlite')
def ident():
 s=source.stat();return dict(inode=s.st_ino,device=s.st_dev,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
before=ident();assert before['size']==2364956672
raw=[]
with source.open('rb') as f:
 for offset in (0,591237120,1182478336,1773715456):f.seek(offset);raw.append(f.read(8*1024**2))
sample=b''.join(raw);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(sample)=='3c69244e187ffa539e061c07dde09dc039b570e6f37c80cdcbcf36d8fe95124a'
names=('audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json');sids=('0008','0030','0041','0057','0087','0094')
values={f'rank-3/{s}/{n}':(s+':'+n+'\n').encode() for s in sids for n in names};values['rank-3/0087/sequence-0.sqlite']=sample
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as t:
 for name in ['rank-3']+['rank-3/'+s for s in sids]:
  a=tarfile.TarInfo(name);a.type=tarfile.DIRTYPE;t.addfile(a)
 for name,raw in values.items():
  a=tarfile.TarInfo(name);a.size=len(raw);t.addfile(a,io.BytesIO(raw))
archive=gzip.compress(buf.getvalue(),mtime=0);inv={'archive_bytes':len(archive),'archive_sha256':sha(archive),'unpacked_file_bytes':sum(map(len,values.values())),'members':49,'files':[{'name':n,'bytes':len(v),'sha256':sha(v)} for n,v in values.items()]}
start=time.monotonic();a=o.stream_members(io.BytesIO(archive),inv,'0087',root/'original',8*1024**3);b=m.stream_members(io.BytesIO(archive),inv,'0087',root/'candidate',8*1024**3)
assert a['complete_archive_sha256']==b['complete_archive_sha256'] and a['all_original_file_members_SHA_passed']==b['all_original_file_members_SHA_passed']==42
for r in b['selected_members']:
 assert m.verify_retained(root/'candidate'/r['path'],r['bytes'],r['sha256'])==r['retained_encoding']
 assert o.digest(root/'original'/Path(r['name']).name)==r['sha256']
assert before==ident()
proof={'at':time.time(),'python':sys.version,'source_identity_before_after_equal':True,'sample_SHA':sha(sample),'all42_members_and_whole_archive_SHA_same':True,'selected7_decoded_original_bytes_identical':True,'raw_selected_bytes':a['selected_payload_bytes'],'compressed_retained_bytes':b['retained_encoded_bytes'],'wall_seconds':time.monotonic()-start,'root':str(root),'new_CPU_RAM_thread_affinity_limits_added':False,'numeric_oracles_called':False,'network_download_performed':False,'real_complete_sequence_not_admitted':True,'formal_same_resource_comparison':False,'source_not_deleted':True}
(root/'terminal-storage-only-qualification.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
"""
def main():
 files={'strict_single_xz_range_reader':P/'strict_single_xz_range_reader.py','original':P/'rank2-sequence0084-original-source-preparation/stream_original_archive_selected_sequence.py','candidate':P/'stream_original_archive_selected_sequence_xz_retention.py'}
 pins={'strict_single_xz_range_reader':'98b680e116d7aa76ecb08d514584bff12a478e7c3145f3c1720b11ee04ca586e','original':'e252d6b227e95aa528e2ccbfc01559471775f8346b4db90b5949efdfcb58dc12','candidate':'7378999bc35a06825dea1435e24800aac2e2e28b64b222ece93178a8ca2dd1b4'}
 sources={}
 for name,path in files.items():
  raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==pins[name];sources[name]={'text':raw.decode(),'sha256':pins[name]}
 claim=P/'qualify-xz-retained-source-on112-once.json'
 with claim.open('x') as f:json.dump({'at':datetime.datetime.now().astimezone().isoformat(),'PID':os.getpid(),'source_pins':pins,'scope':'32MiB real SQLite ranges; original versus candidate full49-member control archive; no numeric or retry'},f,indent=2)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps({'sources':sources,'root':'/home/lbin/rbf-teacher-original-source-xz-retention-control-20261028T0617'}),capture_output=True,text=True)
 out={'at':datetime.datetime.now().astimezone().isoformat(),'actual_SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'automatic_retry':False,'teacher_modified':False}
 if r.returncode==0:out['proof']=json.loads(r.stdout)
 with (P/'xz-retained-source-on112-actual-control-20261028.json').open('x') as f:json.dump(out,f,indent=2)
 print(json.dumps(out));assert r.returncode==0,'Preserve failure; no automatic retry'
if __name__=='__main__':main()
