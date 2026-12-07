"""Prepare original0077 with exact known0084 concurrency identity admission.

No Linux deployment, numeric execution, stop, restart, retry or tolerance change.
"""
from pathlib import Path
import ast,hashlib,importlib.util,json,datetime
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
OUT=B/'teacher1337-rank4-sequence0077-source-four-lane-readback-20261028T0320'
SOURCE=P/'rank4-sequence0077-original-source-preparation'
LOCAL=P/'sequence0077-original-raw-numeric-preparation'
SOURCE_FRAMEWORK_SHA='ad56192a212ad1dd6646c67a2ac04732e5c77d9d708aac3003ef333018d765e9'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def main():
 selected_output=OUT
 terminal=SOURCE/'complete-rank4-sequence0077-source-readback-observed-exit.json'
 receipt=selected_output/'sequence0077-original-source-terminal-readback.json'
 if not receipt.exists() or not terminal.exists():
  return {'complete_source_readback':False,'numeric_started':False,'build_started':False,'source_job_untouched':True}
 assert json.loads(terminal.read_bytes())['observed_collector_exit_code']==0
 proof=json.loads(receipt.read_bytes());assert proof['rank']==4 and proof['sequence']=='0077'
 assert proof['complete_original_archive_stream_SHA_passed'] and proof['actual_SSH_transfer_exit_code']==0
 inventory=P.parent/'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-4.json'
 assert sha(inventory)=='8a19cc2b4f2f284f994c043eda10906d4dc65ab968959c46575bc75876a1808a'
 inv=json.loads(inventory.read_bytes());assert inv['archive_bytes']==proof['registered_archive_bytes_before_and_after'] and inv['archive_sha256']==proof['registered_archive_SHA_before_and_after']
 pins={Path(r['name']).name:r for r in inv['files'] if r['name'].startswith('rank-4/0077/')}
 rows=proof['all7_selected_files_external_full_SHA_readback'];assert len(rows)==len(pins)==7
 found={}
 for row in rows:
  f=Path(row['path']);name=f.name
  assert f.is_relative_to(selected_output) and not any(q.is_symlink() for q in (f,*f.parents))
  assert name not in found and row['archive_member']==pins[name]['name']
  assert f.stat().st_size==row['bytes']==pins[name]['bytes'] and sha(f)==row['sha256']==pins[name]['sha256'];found[name]=f
 plan=json.loads(found['plan.json'].read_bytes());r=json.loads(found['receipt.json'].read_bytes())
 assert plan['expected_sequences']==r['completed_sequences']==['0077']
 events=plan['expected_events'];assert type(events) is int and events>0 and r['completed_events']==events
 assert plan['fixture'] is r['fixture'] is False and r['status']=='software_replay_completed'
 assert plan['configuration']['allocation']=='teacher' and plan['protocol']['dataset']=='spd' and plan['protocol']['split']=='train'
 assert r['databases']=={'0077':{'path':'sequence-0.sqlite','sha256':pins['sequence-0.sqlite']['sha256']}}
 original=P/'sequence0078-original-raw-numeric-preparation/run_sequence0078_original_raw_numeric.py'
 assert sha(original)=='6bfdc089985af5f758ecd7a8a1d63dab7b0a6ba14507dba88173ceaa83184188'
 old=original.read_text();edits=[('0078','0077'),("proof['rank'] == 5","proof['rank'] == 4"),('rank-5/','rank-4/'),('50298166260','67082228644'),('8802e2cdd64f6f990c45160379511b155c60f41eb59760669b6ee2c53c9f5a4b','85fd64d0463f114632ef6b72c934610e9cb23c2fbe2e0fcbe3ad515d91b254be'),('== 40','== '+str(events))]
 text=old
 for a,b in edits:assert a in text;text=text.replace(a,b)
 inverse=text
 for a,b in reversed(edits):inverse=inverse.replace(b,a)
 assert inverse==old,'only source identifiers and original full event count may change'
 ast.parse(text);assert not LOCAL.exists();LOCAL.mkdir();entry=LOCAL/'run_sequence0077_original_raw_numeric.py';entry.write_text(text)
 framework=P/'original_raw_teacher_first_attempts.py';assert sha(framework)==SOURCE_FRAMEWORK_SHA
 original_framework=framework.read_text();parsed=ast.parse(original_framework);node=next(n for n in parsed.body if isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id=='CASES' for z in n.targets))
 cases="CASES = {'0077': {'rank':4, 'events':"+str(events)+", 'readback_stamp':'0320', 'source_stamp':'0320', 'source_control_folder':P/'rank4-sequence0077-original-source-preparation', 'job_stamp':'0435', 'inventory_sha':'8a19cc2b4f2f284f994c043eda10906d4dc65ab968959c46575bc75876a1808a', 'entry_sha':"+repr(sha(entry))+"}}\n"
 lines=original_framework.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[cases];new=''.join(lines);assert new.count("('0078','0087')")==2;new=new.replace("('0078','0087')","('0077',)")
 source_line=next(line for line in new.splitlines() if line.strip().startswith("c['source_output'] = BASE /"))
 new=new.replace(source_line,"    c['source_output'] = Path("+repr(str(selected_output))+")")
 terminal_line=next(line for line in new.splitlines() if line.strip().startswith("terminal = c['source_control_folder'] /"))
 new=new.replace(terminal_line,"    terminal = Path("+repr(str(terminal))+")")
 assert new.count("allowed={'rbf-teacher1337-seq0079-original-numeric-20261027','rbf-teacher1337-seq0032-original-numeric-20261027','rbf-teacher1337-seq0047-original-numeric-20261027','rbf-teacher1337-seq0060-original-numeric-20261028','rbf-teacher1337-seq0078-original-raw-numeric-20261028','rbf-teacher1337-seq0087-original-raw-numeric-20261028'}\nassert active<=allowed,'unknown active containers; preserve and reassess'")==1
 new=new.replace("allowed={'rbf-teacher1337-seq0079-original-numeric-20261027','rbf-teacher1337-seq0032-original-numeric-20261027','rbf-teacher1337-seq0047-original-numeric-20261027','rbf-teacher1337-seq0060-original-numeric-20261028','rbf-teacher1337-seq0078-original-raw-numeric-20261028','rbf-teacher1337-seq0087-original-raw-numeric-20261028'}\nassert active<=allowed,'unknown active containers; preserve and reassess'","allowed={'rbf-teacher1337-seq0079-original-numeric-20261027','rbf-teacher1337-seq0032-original-numeric-20261027','rbf-teacher1337-seq0047-original-numeric-20261027','rbf-teacher1337-seq0060-original-numeric-20261028','rbf-teacher1337-seq0078-original-raw-numeric-20261028','rbf-teacher1337-seq0087-original-raw-numeric-20261028'}\nknown0084='rbf-teacher1337-seq0084-original-raw-numeric-20261028'\nallowed.add(known0084)\nassert active<=allowed,'unknown active containers; preserve and reassess'\nif known0084 in active:\n existing=json.loads(subprocess.check_output(['docker','inspect',known0084],text=True))[0]\n assert existing['State']['Running'] is True,'known0084 must still be running'\n assert existing['Config']['Image']==p['image'],'known0084 image changed'\n assert existing['Config']['Entrypoint']==['/usr/bin/python3.12']\n assert existing['Config']['Cmd']==['-B', '/job/run_sequence0084_original_raw_numeric.py', '--contract', '/job/sequence0084-original-raw-numeric-contract.json', '--contract-sha256', '38bb5963dcc680cada9fd12f3abb202d43f9d78785a231c85754c6760d42b708', '--output', '/output/verification'],'known0084 frozen contract command changed'\n assert existing['Config']['User']=='1000:1000' and existing['Config']['WorkingDir']=='/output'\n assert existing['HostConfig']['ReadonlyRootfs'] is True")
 ast.parse(new);controller=P/'original_raw_teacher_sequence0077_first_attempt.py';assert not controller.exists();controller.write_text(new)
 spec=importlib.util.spec_from_file_location('only_original0077_source_bound_preparation',controller);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);c=m.config('0077');gate=m.source_gate(c);assert gate['complete_source_readback'];result=m.build(c)
 save(LOCAL/'preparation-source-parity.json',{'at':datetime.datetime.now().astimezone().isoformat(),'events_from_original_SHA_bound_plan_and_receipt':events,'original_runner_sha256':sha(original),'prepared_runner_sha256':sha(entry),'inverse_source_identifier_and_event_count_replacement_byte_exact':True,'original_frozen_six_numerical_oracles_changed':False,'source_bound_controller_sha256':sha(controller),'source_output_used':str(selected_output),'source_collector_actual_exit_proof':str(terminal),'source_receipt_sha256':sha(receipt),'numeric_started':False,'Linux_input_preflight_still_required':True,'automatic_retry':False})
 return result
if __name__=='__main__':print(json.dumps(main()))
