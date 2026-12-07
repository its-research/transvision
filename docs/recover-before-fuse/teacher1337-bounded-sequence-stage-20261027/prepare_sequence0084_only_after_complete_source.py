"""Prepare original0084 once, only after whole archive and external all7 readback.

No Linux deployment, numeric execution, stop, restart, retry or tolerance change.
"""
from pathlib import Path
import ast,hashlib,importlib.util,json,datetime
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
OUT=B/'teacher1337-rank2-sequence0084-source-readback-20261028T0225'
SOURCE=P/'rank2-sequence0084-original-source-preparation'
LOCAL=P/'sequence0084-original-raw-numeric-preparation'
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
 terminal=SOURCE/'complete-rank2-sequence0084-source-readback-observed-exit.json'
 alternate=SOURCE/'complete-rank2-sequence0084-source-compressed-readback-observed-exit.json'
 if alternate.exists() and json.loads(alternate.read_bytes())['observed_collector_exit_code']==0:
  selected_output=B/'teacher1337-rank2-sequence0084-source-readback-compressed-20261028T0248'
  terminal=alternate
 receipt=selected_output/'sequence0084-original-source-terminal-readback.json'
 if not receipt.exists() or not terminal.exists():
  return {'complete_source_readback':False,'numeric_started':False,'build_started':False,'source_job_untouched':True}
 assert json.loads(terminal.read_bytes())['observed_collector_exit_code']==0
 proof=json.loads(receipt.read_bytes());assert proof['rank']==2 and proof['sequence']=='0084'
 assert proof['complete_original_archive_stream_SHA_passed'] and proof['actual_SSH_transfer_exit_code']==0
 inventory=P.parent/'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-2.json'
 assert sha(inventory)=='af7f2a034410bc2682ba68c254547018256d9d3be2a6656b3d3401ed78ef659a'
 inv=json.loads(inventory.read_bytes());assert inv['archive_bytes']==proof['registered_archive_bytes_before_and_after'] and inv['archive_sha256']==proof['registered_archive_SHA_before_and_after']
 pins={Path(r['name']).name:r for r in inv['files'] if r['name'].startswith('rank-2/0084/')}
 rows=proof['all7_selected_files_external_full_SHA_readback'];assert len(rows)==len(pins)==7
 found={}
 for row in rows:
  f=Path(row['path']);name=f.name
  assert f.is_relative_to(selected_output) and not any(q.is_symlink() for q in (f,*f.parents))
  assert name not in found and row['archive_member']==pins[name]['name']
  assert f.stat().st_size==row['bytes']==pins[name]['bytes'] and sha(f)==row['sha256']==pins[name]['sha256'];found[name]=f
 plan=json.loads(found['plan.json'].read_bytes());r=json.loads(found['receipt.json'].read_bytes())
 assert plan['expected_sequences']==r['completed_sequences']==['0084']
 events=plan['expected_events'];assert type(events) is int and events>0 and r['completed_events']==events
 assert plan['fixture'] is r['fixture'] is False and r['status']=='software_replay_completed'
 assert plan['configuration']['allocation']=='teacher' and plan['protocol']['dataset']=='spd' and plan['protocol']['split']=='train'
 assert r['databases']=={'0084':{'path':'sequence-0.sqlite','sha256':pins['sequence-0.sqlite']['sha256']}}
 original=P/'sequence0078-original-raw-numeric-preparation/run_sequence0078_original_raw_numeric.py'
 assert sha(original)=='6bfdc089985af5f758ecd7a8a1d63dab7b0a6ba14507dba88173ceaa83184188'
 old=original.read_text();edits=[('0078','0084'),("proof['rank'] == 5","proof['rank'] == 2"),('rank-5/','rank-2/'),('50298166260','99845707167'),('8802e2cdd64f6f990c45160379511b155c60f41eb59760669b6ee2c53c9f5a4b','46e6606b26216a7629729c7b92ec096caca7fbeb4ee55d608e9e8c2d4768cf4e'),('== 40','== '+str(events))]
 text=old
 for a,b in edits:assert a in text;text=text.replace(a,b)
 inverse=text
 for a,b in reversed(edits):inverse=inverse.replace(b,a)
 assert inverse==old,'only source identifiers and original full event count may change'
 ast.parse(text);assert not LOCAL.exists();LOCAL.mkdir();entry=LOCAL/'run_sequence0084_original_raw_numeric.py';entry.write_text(text)
 framework=P/'original_raw_teacher_first_attempts.py';assert sha(framework)==SOURCE_FRAMEWORK_SHA
 original_framework=framework.read_text();parsed=ast.parse(original_framework);node=next(n for n in parsed.body if isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id=='CASES' for z in n.targets))
 cases="CASES = {'0084': {'rank':2, 'events':"+str(events)+", 'readback_stamp':'0225', 'source_stamp':'0225', 'source_control_folder':P/'rank2-sequence0084-original-source-preparation', 'job_stamp':'0245', 'inventory_sha':'af7f2a034410bc2682ba68c254547018256d9d3be2a6656b3d3401ed78ef659a', 'entry_sha':"+repr(sha(entry))+"}}\n"
 lines=original_framework.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[cases];new=''.join(lines);assert new.count("('0078','0087')")==2;new=new.replace("('0078','0087')","('0084',)")
 source_line=next(line for line in new.splitlines() if line.strip().startswith("c['source_output'] = BASE /"))
 new=new.replace(source_line,"    c['source_output'] = Path("+repr(str(selected_output))+")")
 terminal_line=next(line for line in new.splitlines() if line.strip().startswith("terminal = c['source_control_folder'] /"))
 new=new.replace(terminal_line,"    terminal = Path("+repr(str(terminal))+")")
 ast.parse(new);controller=P/'original_raw_teacher_sequence0084_first_attempt.py';assert not controller.exists();controller.write_text(new)
 spec=importlib.util.spec_from_file_location('only_original0084_source_bound_preparation',controller);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);c=m.config('0084');gate=m.source_gate(c);assert gate['complete_source_readback'];result=m.build(c)
 save(LOCAL/'preparation-source-parity.json',{'at':datetime.datetime.now().astimezone().isoformat(),'events_from_original_SHA_bound_plan_and_receipt':events,'original_runner_sha256':sha(original),'prepared_runner_sha256':sha(entry),'inverse_source_identifier_and_event_count_replacement_byte_exact':True,'original_frozen_six_numerical_oracles_changed':False,'source_bound_controller_sha256':sha(controller),'source_output_used':str(selected_output),'source_collector_actual_exit_proof':str(terminal),'source_receipt_sha256':sha(receipt),'numeric_started':False,'Linux_input_preflight_still_required':True,'automatic_retry':False})
 return result
if __name__=='__main__':print(json.dumps(main()))
