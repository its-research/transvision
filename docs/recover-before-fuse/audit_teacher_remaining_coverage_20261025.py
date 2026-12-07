"""Read-only frozen schedule versus registered sealed sequence coverage."""
from pathlib import Path
import collections,contextlib,datetime,hashlib,io,json,re,tarfile
B=Path('/Volumes/Data/test/recover-before-fuse');P=B/'teacher3407-hotpath-gpu4-7-20261023/report-name-fix/reuse-report-fix'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
 from clearml import Task
 t=Task.get_task(task_id='832a23d19dec4ddab3aa07963e5f6b27');t.reload();plan=json.loads(t.get_parameters()['General/plan'])
source=P/'teacher3407_hotpath_handover.py';assert sha(source)==hashlib.sha256(t.data.script.diff.encode()).hexdigest()
assert plan['seed']==3407 and plan['world_size']==4
archive=P.parent/'preservation-readback/metadata.tar.gz'
with tarfile.open(archive) as tar:raw=tar.extractfile('events.json').read()
assert len(raw)==plan['events']['bytes'] and hashlib.sha256(raw).hexdigest()==plan['events']['sha256'];ev=json.loads(raw);seqs=sorted(ev['origin_us_by_sequence']);counts=collections.Counter(x['sequence_id'] for x in ev['events']);assert len(seqs)==46 and sum(counts.values())==7445
release=P/'handover-release-revalidated.json';old=json.loads(release.read_text());reused={x['sequence_id'] for x in old['sequences']};assert len(reused)==11
registered={}
for key in t.artifacts:
 m=re.fullmatch(r'replay-rank([0-3])-sequence([0-9]{4})',key)
 if m:
  rank=int(m[1]);sid=m[2];assert sid in seqs and seqs.index(sid)%4==rank and sid not in registered;registered[sid]={'rank':rank,'artifact':key,'bytes':t.artifacts[key].size,'sha256':t.artifacts[key].hash}
assert not set(registered)&reused
statep=P/'sealed-sequence-readback/collection-state.json';state=json.loads(statep.read_text());verified={r['sequence'] for r in state['sequences'] if r['full_member_readback'] and r['exact_serialization']};sealed=reused|set(registered);assert verified<=sealed
ranks=[]
for rank in range(4):
 assigned=seqs[rank::4];pending=[s for s in assigned if s not in sealed]
 ranks.append({'rank':rank,'assigned_sequences':assigned,'sealed_sequences':[s for s in assigned if s in sealed],'verified_sequences':[s for s in assigned if s in verified],'unsealed_sequences':[{'sequence':s,'expected_events':counts[s]} for s in pending],'unsealed_events':sum(counts[s] for s in pending),'first_unsealed_in_frozen_order':pending[0] if pending else None,'first_unsealed_is_not_direct_live_sequence_observation':True})
report={'at':datetime.datetime.now().astimezone().isoformat(),'task':t.id,'status':str(t.status),'last_update':str(t.data.last_update),'worker':t.data.last_worker,'source_pin':{'path':str(source),'sha256':sha(source)},'events_json_sha256':plan['events']['sha256'],'release_pin':{'path':str(release),'sha256':sha(release)},'verified_state_pin':{'path':str(statep),'sha256':sha(statep)},'total_sequences':46,'total_events':7445,'sealed_sequences':len(sealed),'verified_sequences':len(verified),'unsealed_sequences':46-len(sealed),'sealed_event_coverage':sum(counts[s] for s in sealed),'unsealed_event_coverage':sum(counts[s] for s in seqs if s not in sealed),'registered_not_yet_readback_verified':sorted(sealed-verified),'ranks':ranks,'scope':{'current_events_inside_unsealed_sequences_not_included_in_sealed_count':True,'production_log_total_alone_not_used_to_assign_sequence':True,'reliable_global_ETA_available':False,'full_teacher_target_numeric_accepted':False,'priority_training_admitted':False,'teacher_modified':False}}
assert report['sealed_event_coverage']+report['unsealed_event_coverage']==7445
out=P/'sealed-sequence-readback'/('remaining-coverage-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')+'.json');out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'report':str(out),'sha256':sha(out),'sealed':len(sealed),'verified':len(verified),'sealed_events':report['sealed_event_coverage'],'unsealed_events':report['unsealed_event_coverage'],'ranks':[{k:r[k] for k in ['rank','unsealed_sequences','unsealed_events','first_unsealed_in_frozen_order']} for r in ranks]}))
