"""Summarize already fetched read-only evidence. No network or experiment calls."""
from pathlib import Path
import copy,datetime as dt,hashlib,json,sys

root=Path(sys.argv[1]).resolve();prev=Path(sys.argv[2]).resolve();base=root.parent
tz=dt.timezone(dt.timedelta(hours=8))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=read(prev/'summary.json');live=read(root/'ClearML-live.json');local=read(root/'112-and-local-live.json');s=copy.deepcopy(old);at=dt.datetime.fromisoformat(live['checked_at'])
assert not live['errors'] and local['SSH_exit_code']==0 and local['data']['container_query_returncode']==0
s['checked_at']=at.isoformat();s['snapshot_errors']=live['errors'];s['112']=local;s['teacher1337']['current_source_pins']=read(root/'current-source-pins.json')
assert all(x['matched_record'] for x in s['teacher1337']['current_source_pins']['source_pins'])
t=live['tasks']['teacher3407_new'];prev_cpu={x['sequence']:x for x in old['teacher3407']['latest_numeric_CPU_samples']};teacher=s['teacher3407']
teacher.update(task=t['task'],status=t['status'],worker=t['last_worker'],started_UTC=t['started'],platform_elapsed_seconds=(at-dt.datetime.fromisoformat(t['started'])).total_seconds(),latest_numeric_CPU_samples=[],latest_internal_progress={})
for row in live['teacher_CPU']:
    seq=row['sequence'];r=row['latest'];p=prev_cpu.get(seq)
    teacher['latest_numeric_CPU_samples'].append(dict(sequence=seq,numeric_wall_seconds=r['wall_seconds'],CPU_seconds=r['CPU_seconds'],wall_delta_seconds=row['wall_delta_seconds'],CPU_delta_seconds=row['CPU_delta_seconds'],CPU_delta_since_previous_check=r['CPU_seconds']-p['CPU_seconds'] if p else None,numeric_wall_delta_since_previous_check=r['wall_seconds']-p['numeric_wall_seconds'] if p else None,child_log_bytes=r['log_bytes'],sample_reported_timestamp=dt.datetime.fromtimestamp(row['timestamp']/1000,tz).isoformat()))
for seq,x in live['teacher_internal'].items():
    r=x['record']['child_record']['progress'];p=old['teacher3407']['latest_internal_progress'].get(seq);stamp=dt.datetime.fromtimestamp(x['timestamp']/1000,tz)
    teacher['latest_internal_progress'][seq]=dict(stage=r['stage'],completed_events=r['completed_events'],total_events=r['total_events'],completed_events_delta_since_previous_check=r['completed_events']-p['completed_events'] if p else None,unchanged_since_previous_check=r['completed_events']==p['completed_events'] if p else False,reported_log_timestamp=stamp.isoformat(),approximate_log_age_seconds_with_worker_clock_caveat=(at-stamp).total_seconds(),ETA_seconds=None)
teacher['new_sequence_terminal_reports']=live['teacher_terminal_records'];old_art=read(prev/'ClearML-live.json')['tasks']['teacher3407_new']['artifacts'];teacher['new_completed_sequence_artifacts']=[x for x in t['artifacts'] if x not in old_art];teacher['resource_artifact_unchanged_this_round']=t['artifacts']==old_art
s['new_effective_internal_progress_sequences']=[q for q,v in teacher['latest_internal_progress'].items() if (v['completed_events_delta_since_previous_check'] or 0)>0];s['new_completed_independent_acceptance']=False
teacher['assessment']='New reported stage-event progress: '+str(s['new_effective_internal_progress_sequences'])+'. CPU growth alone is not effective-computation evidence. New terminal records/artifacts require separate acceptance review.'
s['archive_transfers']=[]
for rank,item in enumerate(read(root/'archive-transfer-samples.json')):
    previous=next(x for x in old['archive_transfers'] if x['rank']==rank);receipts=local['transfer_receipts'][str(rank)];start=receipts['started.json'];when=dt.datetime.fromisoformat(start['at']);obs=dt.datetime.fromisoformat(local['at']);process=next((x for x in local['local_transfer_processes'] if x['pid']==start['PID']),None)
    cpu=sum(float(v)*60**i for i,v in enumerate(reversed(process['CPU_time'].split(':')))) if process else None
    rows=[];finish=[]
    if not item.get('already_completed_previous_round'):
        assert item['status']=='fulfilled'
        for line in item['value']['output'].splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('phase')=='registered_archive_readback':rows.append(r)
            if r.get('phase')=='full_archive_transport_and_local_SHA_passed':finish.append(r)
    tr=copy.deepcopy(previous)
    tr.update(process_observed_at=local['at'],CPU_cumulative_seconds=cpu,CPU_delta_since_previous_check=cpu-previous['CPU_cumulative_seconds'] if cpu is not None and previous['CPU_cumulative_seconds'] is not None else None,CPU_sample_interval_seconds=(obs-dt.datetime.fromisoformat(previous['process_observed_at'])).total_seconds(),currently_running_process_found=process is not None,failure=receipts.get('failure.json'))
    if rows:
        a,b=rows[0],rows[-1];period=b['wall_seconds']-a['wall_seconds'];rate=(b['bytes']-a['bytes'])/period if period>0 else None
        tr.update(first=a,last=b,percent=100*b['bytes']/b['expected_bytes'],sample_window_seconds=period,bytes_per_second=rate,remaining_transport_hours=(b['expected_bytes']-b['bytes'])/rate/3600 if rate else None,attempt_elapsed_seconds_at_process_observation=(obs-when).total_seconds(),sample_observed_at_approx_from_start_and_monotonic=(when+dt.timedelta(seconds=b['wall_seconds'])).isoformat())
    if 'complete-readback.json' in receipts:
        receipt=receipts['complete-readback.json'];file=Path(receipt['path']);registered=next(x for x in live['tasks']['teacher1337_production']['artifacts'] if x['name']==f'replay-rank{rank}')
        assert receipt['download_stream_SHA_and_full_local_reread_SHA_passed'] and receipt['sha256']==registered['sha256']==start['source']['sha256'] and receipt['bytes']==registered['bytes']==file.stat().st_size
        if previous['final_SHA_complete']:
            assert sha(file.parent/'complete-readback.json')==previous['completion_receipt_SHA']
        else:
            assert item['value']['exit_code']==0 and finish and finish[-1]['sha256']==receipt['sha256'] and finish[-1]['bytes']==receipt['bytes']
        path=file.parent/'complete-readback.json';tr.update(percent=100,final_SHA_complete=True,remaining_transport_hours=0,attempt_elapsed_seconds_at_process_observation=None,completed_at=receipt['at'],final_transport_and_local_SHA_wall_seconds=receipt['wall_seconds'],phase='registered archive transport and complete local SHA reread passed; members and numerical acceptance pending',completion_receipt_path=str(path),completion_receipt_SHA=sha(path),completion_receipt=receipt,registered_metadata_matches=True,transfer_process_exit_code=0,final_CPU_seconds_unknown=True)
    s['archive_transfers'].append(tr)
s['resource_metrics']=[]
for w in live['metrics'].get('workers',[]):
    item={'worker':w['worker']}
    for metric in w['metrics']:
        for agg in metric.get('stats',[]):
            if agg.get('aggregation')=='avg' and agg.get('values'):
                v=agg['values'];item[metric['metric']]={'last':v[-1],'min':min(v),'max':max(v),'sample_count':len(v),'latest_timestamp':dt.datetime.fromtimestamp(agg['dates'][-1]/1000,tz).isoformat()}
    s['resource_metrics'].append(item)
s['current_worker_bindings']=[{'id':w['id'],'task':w.get('task')} for w in live['workers']]
s['other_task_live_statuses']={k:dict(task=v['task'],status=v['status'],completed=v['completed'],artifact_count=len(v['artifacts'])) for k,v in live['tasks'].items() if k!='teacher3407_new'}
s['new_source_readback_completions']=[x['rank'] for x in s['archive_transfers'] if x['final_SHA_complete'] and not next(y for y in old['archive_transfers'] if y['rank']==x['rank'])['final_SHA_complete']]
(root/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n');digest=sha(root/'summary.json')
ledger=base/'full-A-K-post-optimized-audit-reconciliation-20261021.json';assert ledger.read_bytes()==(root/'ledger-before-check.json').read_bytes();d=read(ledger);key='latest_half_hour_readonly_check_'+root.name.removeprefix('heartbeat-');assert key not in d
d[key]={'summary':str(root/'summary.json'),'sha256':digest,'teacher3407_stage_counts':teacher['latest_internal_progress'],'new_completed_independent_acceptance':False,'new_source_readback_completions':s['new_source_readback_completions'],'archive_transport_percent':{str(x['rank']):x['percent'] for x in s['archive_transfers']},'read_only':True}
ledger.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'at':s['checked_at'],'summary_SHA':digest,'platform_elapsed':teacher['platform_elapsed_seconds'],'stage':teacher['latest_internal_progress'],'CPU':teacher['latest_numeric_CPU_samples'],'transfers':s['archive_transfers'],'teacher_metrics':next(x for x in s['resource_metrics'] if x['worker']=='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'),'new_terminal':teacher['new_sequence_terminal_reports'],'new_artifacts':teacher['new_completed_sequence_artifacts'],'workers':s['current_worker_bindings']},ensure_ascii=False,indent=2))
