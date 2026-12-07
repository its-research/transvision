"""Read only the authorized projection task; emit no agent configuration logs."""
import datetime,hashlib,json,pathlib
from clearml.backend_api.session import Session
from projection_log_timings import paired_timings

TASK='7c9beb09c18e48999fd94e0047c81b74'
SOURCE='20dbf86ff127d559f02bc1262e525f8fe9a96f722bf1e81eea4708517c765046'

def observe():
    session=Session()
    t=session.send_request(service='tasks',action='get_by_id',json={'task':TASK}).json()['data']['task']
    assert t['id']==TASK
    assert hashlib.sha256(t['script']['diff'].encode()).hexdigest()==SOURCE,'task source changed'
    response=session.send_request(service='events',action='get_task_log',
                                  json={'task':TASK,'batch_size':200,'order':'desc'}).json()
    assert response['meta']['result_code']==200
    rows=[]
    for event in response['data']['events']:
        for line in event['msg'].splitlines():
            if not line.startswith('{'):continue
            try:value=json.loads(line)
            except ValueError:continue
            if isinstance(value,dict) and ('stage' in value or 'phase' in value):
                rows.append(value)
    actual=[r for r in rows if r.get('stage') in ('event_begin','event_end','paired_event_verified')
            and not r.get('observation','').startswith('process heartbeat')]
    actual.sort(key=lambda r:r.get('at',''))
    pairs=[r for r in actual if r['stage']=='paired_event_verified']
    latest=actual[-1] if actual else None
    now=datetime.datetime.now(datetime.timezone.utc)
    out={'checked_at':now.isoformat(),'task_id':TASK,'status':t['status'],
         'worker':t.get('last_worker'),'source_verified':True,
         'candidate':'history projection only; native action adapter disabled',
         'latest_actual_event':latest,
         'verified_pairs_visible_in_log_window':max((r['completed_events'] for r in pairs),default=None),
         'total_events':452,'log_window_events':response['data'].get('returned'),
         'artifact_keys':[a['key'] for a in t.get('execution',{}).get('artifacts',[])],
         'ETA_seconds':None,'ETA_reason':'variable event costs; early prefix cannot predict late history search',
         'scientific_acceptance':False}
    selected={'cpu_usage','memory_used_gb','memory_free_gb','disk_free_percent','io_read_mbs','io_write_mbs'}
    resources=[]
    for group in t.get('last_metrics',{}).values():
        for metric in group.values():
            name=metric.get('variant','')
            if name in selected or (name.startswith('gpu_') and name.endswith('_utilization')):
                resources.append({k:metric[k] for k in ('metric','variant','value','min_value','max_value','count') if k in metric})
    out['resource_last_metrics']=resources
    out['resource_interpretation']={
        'sample_timestamp_available':False,
        'CPU_usage_is_not_verified_task_process_CPU':True,
        'machine_aggregates_do_not_establish_thread_count_or_wait_cause':True,
        'CUDA_disabled_for_this_reference_factor_CPU_validation':True,
        'GPU_utilization_does_not_measure_replay_progress':True}
    if latest:
        out['seconds_since_actual_event']=max(0,(now-datetime.datetime.fromisoformat(latest['at'])).total_seconds())
    # Missing records in a bounded log window are unknown, never zero or terminal.
    root=pathlib.Path(__file__).resolve().parent
    timings=paired_timings(rows)
    (root/'projection-real-observed-timings.json').write_text(json.dumps({
        'checked_at':now.isoformat(),'task_id':TASK,'source_verified':True,
        'scope':'complete verified pairs visible in bounded ClearML log window only',
        'candidate':'history projection only; native adapter disabled',
        'full_replay_speedup_qualified':False,'pairs':timings},indent=2)+'\n')
    out['timing_pairs_visible']=len(timings)
    out['latest_complete_timing']=timings[-1] if timings else None
    (root/'projection-real-live-observation.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

if __name__=='__main__':print(json.dumps(observe()))
