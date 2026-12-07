"""Serial storage supervisor; no retry authority and no scientific acceptance."""
import hashlib,json,os,shutil,subprocess
from pathlib import Path
from shared_storage_lease_candidate import lease

def inspect(cid):
    values=json.loads(subprocess.check_output(['docker','inspect',cid],text=True,timeout=15))
    if len(values)!=1:raise RuntimeError('ambiguous container identity')
    return values[0]

def admit(root, plan, cpu=None):
    affinity=sorted(os.sched_getaffinity(0))
    if not affinity:raise ValueError('no available CPU')
    if cpu is not None and (type(cpu) is not int or cpu not in affinity):raise ValueError('CPU unavailable')
    if plan['concurrent_storage_jobs']!=1:raise ValueError('serial storage only')
    for key in ('scratch_bytes','free_floor_bytes','other_reserved_bytes','numeric_reserved_bytes'):
        if type(plan[key]) is not int or plan[key]<0:raise ValueError('invalid reservation')
    needed=sum(plan[k] for k in ('scratch_bytes','free_floor_bytes','other_reserved_bytes','numeric_reserved_bytes'))
    free=shutil.disk_usage(root).free
    if free<=needed:raise RuntimeError('disk reservation not admitted')
    mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    available=int(mem['MemAvailable'].split()[0])*1024
    if available<plan['minimum_available_memory_bytes']:raise RuntimeError('memory not admitted')
    ids=subprocess.check_output(['docker','ps','-q'],text=True,timeout=15).split()
    # This storage route requires no live Docker jobs, including legacy launchers.
    # Host-process inventory is a separate pre-deployment requirement.
    if ids:raise RuntimeError('active containers require independent admission')
    return {'disk_free_bytes':free,'required_bytes':needed,'MemAvailable_bytes':available,'active_container_ids':ids,'CPU':cpu,'observed_CPU_affinity':affinity}

def supervise(*, lease_slot, admission_plan, **kwargs):
    root=Path(kwargs['root']).resolve(strict=True);policy=kwargs['policy_template']
    with lease(lease_slot,attempt=str(root),container_name=policy['container_name']) as state:
        if policy.get('resource_mode')=='observe_without_added_limits':
            proof=admit(root,admission_plan)
        else:
            proof=admit(root,admission_plan,policy['CPU'])
        record={'resource_observation':proof,'admission_plan':admission_plan,'lease_slot':str(lease_slot),'scientific_acceptance':False}
        with (root/'shared-resource-admission.json').open('x') as out:
            json.dump(record,out,indent=2);out.flush();os.fsync(out.fileno())
        if policy['kind']=='rbf_exact_existing_container_wall_guard_v1':
            from guard_first_container_supervisor_candidate import supervise as inner
        elif policy['kind']=='rbf_conditional_ETA_wall_guard_candidate_v1':
            from conditional_container_supervisor_candidate import supervise as inner
        else:raise ValueError('unsupported supervisor policy')
        result=inner(**kwargs)
        cid=(root/'supervision/owned-container-id').read_text().strip()
        if len(cid)!=64 or any(c not in '0123456789abcdef' for c in cid):raise ValueError('invalid owned identity')
        current=inspect(cid)
        if current['Id']!=cid or current['Name']!='/'+policy['container_name'] or current['Image']!=policy['image']:
            raise RuntimeError('terminal identity mismatch')
        s=current['State']
        if s['Running'] or s.get('Restarting') or s['Pid']!=0 or s['Status'] not in ('exited','dead'):
            raise RuntimeError('owned container still live or state uncertain')
        with (root/'shared-resource-terminal.json').open('x') as out:
            json.dump({'container_id':cid,'state':s,'scientific_acceptance':False},out,indent=2);out.flush();os.fsync(out.fileno())
        state['terminal_container_confirmed']=True
        return result
