"""Generate both supervisor entries with one shared slot; no launch authority.

Packaging must include both shared modules and pin their SHA. The shared slot
must be initialized once as a real directory; never remove its occupancy marker
based only on PID absence. Teacher still requires its exact new-attempt approval.
"""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
SHARED_SLOT='/home/lbin/rbf-shared-forest-teacher-storage-slot'

def plan(scratch):
    return {'concurrent_storage_jobs':1,'scratch_bytes':scratch,'free_floor_bytes':8*1024**3,
            'other_reserved_bytes':6*1024**3,'numeric_reserved_bytes':2*1024**3,
            'minimum_available_memory_bytes':8*1024**3}

def wrap(source, old_import, call_anchor, scratch):
    if source.count(old_import)!=1 or source.count(call_anchor)!=1:
        raise ValueError('production anchor changed')
    source=source.replace(old_import,'from shared_storage_supervisor_candidate import supervise',1)
    source=source.replace(call_anchor,call_anchor.replace('supervise(',
        'supervise(lease_slot='+repr(SHARED_SLOT)+',admission_plan='+repr(plan(scratch))+','),1)
    compile(source,'serialized-supervisor','exec')
    return source

def programs():
    sys.path.insert(0,str(HERE.parent/'teacher-compact-storage-20261014'))
    from eta_storage_programs_candidate import programs as teacher
    from launch_phase_window_sqlite_profile_ssh112 import HARNESS
    teacher_source=wrap(teacher()[1],'from conditional_container_supervisor_candidate import supervise',
        'supervise(root=root,',17*1024**3) # 16GiB output representations plus 1GiB source cache
    forest=HARNESS.replace(" '--mount','type=bind,src=/home/lbin/rbf-virtual-storage-pipeline-controls-20261015,dst=/code,readonly',\n",'')
    forest=wrap(forest,'from guard_first_container_supervisor_candidate import supervise',
        'supervise(root=r,',16*1024**3)
    return {'teacher_supervisor':teacher_source,'forest_qualification_harness':forest}

if __name__=='__main__':
    result=programs()
    print(json.dumps({'generated':list(result),'same_slot':SHARED_SLOT,'production_deployment_ready':False,
        'remaining':'forest real command, input mount, wall/ETA contract and exact pins; teacher approval binding and packaging'}))
