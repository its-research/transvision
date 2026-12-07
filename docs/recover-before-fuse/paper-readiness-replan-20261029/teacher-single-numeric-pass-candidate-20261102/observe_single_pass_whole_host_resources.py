"""Read-only Linux observations for the explicit whole-host resource predicate.

Never creates/enqueues a Task, mutates environment/resource settings, writes to
work filesystems or invokes numerical/model code. Only caller's current Task is
observed; no credentials or unrelated process command lines are saved.
"""
from pathlib import Path
import hashlib
import os
import platform
import shutil
import subprocess
import time


def parse_GPU_observations(visible_text, active_text, proc_texts):
    visible = {}
    for line in visible_text.splitlines():
        if not line.strip():continue
        fields=[value.strip() for value in line.split(',')]
        assert len(fields)==2 and fields[0].isascii() and fields[0].isdigit()
        index=str(int(fields[0]));assert index not in visible
        assert fields[1].startswith('GPU-');visible[index]=fields[1]
    assert visible and len(set(visible.values()))==len(visible)
    active=[line.strip() for line in active_text.splitlines() if line.strip()]
    assert all(value.startswith('GPU-') for value in active)
    actual={}
    for text in proc_texts:
        fields={line.partition(':')[0].strip():line.partition(':')[2].strip()
                for line in text.splitlines() if ':' in line}
        assert 'Device Minor' in fields and 'GPU UUID' in fields
        minor=fields['Device Minor']
        assert minor.isascii() and minor.isdigit() and str(int(minor))==minor
        assert minor not in actual and fields['GPU UUID'].startswith('GPU-')
        actual[minor]=fields['GPU UUID']
    assert actual and len(set(actual.values()))==len(actual)
    return visible,active,actual


def observe(task, work_path):
    assert platform.system()=='Linux'
    began=time.time()
    import numpy
    from clearml.backend_api.session import Session
    task.reload()
    status=lambda:getattr(task.status,'value',str(task.status))
    assert status()=='in_progress'
    worker=os.environ['CLEARML_WORKER_ID']
    assert task.data.last_worker==worker
    task_id=task.id
    image=task.data.to_dict()['container']['image']
    session=Session()
    response=session.send_request('workers','get_all',json={'last_seen':120})
    response.raise_for_status()
    body=response.json();assert body['meta']['result_code']==200
    peers=[]
    for row in body['data']['workers']:
        if row['id'].split(':gpu')[0]!=worker.split(':gpu')[0]:continue
        owner=row.get('task')
        if isinstance(owner,dict):owner=owner.get('id')
        assert owner is None or type(owner) is str
        peers.append(dict(id=row['id'],task_id=owner or None))
    def query(fields):
        return subprocess.check_output(['nvidia-smi',*fields,'--format=csv,noheader,nounits'],
                                       text=True,timeout=30)
    visible_text=query(['--query-gpu=index,uuid'])
    active_text=query(['--query-compute-apps=gpu_uuid'])
    information=[path.read_text() for path in sorted(Path('/proc/driver/nvidia/gpus').glob('*/information'))]
    visible,active,actual=parse_GPU_observations(visible_text,active_text,information)
    memory={line.split(':')[0]:int(line.split()[1])*1024
            for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
    work=Path(work_path).absolute()
    assert work.is_dir() and not any(p.is_symlink() for p in (work,*work.parents))
    task.reload()
    assert task.id==task_id and task.data.last_worker==worker and status()=='in_progress'
    assert task.data.to_dict()['container']['image']==image
    source=Path(__file__).read_bytes()
    return dict(kind='teacher_single_pass_live_whole_host_resource_observation_v1',
                observed_epoch=began,observation_finished_epoch=time.time(),
                observer_source_SHA256=hashlib.sha256(source).hexdigest(),
                task_id=task_id,worker_id=worker,configured_container_reference=image,
                peer_workers=peers,visible_index_UUIDs=visible,active_GPU_compute_UUIDs=active,
                proc_device_minor_UUIDs=actual,machine_architecture=platform.machine(),
                numpy_version=numpy.__version__,CPU_affinity=sorted(os.sched_getaffinity(0)),
                available_RAM=memory['MemAvailable'],work_path=str(work),
                work_free_bytes=shutil.disk_usage(work).free,
                work_filesystem_is_separate_from_root=work.stat().st_dev!=Path('/').stat().st_dev,
                work_path_writable=os.access(work,os.W_OK),resource_settings_modified_by_observer=False,
                CPU_affinity_is_not_measured_parallel_CPU_consumption=True,
                outer_and_independent_collector_source_binding_still_required=True)
