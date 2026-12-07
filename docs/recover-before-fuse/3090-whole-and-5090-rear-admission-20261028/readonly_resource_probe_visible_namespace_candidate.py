"""Resource inventory only; no numerical oracle, GPU kernel or source-data change."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import csv,datetime,hashlib,json,platform,shutil,subprocess,sys,tempfile,traceback

def mapping_check(observed,by_minor,requested):
    visible={r['uuid'] for r in observed}
    assert len(visible)==len(observed)==len(requested)
    assert requested<=set(by_minor)<=set(range(8)) and len(set(by_minor.values()))==len(by_minor)
    assert visible=={by_minor[i] for i in requested},'visible UUIDs do not match requested physical device-minor set'
    return visible

def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    task=Task.init(reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
    spec=json.loads(task.get_parameters()['General/admission_spec'])
    report={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task_id':task.id,'scope':'readonly_resource_inventory_no_numeric_execution','GPU_compute_performed':False,'other_tasks_modified':False,'source_data_deleted':False,'spec':spec,'checks':{},'errors':[]}
    def check(name,value):report['checks'][name]=bool(value)
    def command(args):return subprocess.check_output(args,text=True,timeout=30)
    try:
        check('linux_x86_64',sys.platform=='linux' and platform.machine()=='x86_64' and not sys.flags.optimize)
        worker=os.environ.get('CLEARML_WORKER_ID');report['worker']=worker;check('exact_worker',worker==spec['worker']);assert report['checks']['exact_worker']
        raw=command(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version','--format=csv,noheader,nounits'])
        observed=[dict(zip(['local_index','uuid','name','memory_total_MiB','memory_used_MiB','utilization_percent','driver_version'],[x.strip() for x in row])) for row in csv.reader(raw.splitlines())]
        report['visible_GPUs']=observed
        by_minor={};sources=[]
        for file in Path('/proc/driver/nvidia/gpus').glob('*/information'):
            text=file.read_text();fields={s.partition(':')[0].strip():s.partition(':')[2].strip() for s in text.splitlines() if ':' in s}
            if 'GPU UUID' in fields and 'Device Minor' in fields:
                minor=int(fields['Device Minor']);assert minor not in by_minor;by_minor[minor]=fields['GPU UUID'];sources.append({'path':str(file),'sha256':hashlib.sha256(text.encode()).hexdigest(),'minor':minor,'uuid':fields['GPU UUID']})
        report['physical_mapping_sources']=sources
        visible=mapping_check(observed,by_minor,set(spec['devices']));check('exact_physical_UUID_set',True)
        check('GPU_model',all(spec['model'] in r['name'] for r in observed))
        active=command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits']);report['visible_compute_process_rows']=active.splitlines()
        selected_active=[line for line in active.splitlines() if line.split(',')[0].strip() in visible];check('no_selected_GPU_compute_processes',not selected_active)
        response=Session().send_request('workers','get_all',json={'last_seen':120});response.raise_for_status();rows=response.json()['data']['workers'];seen=[];own=False;overlap=[]
        for row in rows:
            if not row['id'].startswith(spec['host_prefix']+':gpu'):continue
            owner=row.get('task');tid=owner.get('id') if isinstance(owner,dict) else owner
            devices={int(x) for x in row['id'].split(':gpu')[1].split(',')}
            assert devices<=set(range(8))
            seen.append({'worker':row['id'],'task':tid,'visible_physical_UUIDs':[by_minor[i] for i in sorted(devices) if i in by_minor],'unexposed_device_minors':sorted(devices-set(by_minor))})
            if row['id']==worker:own=tid==task.id
            elif tid and visible.intersection(by_minor[i] for i in devices if i in by_minor):overlap.append(row['id'])
        report['active_workers']=seen;check('owns_selected_worker',own);check('no_active_physical_overlap',not overlap)
        memory={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:','MemTotal:','SwapFree:','SwapTotal:'))}
        report['memory_bytes']=memory;report['CPU_affinity']=sorted(os.sched_getaffinity(0));report['Python']=sys.version
        report['filesystems']={}
        for name in ('/','/home','/clearml_agent_cache','/tmp'):
            p=Path(name)
            if not p.exists():report['filesystems'][name]={'exists':False};continue
            usage=shutil.disk_usage(p);report['filesystems'][name]={'exists':True,'device':p.stat().st_dev,'total_bytes':usage.total,'used_bytes':usage.used,'free_bytes':usage.free,'writable':os.access(p,os.W_OK),'separate_from_root':p.stat().st_dev!=Path('/').stat().st_dev}
        report['mounts']=command(['findmnt','-J','-o','TARGET,SOURCE,FSTYPE,OPTIONS'])
        report['cgroups']={}
        for name in ('memory.max','memory.current','memory.events','memory.swap.max','cpu.max','cpuset.cpus.effective'):
            p=Path('/sys/fs/cgroup')/name
            if p.exists():report['cgroups'][name]=p.read_text()
        import numpy
        report['numpy']=numpy.__version__;check('frozen_numpy_1_26_4',numpy.__version__=='1.26.4')
        try:
            import torch
            report['torch']={'version':torch.__version__,'CUDA_build':torch.version.cuda,'built_arch_list':torch.cuda.get_arch_list()}
        except BaseException as exc:report['torch_import_error']=repr(exc)
        check('CUDA_disabled',os.environ['CUDA_VISIBLE_DEVICES']=='')
        cache=report['filesystems']['/clearml_agent_cache'];required=spec['requirements']
        check('CPU_count',len(report['CPU_affinity'])>=required['CPUs'])
        check('RAM_available',memory['MemAvailable']>=required['RAM_bytes'])
        check('work_disk',cache.get('exists') and cache.get('writable') and cache.get('separate_from_root') and cache.get('free_bytes',0)>=required['work_free_bytes'])
        check('root_disk',report['filesystems']['/']['free_bytes']>=required['root_free_bytes'])
        # Hardware contract observation; do not relax the existing GPU qualification.
        if required.get('GPU_memory_bytes'):check('existing_GPU_memory_floor',all(float(r['memory_total_MiB'])*1024**2>=required['GPU_memory_bytes'] for r in observed))
    except BaseException as exc:report['errors'].append({'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
    report['inventory_complete']=not report['errors'];report['all_requested_checks_passed']=not report['errors'] and all(report['checks'].values());report['numerical_execution_started']=False
    output=Path(tempfile.mkdtemp(prefix='rbf-readonly-resource-inventory-'))/'resource-inventory.json';output.write_text(json.dumps(report,indent=2)+'\n')
    assert task.upload_artifact('resource-inventory',artifact_object=str(output),wait_on_upload=True,retries=0)
    print(json.dumps({'inventory_complete':report['inventory_complete'],'all_requested_checks_passed':report['all_requested_checks_passed'],'checks':report['checks'],'errors':report['errors'],'numeric_execution':False}),flush=True)
    if report['errors']:raise RuntimeError('Readonly inventory failed; preserve evidence, no automatic retry')
    task.close()
if __name__=='__main__':main()
