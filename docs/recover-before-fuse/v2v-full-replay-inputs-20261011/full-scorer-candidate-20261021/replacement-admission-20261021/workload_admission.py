"""Join byte-verified, fresh resource observation with the sealed scorer workload."""
import datetime,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
GiB=1024**3

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def admit(path,prepared,plan,now):
    p=Path(path);r=json.loads(p.read_text())
    age=(now-datetime.datetime.fromisoformat(r['checked_at'])).total_seconds()
    assert 0<=age<90,'resource observation is stale'
    assert r['qualification_plan_sha256']==prepared['recipe']['qualification_plan']['sha256']
    assert r['worker']==prepared['expected_worker']
    assert r['GPU']['exit_code']==r['compute_processes']['exit_code']==0
    rows=[[s.strip() for s in line.split(',')] for line in r['GPU']['stdout'].splitlines() if line.strip()]
    assert len(rows)==4 and {x[1] for x in rows}==set(plan['expected_GPU_UUIDs'])
    assert not r['compute_processes']['stdout'].strip()
    assert all('A100' in x[2] and float(x[3])>=40000 and float(x[4])==0 and x[5]=='8.0' for x in rows)
    assert r['machine']=='x86_64' and r['python'].startswith('3.12.')
    assert r['torch']['version']=='2.6.0+cu124' and r['torch']['CUDA_runtime']=='12.4' and 'code=sm_80' in r['torch']['build']
    assert len(r['affinity'])>=4
    mem={l.split(':')[0]:int(l.split()[1])*1024 for l in r['files']['/proc/meminfo'].splitlines()}
    # Admission reserve, not a process limit or a mathematical peak bound.
    # Four processes retain one <=48k-row case each; <=9-node contexts,
    # 203+9+81 float64 input values, bounded batch64, previous-case arrays
    # during Python reassignment, Python object overhead, model and verifier.
    # 64GiB available is a conservative admission floor; no cgroup/affinity cap.
    assert mem['MemAvailable']>=64*GiB
    assert r['files']['/sys/fs/cgroup/memory.max'].strip()=='max'
    assert 'avg10=0.00' in r['files']['/proc/pressure/memory']
    assert 'avg10=0.00' in r['files']['/proc/pressure/io']
    reserve=454501766510 # Preserve the complete existing teacher reserve, even if only partly needed.
    outputs=2341165200 # Sealed full-workload numeric/JSON inventory; before archive copies.
    wheels=209204189
    inputs=plan['cache_archive']['bytes']+sum(x['bytes'] for x in plan['cache_members'])+plan['source_metadata_archive']['bytes']+sum(x['bytes'] for x in plan['payload_members'].values())+plan['weights_archive']['bytes']
    deps=prepared['recipe']['runtime_dependencies']['bytes']+sum(x['bytes'] for x in prepared['recipe']['dependency_members'].values())+2*wheels
    # Three copies retain unverified-upload-copy fallback; extra8GiB is the
    # existing safety reserve, covering metadata/header/serialization overhead.
    required=reserve+inputs+deps+3*outputs+8*GiB
    assert min(r['disk'][x]['free'] for x in ['/opt','/tmp'])>required
    return dict(worker=r['worker'],qualification_plan_sha256=r['qualification_plan_sha256'],checked_at=r['checked_at'],GPU_UUIDs=[x[1] for x in rows],compute_processes=[],CPU_RAM_contract_passed=True,disk_coexistence_contract_passed=True,runtime_contract_passed=True,GPU_memory_contract_passed=True,shared_teacher_reserve_accounted=True,evidence_files=[dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=digest(p))],accounting=dict(required_free_bytes=required,observed_free_bytes=r['disk']['/opt']['free'],teacher_reserve_bytes=reserve,output_three_copy_bytes=3*outputs,observed_available_RAM_bytes=mem['MemAvailable'],RAM_admission_floor_bytes=64*GiB,peak_RAM_mathematically_proven=False,resource_caps_added=False,base_runtime_verified=True,offline_dependency_install_and_import_rechecked_in_runner=True,unchanged_GPU_batch64_maxnodes9=True,prefix_peak_GPU_tensor_bytes=14379008))
