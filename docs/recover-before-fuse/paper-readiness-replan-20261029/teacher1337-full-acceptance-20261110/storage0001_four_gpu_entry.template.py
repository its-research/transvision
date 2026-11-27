"""New Linux lossless storage of original0001, preserving every old attempt."""
from pathlib import Path
import ast
import base64
import copy
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlsplit

SOURCES=__SOURCES_JSON__
PROFILE=__PROFILE_JSON__
BASE=Path('/Volumes/Data/test/recover-before-fuse')
RESERVE=8*1024**3
MAX_OUTPUT=42196000768
DEST='http://10.100.34.118:8081'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def module(name,path,pin):
    assert sha(path)==pin
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def put(path,pin):
    raw=base64.b64decode(pin['base64'],validate=True)
    assert len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256']
    assert not path.exists() and not any(p.is_symlink() for p in (path,*path.parents))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(raw)
    path.chmod(0o444)


def same(a,b):
    a,b=Path(a),Path(b)
    assert not any(p.is_symlink() for p in (a,*a.parents,b,*b.parents))
    assert (a.stat().st_dev,a.stat().st_ino)==(b.stat().st_dev,b.stat().st_ino)


def isolated_storage_run(core,core_path,controls,argv,name):
    same(BASE/'output','/output')
    assert sha(core_path)=='1f41b8dbc7ca26d822a1d46a309a925cb787ca825098dc8dbb69ab82f887ca55'
    source=Path(core_path).read_text()
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='restricted_run')
    text=ast.get_source_segment(source,fn)
    old="'--writable','/dev/shm',";new="'--writable',str(STORAGE_CANONICAL_OUTPUT),'--writable','/dev/shm',"
    assert text.count(old)==1
    changed=text.replace(old,new);assert changed.replace(new,old)==text
    namespace=dict(core.__dict__,STORAGE_CANONICAL_OUTPUT=BASE/'output')
    exec(compile(changed,'<same-native-output-path-alias>','exec'),namespace)
    return namespace['restricted_run'](controls,argv,name)


def resources(worker,task_id,core,original):
    assert os.geteuid()==0 and platform.python_version()=='3.12.3' and platform.machine()=='x86_64'
    from importlib.metadata import version
    versions={n:version(n) for n in ('numpy','scipy','torch','clearml')}
    assert versions==dict(numpy='1.26.4',scipy='1.14.1',torch='2.6.0',clearml='2.1.5')
    assert worker in PROFILE['workers']
    def command(args):
        x=subprocess.run(args,capture_output=True,text=True,timeout=30)
        assert x.returncode==0,x.stderr[-1000:]
        return x.stdout
    tree=ET.fromstring(command(['nvidia-smi','-q','-x']))
    rows=[dict(uuid=g.findtext('uuid'),minor=int(g.findtext('minor_number')),name=g.findtext('product_name')) for g in tree.findall('gpu')]
    busy=set(command(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).splitlines())
    assert len(rows)==len({r['uuid'] for r in rows})==4
    assert {r['minor'] for r in rows}==set(PROFILE['workers'][worker])
    assert all(PROFILE['GPU_name_contains'] in r['name'] for r in rows)
    assert not busy.intersection(r['uuid'] for r in rows)
    native=Path('/clearml_agent_cache')/('rbf1337-storage0001-'+task_id)
    same(BASE,native);same(BASE/'output','/output')
    assert sorted(p.name for p in BASE.iterdir())==['output'] and not list(Path('/output').iterdir())
    assert core.mount(BASE)['filesystem'] in ('ext4','xfs','btrfs')
    # All seven raw inputs, two bounded storage outputs, and their full archive.
    required=sum(r['bytes'] for r in original['original_files'])+4*MAX_OUTPUT+RESERVE+1024**3
    assert shutil.disk_usage(BASE).free>required
    assert shutil.disk_usage('/').free>128*1024**2+RESERVE
    mem={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
    assert mem['MemAvailable']>RESERVE
    return dict(gpus=rows,versions=versions,native_mount=core.mount(BASE),required_native_free_bytes=required,
        native_free_bytes=shutil.disk_usage(BASE).free,MemAvailable_observed=mem['MemAvailable'],
        CPU_affinity_observed=sorted(os.sched_getaffinity(0)),cpu_max_observed=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
        memory_max_observed=Path('/sys/fs/cgroup/memory.max').read_text().strip(),
        ancestor_limits_not_proven=True,new_CPU_RAM_BLAS_affinity_or_CUDA_limits=False)


def selected_source_copy_function(source_module,source_code,original):
    assert sha(source_code)=='4ab0cab30a0112ae488969925d515b39a2137d589545410c0c8aac6812847f7e'
    raw=source_code.read_text()
    old_with='with tf.extractfile(member) as f:'
    new_with='with tf.extractfile(member) as f, output_file(name) as out:'
    old_update="count+=len(b);assert count<=pin['bytes'];h.update(b)"
    new_update=old_update+';out.write(b)'
    assert raw.count(old_with)==raw.count(old_update)==1
    changed=raw.replace(old_with,new_with).replace(old_update,new_update)
    assert changed.replace(new_with,old_with).replace(new_update,old_update)==raw
    expected={r['archive_member']:r for r in original['original_files']}
    def output_file(name):
        path=Path(expected[name]['path'])
        assert path.is_relative_to(BASE) and not path.exists()
        assert not any(p.is_symlink() for p in (path,*path.parents))
        path.parent.mkdir(parents=True,exist_ok=True)
        return path.open('xb')
    namespace=dict(source_module.__dict__,output_file=output_file)
    exec(compile(changed,'<source-seven-with-selected-original-file-copy>','exec'),namespace)
    return namespace['verify']


def extract_original(source_module,source_code,original,control,task_id):
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    verify=selected_source_copy_function(source_module,source_code,original)
    producer=Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd');producer.reload()
    assert str(producer.status)=='completed'
    artifact=producer.artifacts['replay-rank1']
    assert artifact.size==52923689372 and artifact.hash=='49916c0eaaa163b8ae93eb98bbee3bcecdebb5bc519b61de593ab9dd55f3ef2f'
    url=urlsplit(artifact.url);assert url.scheme=='http' and url.netloc=='10.100.34.118:8081'
    with requests.get(artifact.url,stream=True,allow_redirects=False,timeout=(15,180),
                     headers=Session().add_auth_headers({'Accept-Encoding':'identity'})) as response:
        assert response.status_code==200 and response.headers.get('Content-Encoding','identity')=='identity'
        response.raw.decode_content=False
        proof=verify(response.raw,artifact.size,artifact.hash,original['original_files'],
                                 lambda v:print(json.dumps(dict(source_progress=v)),flush=True))
    for row in original['original_files']:
        path=Path(row['path'])
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
        path.chmod(0o444)
    producer.reload()
    assert str(producer.status)=='completed'
    refreshed=producer.artifacts['replay-rank1']
    assert (refreshed.url,refreshed.size,refreshed.hash)==(artifact.url,artifact.size,artifact.hash)
    proof.update(source_task=producer.id,artifact_key='replay-rank1',new_storage_Task=task_id,
        all_selected_files_independently_reread_after_extraction=True,registered_source_before_after_unchanged=True,
        source_location='current_registered_original_ClearML_archive',Mac_current_files_SHA_checked=False,
        payload_saved=True,selected_original_files_saved=7,original_stream_predicates_unchanged=True,
        selected_file_copy_adapter_full_source_reverse_equal=True,old_Mac_attempt_not_reused=True)
    save(control/'current-source.json',proof)
    return proof


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    from clearml import Task
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name='teacher1337 original0001 Linux four-card lossless storage once 20261110',
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=DEST)
    parameters=task.get_parameters();plan=json.loads(parameters['General/plan'])
    assert hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()==parameters['General/plan_SHA256']
    assert plan['sequence']=='0001' and plan['real_index24_external_closure_verified_on112'] is True
    assert plan['automatic_retry'] is False and plan['numeric_oracle_execution'] is False
    control=Path('/rbf-storage0001-bootstrap-'+task.id);control.mkdir(exist_ok=False)
    core_pin=SOURCES['sequence0008_four_gpu_entry_v2.py'];put(control/'sequence0008_four_gpu_entry_v2.py',core_pin)
    core=module('frozen_isolation_archive_helpers',control/'sequence0008_four_gpu_entry_v2.py',core_pin['sha256'])
    original=json.loads(base64.b64decode(SOURCES['original-preparation.json']['base64']))
    report=dict(task_id=task.id,worker=os.environ.get('CLEARML_WORKER_ID'),entry_SHA256=sha(__file__),
        plan_SHA256=parameters['General/plan_SHA256'],sequence='0001',seed=1337,storage_execution_started=False,
        automatic_retry=False,numerical_oracle_execution=False,full_teacher_accepted=False)
    began=time.monotonic();error=None;admitted=False
    try:
        report['resources']=resources(report['worker'],task.id,core,original)
        admitted=True
        controls=BASE/'controls';controls.mkdir(exist_ok=False)
        for name,pin in SOURCES.items():
            if name=='sequence0008_four_gpu_entry_v2.py':continue
            put(controls/name,pin)
        for pin in original['source_pins']:
            name=Path(pin['path']).name
            assert SOURCES[name]['sha256']==pin['sha256'] and SOURCES[name]['bytes']==pin['bytes']
            put(Path(pin['path']),SOURCES[name])
        reader=module('frozen_original_source_reader',controls/'verify_registered_source_seven.py',
                      '4ab0cab30a0112ae488969925d515b39a2137d589545410c0c8aac6812847f7e')
        report['source']=extract_original(reader,controls/'verify_registered_source_seven.py',original,controls,task.id)
        derived=copy.deepcopy(original)
        derived.update(python=str(Path(sys.executable).absolute()),source_receipt_format='current_ClearML_original_rank_archive_all_seven_v1',
                       source_receipt=dict(path=str(controls/'current-source.json'),bytes=(controls/'current-source.json').stat().st_size,
                                           sha256=sha(controls/'current-source.json')))
        save(controls/'derived-preparation.json',derived)
        report['frozen_input_files']=core.freeze_inputs([BASE/'local-workspace',controls,control])
        output=Path('/output');os.chown(output,65534,65534);output.chmod(0o755)
        (output/'tmp').mkdir();os.chown(output/'tmp',65534,65534)
        save(output/'dispatch-plan.json',plan)
        save(output/'current-source.json',report['source'])
        save(output/'source-pins.json',{n:{k:v for k,v in p.items() if k!='base64'} for n,p in SOURCES.items()})
        # Preserve the verified launcher and explicitly allow the same native
        # output directory through both its canonical and short bind paths.
        report['storage_execution_started']=True
        report['storage_child']=isolated_storage_run(core,control/'sequence0008_four_gpu_entry_v2.py',controls,
            [str(controls/'storage0001_linux_adapter.py'),str(controls)],'storage')
        v=output/'attempt-once'
        complete=json.loads((v/'source-bound-lossless-storage-complete.json').read_bytes())
        actual=json.loads((v/'actual-exit.json').read_bytes())
        assert actual['exit_code']==0 and complete['sequence']=='0001' and complete['seed']==1337
        assert complete['storage_fidelity_only'] is True and complete['scientific_acceptance'] is False
        assert complete['all_original7_files_preserved_and_SHA_unchanged'] is True
        independent=json.loads((v/'independent-storage-readback.json').read_bytes())
        assert independent['all_original_witness_bytes_independently_equal'] is True
        assert independent['all_original_nonwitness_typed_tables_independently_equal'] is True
        assert sha(v/'independent-storage-readback.json')==complete['independent_storage_receipt_sha256']
        report.update(status='lossless_storage_passed_pending_independent_complete_readback',
                      storage_result=complete,teacher_numeric_accepted=False,all_source_files_preserved=True)
    except BaseException as exc:
        error=exc;report.update(status='failed_preserve_no_retry',error_type=type(exc).__name__,error=str(exc))
    finally:
        report['monotonic_wall_seconds']=time.monotonic()-began
        report['finished_worker_clock']=datetime.datetime.now().astimezone().isoformat()
        file=Path('/output/execution.json') if admitted else control/'admission-failure.json'
        save(file,report)
        assert task.upload_artifact('execution',artifact_object=str(file),wait_on_upload=True,delete_after_upload=False,retries=0)
        if admitted:
            archives=BASE/'archives';archives.mkdir(exist_ok=False)
            archive,manifest=core.archive_output(archives,Path('/output'))
            for name,path in [('complete-output',archive),('complete-output-manifest',manifest)]:
                assert task.upload_artifact(name,artifact_object=str(path),wait_on_upload=True,delete_after_upload=False,retries=0)
    if error is not None:raise error
    task.close()


if __name__=='__main__':main()
