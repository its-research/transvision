"""Bind the prepared Linux storage route to the observed 2080 Ti worker."""
from pathlib import Path
import base64
import datetime
import hashlib
import json
import sys

ROOT=Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    frozen=json.loads((ROOT/'storage0001-frozen-preparation.json').read_bytes())
    assert frozen['source_prefix_patch']['full_main_AST_reverse_equal'] is True
    assert len(frozen['negative_source_controls'])==15
    assert frozen['adapter_SHA256']==sha(ROOT/'storage0001_linux_adapter.py')
    readback=ROOT/'four-gpu-route-readback-2080ti-once'
    proof=json.loads((readback/'readback-proof.json').read_bytes())
    assert proof['task_id']=='ed07e50ed7e046d487311a757e2e1de9' and proof['task_status']=='completed'
    assert proof['all_registered_artifacts_full_SHA_read_back_on112'] is True
    for name,pin in proof['files'].items():
        assert (readback/name).stat().st_size==pin['bytes'] and sha(readback/name)==pin['sha256']
    report=json.loads((readback/'report.json').read_bytes())
    assert report['status']=='synthetic_child_isolation_passed' and report['actual_probe_parent_exit_code']==0
    cache=json.loads((ROOT/'2080ti-cache-mount-source-proof.json').read_bytes())
    assert cache['task_id']==proof['task_id'] and cache['task_status']=='completed'
    assert cache['cache_bind_sources_observed_in_task_logs']==['/root/.clearml/cache']
    external=json.loads((ROOT/'four-gpu-route-external-readback-2080ti.json').read_bytes())
    assert external['all_external_saved_files_match_registered_complete_SHA_on112'] is True
    assert external['exact_EOF'] is True
    assert json.loads((ROOT/'2080ti-external-client-terminal.json').read_bytes())['actual_client_exit_code']==0
    sources={}
    paths=list((ROOT/'storage0001-frozen-inputs').iterdir())+[ROOT/n for n in
        ['sequence0008_four_gpu_entry_v2.py','verify_registered_source_seven.py','restrict_numerical_child.py','storage0001_linux_adapter.py']]
    for path in paths:
        assert path.is_file() and path.stat().st_size<128*1024 and path.name not in sources
        raw=path.read_bytes()
        sources[path.name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
    assert sources['sequence0008_four_gpu_entry_v2.py']['sha256']=='1f41b8dbc7ca26d822a1d46a309a925cb787ca825098dc8dbb69ab82f887ca55'
    profile=json.loads((ROOT/'four-gpu-route-plan-2080ti.json').read_bytes())['profile']
    template=(ROOT/'storage0001_four_gpu_entry.template.py').read_text()
    assert template.count('__SOURCES_JSON__')==template.count('__PROFILE_JSON__')==1
    entry=template.replace('__SOURCES_JSON__',repr(sources)).replace('__PROFILE_JSON__',repr(profile)).encode()
    compile(entry,'storage0001_four_gpu_entry.py','exec')
    target=ROOT/'storage0001_four_gpu_entry.py'
    with target.open('xb') as stream:stream.write(entry)
    result=dict(at=datetime.datetime.now().astimezone().isoformat(),entry=str(target),entry_bytes=len(entry),entry_SHA256=sha(target),
        frozen_preparation_SHA256=sha(ROOT/'storage0001-frozen-preparation.json'),
        physical_gate=str(ROOT/'frozen_physical_gate_2080ti.py'),physical_gate_SHA256=sha(ROOT/'frozen_physical_gate_2080ti.py'),
        profile=profile,queue='fba9d89ec29e485a9f35df12dd7639ad',
        image='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb',
        API='http://10.100.35.118:8008',destination='http://10.100.34.118:8081',
        host_parent='/root/.clearml/cache',host_prefix='rbf1337-storage0001-',
        source_helper_SHA256=sources['verify_registered_source_seven.py']['sha256'],
        actual_prior_index24_external_closure_required=True,canonical_namespace_controls_required=True,
        old_Mac_attempt_preserved=True,source_scope='fresh_current_registered_original_archive',
        automatic_retry=False,numeric_oracle_execution=False,Task_created=False,real_storage_started=False)
    with (ROOT/'storage0001-four-gpu-route-preparation.json').open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
