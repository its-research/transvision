"""Authorization/order/physical and independent collection controls, no APIs."""
from pathlib import Path
import ast,copy,datetime,hashlib,json,subprocess,sys,tarfile
from collect_gc_outputs import validate_registered_join
G=Path(__file__).resolve().parent

def main():
    checks=[]
    def passed(n):checks.append(dict(name=n,passed=True))
    prep=json.loads((G/'held-gc-package-preparation.json').read_bytes());asset=prep['asset'];p=G/'gc-worker-pipeline-candidate.tar';assert len(p.read_bytes())==asset['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==asset['sha256']
    with tarfile.open(p) as ar:
        rows=list(ar);assert len(rows)==len(asset['members'])==11 and len({m.name for m in rows})==11
        for m in rows:
            assert m.isfile() and Path(m.name).name==m.name
            raw=ar.extractfile(m).read();spec=asset['members'][m.name];assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
    passed('full_tar_and_each11member_original_SHA_readback')
    old=G.parent/'fused-image-prefix-candidate-20261030/linux-pair-control/dispatch_boundary_once.py'
    source=(G/'dispatch_gc_control_once.py').read_text();original=old.read_text()
    def node(s,n):return next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name==n)
    assert ast.dump(node(source,'worker_gate'),include_attributes=False)==ast.dump(node(original,'worker_gate'),include_attributes=False);passed('original_complete_physical_intersection_gate_AST_preserved')
    constants={}
    for n in ast.parse(source).body:
        if isinstance(n,ast.Assign):
            try:constants[n.targets[0].id]=ast.literal_eval(n.value)
            except (ValueError,TypeError,AttributeError):pass
    # EXPECTED is a set containing WORKER name, so supply the exact admitted set.
    constants['EXPECTED']={'ubuntu26-2:gpu0,1,2,3,4,5,6,7','ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
    ns=dict(constants,datetime=datetime);exec(compile(ast.Module(body=[node(source,'worker_gate')],type_ignores=[]),'<extracted exact worker gate>','exec'),ns)
    now=datetime.datetime.now(datetime.timezone.utc);workers=[dict(id=w,last_activity_time=now.isoformat(),task=None,queues=[dict(id=constants['Q8'] if w==constants['WORKER'] else constants['Q4'])]) for w in constants['EXPECTED']]
    ns['worker_gate'](workers,now);passed('fresh_three_views_whole8_exact_queue_positive')
    variants={
      'overlapping_front4_active':lambda w:w[next(i for i,x in enumerate(w) if x['id'].endswith('gpu0,1,2,3'))].update(task={'id':'live'}),
      'overlapping_rear4_active':lambda w:w[next(i for i,x in enumerate(w) if x['id'].endswith('gpu4,5,6,7'))].update(task={'id':'live'}),
      'whole8_active':lambda w:w[next(i for i,x in enumerate(w) if x['id']==constants['WORKER'])].update(task={'id':'live'}),
      'missing_worker_view':lambda w:w.pop(),
      'unexpected_physical_view':lambda w:w.append(dict(id='ubuntu26-2:gpu0',last_activity_time=now.isoformat(),task=None,queues=[])),
      'stale_heartbeat':lambda w:w[0].update(last_activity_time=(now-datetime.timedelta(seconds=181)).isoformat()),
      'future_heartbeat':lambda w:w[0].update(last_activity_time=(now+datetime.timedelta(seconds=1)).isoformat()),
      'queue_other_consumer':lambda w:w.append(dict(id='otherhost:gpu0',queues=[dict(id=constants['Q8'])])),
      'wrong_four_queue':lambda w:w[next(i for i,x in enumerate(w) if x['id'].endswith('gpu4,5,6,7'))].update(queues=[]),
    }
    for name,mut in variants.items():
        w=copy.deepcopy(workers);mut(w)
        try:ns['worker_gate'](w,now)
        except AssertionError:passed(name)
        else:raise AssertionError(name)
    assert not (G/'specific-gc-control-authorization.json').exists()
    for name in ['publish_gc_control_once.py','dispatch_gc_control_once.py']:
        code=(G/name).read_text();tree=ast.parse(code);mainnode=node(code,'main')
        imp=next(n.lineno for n in ast.walk(mainnode) if isinstance(n,ast.ImportFrom) and n.module=='clearml')
        grantline=next(n.lineno for n in ast.walk(mainnode) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='grant' for t in n.targets))
        assert grantline<imp and 'specific-gc-control-authorization.json' in code and 'CPU_GC_worker_control_once' in code
        result=subprocess.run([sys.executable,'-B',str(G/name)],capture_output=True,text=True)
        assert result.returncode!=0 and 'explicit' in result.stderr
        passed(name+':no_flag_no_API')
        flag='--explicit-package-publication-approved' if name.startswith('publish') else '--explicit-CPU-GC-worker-once-approved'
        result=subprocess.run([sys.executable,'-B',str(G/name),flag],capture_output=True,text=True)
        assert result.returncode!=0 and 'specific-gc-control-authorization.json' in result.stderr and 'FileNotFoundError' in result.stderr
        passed(name+':missing_specific_grant_before_API')
    assert not any((G/n).exists() for n in ['gc-publication-once.json','gc-execution-once.json','gc-publication-once.lock','gc-execution-once.lock']);passed('no_once_records_or_lock_created_by_guard_controls')
    r=dict(passed=True);proof=dict(scope='synthetic_metadata_only');sha='a'*64;pkg='b'*64
    s=dict(gc_worker_pipeline_control_qualified=True,gc_control_report_SHA256=sha,gc_control_package_SHA256=pkg,independent_directory_scope=proof)
    flags=['eight_card_runtime_qualified','native_model_execution_started','original192worker_model_qualified','memory_benefit_proven','OOM_fixed','full_training_admitted','independent_numeric_acceptance','teacher_modified']
    s.update({k:False for k in flags});validate_registered_join(s,r,sha,pkg,proof);passed('registered_summary_source_and_scope_join_positive')
    for key in flags+['gc_control_report_SHA256','gc_control_package_SHA256','independent_directory_scope']:
        changed=copy.deepcopy(s);changed[key]=True if key in flags else ('c'*64 if 'SHA256' in key else {})
        try:validate_registered_join(changed,r,sha,pkg,proof)
        except AssertionError:passed('registered_join_reject_'+key)
        else:raise AssertionError(key)
    original_boot=(G.parent/'fused-image-prefix-candidate-20261030/linux-pair-control/boundary-only-clearml-bootstrap.py').read_text();new_boot=(G/'gc-only-clearml-bootstrap.py').read_text()
    start=original_boot.index("  assert os.environ.get('CLEARML_WORKER_ID')");end=original_boot.index("  boundary=out/'boundary-output'")
    assert original_boot[start:end]==new_boot[new_boot.index("  assert os.environ.get('CLEARML_WORKER_ID')"):new_boot.index("  boundary=out/'gc-control-output'")];passed('original_worker_GPU_UUID_noapps_RAM_disk_input_environment_nativebuild_gates_byte_equal')
    assert 'torch.distributed.run' not in new_boot and 'setup.py' in new_boot and 'run_gc_fork_pipeline_control.py' in new_boot
    assert 'CUDA_VISIBLE_DEVICES' not in new_boot and 'setrlimit' not in new_boot and 'sched_setaffinity' not in new_boot;passed('no_model_NCCL_or_added_resources_or_GPU_mask')
    out=dict(at=now.isoformat(),checks=len(checks),results=checks,actual_remote_API_calls=0,actual_Linux_workers_started=0,model_or_optimizer_run=False,published=False,submitted=False,source_SHA={n:hashlib.sha256((G/n).read_bytes()).hexdigest() for n in ['collect_gc_outputs.py','gc-only-clearml-bootstrap.py','publish_gc_control_once.py','dispatch_gc_control_once.py','gc-worker-pipeline-candidate.tar']})
    (G/'gc-release-and-collection-controls.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(checks=len(checks),API_calls=0,workers_started=0,published=False)))
if __name__=='__main__':main()
