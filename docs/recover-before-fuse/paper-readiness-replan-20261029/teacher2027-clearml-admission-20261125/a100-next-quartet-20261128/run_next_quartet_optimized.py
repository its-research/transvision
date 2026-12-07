"""One-shot A100 source admission followed by four original independent readers."""
import json, os, sys, hashlib, types, tempfile, traceback
from pathlib import Path
from datetime import datetime, timezone
from clearml import Task
FILES = None
CONFIG = None
SEQUENCES = ('0008','0005','0004','0001')
NAME = 'teacher2027 A100 next quartet 0008 0005 0004 0001 optimized independent once 20261128'
CACHE = Path('/clearml_agent_cache')
def emit(stage, **kw):
    print(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),stage=stage,**kw)),flush=True)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def main():
    assert sys.platform == 'linux' and __debug__
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name=NAME,
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,
        output_uri='http://10.100.34.118:8081')
    task.reload()
    assert task.data.last_worker == '10.100.34.18-A100:gpu4,5,6,7'
    assert Path(__file__).read_bytes() == task.data.script.diff.encode()
    root=CACHE/('teacher2027-next-quartet-'+task.id);root.mkdir(mode=0o755)
    controls=root/'controls';controls.mkdir(mode=0o755)
    def upload(key,path):
        assert task.upload_artifact(key,artifact_object=path,wait_on_upload=True,retries=0)
    try:
        producer=Task.get_task(task_id='beefe24c9c724414966e0df10e65d8bb')
        assert str(producer.status)=='completed'
        source=producer.data.script.diff
        assert sha(source.encode())=='ba753de92046257b9066563d6c73386217bc1e7c8f3fa53a7d421428adaaecc5'
        wf=types.ModuleType('frozen_workflow');wf.__file__='<frozen_workflow>';exec(compile(source,wf.__file__,'exec'),wf.__dict__)
        gate,storage=wf.modules()
        assert task.data.to_dict()['container']['image']==gate.IMAGE
        binding=wf.base(gate,CONFIG)
        gate.check_inputs()
        assert gate.interpreter_build_id(gate.PYTHON)==gate.BUILD_ID
        reader=Task.get_task(task_id='6d61c698c85b41e4a954d18ef05867af')
        assert str(reader.status)=='completed'
        assert sha(reader.data.script.diff.encode())=='a5b2ee93917f9547d3484f3026cd54884382df39128cb316ce71be42bbfd83c9'
        readback={}
        for key in ('ack','independent','child-exit'):
            a=reader.artifacts[key]
            readback[key]=wf.download(reader,key,root/('0010-'+key+'.json'),a.hash,268435456)
        ack=json.loads((root/'0010-ack.json').read_bytes())
        assert ack['producer_task_id']==producer.id and ack['reader_task_id']==reader.id and ack['sequence_id']=='0010'
        assert ack['reader_exit_code']==0
        assert all(ack[k] is True for k in ('complete_eof','registered_sha256_verified','all_members_sha256_verified','sequence_validation_passed','all_current_native_members_hashed','all_derived_payloads_independently_hashed'))
        gate.dump(root/'0010-reused.json',dict(sequence_id='0010',numerical_recomputed=False,readback=readback,ack=ack))
        upload('0010-reused',root/'0010-reused.json');emit('0010_source_join_verified',readback=readback)
        for name,raw in FILES.items():
            assert Path(name).name==name
            compile(raw,name,'exec')
            (controls/name).write_text(raw)
        sys.path.insert(0,str(controls))
        import pair_platform as platform
        import pair_compare as comparison
        import quartet
        platform.physical_admission(task.id)
        assert sha(wf.MODULES['numeric'].encode())==platform.BASELINE_PIN
        from bind_selected_context import render
        optimized=render(wf.MODULES['numeric'].encode(),(wf.CODE/'prepared/run_teacher2027_low_disk.py').read_bytes())
        assert sha(optimized.encode())==platform.OPTIMIZED_PIN
        (controls/'numeric.py').write_text(optimized)
        # Admission-only synthetic resource rejection; no scientific oracle runs here.
        good=dict(effective_logical_cpus=4,available_memory_bytes=40*2**30)
        quartet.admit(SEQUENCES,good,estimated_bytes=dict.fromkeys(SEQUENCES,8*2**30),headroom_bytes=4*2**30,disk_needed=1,disk_free=2)
        rejected=0
        for bad in (dict(good,effective_logical_cpus=3),dict(good,available_memory_bytes=1)):
            try: quartet.admit(SEQUENCES,bad,estimated_bytes=dict.fromkeys(SEQUENCES,8*2**30),headroom_bytes=4*2**30,disk_needed=1,disk_free=2)
            except RuntimeError: rejected+=1
        assert rejected==2
        original=CACHE/gate.PRODUCTION
        expanded=CACHE/'teacher2027-oracle-for-isolated-numeric-00c2ff1dbc6b4c74aa738ca48498f71a/expanded'
        paths=[(original,Path('/teacher2027-original')),(wf.CODE,CACHE/wf.BIND_NAME/'code'),(wf.EVIDENCE,CACHE/wf.BIND_NAME/'evidence'),(Path('/inputs'),expanded/'inputs'),(Path('/Volumes/Data/test/recover-before-fuse'),expanded/'oracle-namespace')]
        stage=dict(prerequisite_sha256=binding['prerequisite_sha256'],source_readback=dict(sources={}))
        proof=comparison.isolation_check(root,controls,paths,stage);upload('isolation-proof',proof)
        all_rows={}
        for rank in range(4): all_rows.update(json.loads((wf.EVIDENCE/f'readback/replay-rank{rank}.json').read_bytes()))
        capacity=storage.make_capacity_plan(all_rows,concurrency=4,reserve_bytes=4*2**30,source_pending_bytes=0)
        fs=os.statvfs(root)
        budget=storage.check_launch_capacity(capacity,sequences=list(SEQUENCES),free_bytes=fs.f_bavail*fs.f_frsize)
        for sid in SEQUENCES:
            native,files,events,factors,model=wf.expected(gate,sid)
            assert len(files)==7 and os.statvfs(native).f_flag & os.ST_RDONLY
            for name,spec in files.items():
                path=native/name;before=path.stat()
                assert path.resolve(strict=True)==path and before.st_size==spec['bytes']
                assert gate.file_sha(path)==spec['sha256']
                after=path.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
                emit('source_member_verified',sequence_id=sid,member=name,bytes=after.st_size)
            stage['source_readback']['sources'][sid]=dict(members=files,events=events,factors=factors,model=model)
        gate.dump(root/'source-admission.json',dict(task_id=task.id,sequences=list(SEQUENCES),stage=stage,budget=budget,automatic_retry=False))
        upload('source-admission',root/'source-admission.json')
        # One optimized numerical pass only. Existing quartet and 0010 are excluded.
        raw=sum(v['bytes'] for sid in SEQUENCES for v in all_rows[sid].values())
        plan=dict(order=list(SEQUENCES),derived_payload_bytes=2*raw+16*2**30)
        platform.cache_admission(plan['derived_payload_bytes']+4*2**30,4,36*2**30)
        evidence=[]
        reports,metrics=comparison.compare_phase(task,'optimized',root,stage,controls,original,plan,evidence)
        gate.dump(root/'result.json',dict(task_id=task.id,sequences=list(SEQUENCES),original_input_preserved=True,metrics=metrics,evidence=evidence,full46_accepted=False,external_readback_pending=True,automatic_retry=False))
        upload('quartet-result',root/'result.json');emit('quartet_completed',metrics=metrics)
    except Exception as exc:
        failure=root/'failure.json';failure.write_text(json.dumps(dict(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),automatic_retry=False),indent=2))
        upload('failure',failure)
        for path in root.rglob('*'):
            if path.is_file() and path.name in ('step-log.jsonl','numeric.stdout','numeric.stderr','usage.json','stderr.log','proof.json'):
                upload('failure-'+str(path.relative_to(root)).replace('/','-').replace('.','-'),path)
        raise
    finally:
        task.flush(wait_for_uploads=True)
if __name__=='__main__': main()
