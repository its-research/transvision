import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import threading
from clearml import Task

def load(path):
    spec=importlib.util.spec_from_file_location('bridge',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def child(path,task_id,sequence,rank,connection,root):
    os.environ['CUDA_VISIBLE_DEVICES']=str(rank)
    bridge=load(path)
    proxy=bridge.SequenceTask(task_id,sequence,dict(sequence=sequence,seed=1337),connection)
    artifact=Path(root)/(sequence+'.json')
    artifact.write_text(json.dumps(dict(sequence=sequence,rank=rank,synthetic=True)))
    assert proxy.upload_artifact('fixture',str(artifact),wait_on_upload=True,retries=0)
    proxy.close()
    connection.close()

def main():
    t=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher1337 single-task artifact ownership test',
                auto_connect_frameworks=False,auto_connect_arg_parser=False)
    root=Path('/clearml_agent_cache')/('rbf1337-bridge-'+t.id);root.mkdir()
    path=root/'task_bridge.py';path.write_text(t.get_parameters()['General/bridge'])
    receipts=root/'receipts';receipts.mkdir()
    owner=load(path).ArtifactOwner(t,receipts)
    ctx=multiprocessing.get_context('spawn')
    children=[];listeners=[]
    for rank,sequence in enumerate(['0008','0082','0041','0093']):
        receiver,sender=ctx.Pipe()
        listener=threading.Thread(target=owner.serve,args=(sequence,receiver,root),daemon=True)
        listener.start();listeners.append(listener)
        process=ctx.Process(target=child,args=(path,t.id,sequence,rank,sender,root))
        process.start();sender.close();children.append(process)
    for process in children:
        process.join(90)
        assert process.exitcode==0,process.exitcode
    for listener in listeners:
        listener.join(10);assert not listener.is_alive()
    assert len(list(receipts.glob('*.json')))==4
    print('FOUR_RANK_ARTIFACT_UPLOAD_PASSED',flush=True)
    t.close()

if __name__=='__main__':
    main()
