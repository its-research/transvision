"""One explicitly authorized native-input admission; no production dispatch."""
from pathlib import Path
import datetime, hashlib, importlib.util, json, os
ROOT = Path(__file__).resolve().parent
os.environ['CLEARML_API_HOST'] = 'http://10.100.35.118:8008'
os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'
os.environ['CLEARML_CACHE_DIR'] = str(ROOT/'client-cache')


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    g = json.loads((ROOT/'actual-grant.json').read_text())
    assert g['approved'] is True and g['human_reply']
    assert g['scope'] == 'teacher2027-native-input-admission-once'
    assert g['attempts'] == 1 and g['production'] is False
    raw = (ROOT/'admit_native_inputs_prepared.py').read_bytes()
    assert len(raw)==7048 and hashlib.sha256(raw).hexdigest()==g['entry_sha256']
    p=Path('/home/lbin/rbf-teacher1337-four-A100-route-preparation-20261109/dispatch_once.py')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='add6d203d69efd4417946ccfbc8288c672163692a4ba4b30037d8adde3e64256'
    spec=importlib.util.spec_from_file_location('original_route',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    s=Session()
    def gate():
        rows=m.gate(m.api(s,'workers','get_all',{})['workers'],m.api(s,'queues','get_all',{})['queues'],datetime.datetime.now(datetime.timezone.utc))
        assert rows==['10.100.34.18-A100:gpu4,5,6,7']
        return rows
    state={'candidates':gate(),'entry_sha256':g['entry_sha256'],'automatic_retry':False,'production':False}
    with (ROOT/'dispatch-attempt.json').open('x') as f:json.dump(state,f,indent=2)
    base=Task.get_task(task_id='c108d606a91c413badef369ff2139408')
    assert str(base.status)=='completed'
    t=Task.clone(source_task=base,name='teacher2027 native inputs and disk admission once',parent=base.id)
    state['task_id']=t.id
    (ROOT/'dispatch-attempt.json').write_text(json.dumps(state,indent=2))
    script=dict(repository='',entry_point='admit_native_inputs_prepared.py',working_dir='.',diff=raw.decode(),requirements={'pip':'clearml==2.1.5'},binary='python')
    m.api(s,'tasks','edit',dict(task=t.id,script=script))
    t.reload();assert t.data.script.diff==raw.decode()
    assert t.data.to_dict()['container']==base.data.to_dict()['container']
    gate();Task.enqueue(t,queue_id=m.QUEUE);t.reload()
    state['status']=str(t.status)
    (ROOT/'dispatch-attempt.json').write_text(json.dumps(state,indent=2))
    print(json.dumps(state))


if __name__=='__main__':main()
