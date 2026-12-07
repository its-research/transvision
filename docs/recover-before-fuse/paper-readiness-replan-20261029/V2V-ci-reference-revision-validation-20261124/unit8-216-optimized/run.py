"""Use the registered CI package, read-only inputs and a local result sink on 216."""
import ast
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Lock
from types import SimpleNamespace

INPUT = Path('/inputs')
OUT = Path('/result')
CACHE = Path('/clearml_agent_cache')
WORKER = 'ssh216:lbin-LEGION-REN7000K-26IOB'
ATTEMPT = 'ssh216:unit8-optimized-20261127'
SOURCE_SHA = '75dfee1bcb86c6a81b43a41ab20c59fa6f87082c3638aba74e97f6846642800f'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def seal(name,data):
    with (OUT/name).open('x') as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)


def assigned(tree,name):
    node,=[n for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)==name]
    return ast.literal_eval(node.value)


def run(phase):
    import numpy,scipy
    assert __debug__ and sys.version_info[:2]==(3,12) and (numpy.__version__,scipy.__version__)==('1.26.4','1.14.1')
    assert os.environ['CLEARML_WORKER_ID']==WORKER and len(os.sched_getaffinity(0))>=8
    assert os.statvfs(INPUT).f_flag & os.ST_RDONLY and os.statvfs(CACHE).f_bavail*os.statvfs(CACHE).f_frsize>454501766510+10*1024**3
    source=INPUT/'registered.py'
    manifest=json.loads((INPUT/'stage.json').read_bytes())
    assert sha(source)==manifest['registration']['source_sha256']==SOURCE_SHA
    tree=ast.parse(source.read_bytes())
    units=assigned(tree,'PARALLEL_UNITS')
    assert units==assigned(tree,'DIRECT_UNITS')==(8,26)
    units=(8,)
    rank=(INPUT/'rank.py').read_text()
    rank_pin='fdaadb6578d3d69b185feb0cafed2e23964e5ec1bcbfd065a8a300cd8113152f'
    direct=ast.parse(assigned(tree,'DIRECT_SOURCE'))
    transport={'from clearml import Task','from clearml.backend_api.session import Session','import requests'}
    assert ast.unparse(direct.body[-1])=="if __name__ == '__main__':\n    main()"
    direct.body=[n for n in direct.body[:-1] if not (isinstance(n,(ast.Import,ast.ImportFrom)) and ast.unparse(n) in transport)]
    refs={(r['task'],r['key']):(INPUT/name,r) for name,r in manifest['refs'].items() if name!='unit26.tar.gz'}
    assert len(refs)==2 and all(p.stat().st_size==r['bytes'] and sha(p)==r['sha256'] for p,r in refs.values())

    class Results:
        id=ATTEMPT
        @staticmethod
        def get_task(task_id):
            arts={key:SimpleNamespace(hash=r['sha256'],size=r['bytes']) for (tid,key),(_,r) in refs.items() if tid==task_id}
            assert arts
            return SimpleNamespace(id=task_id,artifacts=arts,status='completed' if task_id==manifest['refs']['sample.json']['task'] else None)
        @staticmethod
        def upload_artifact(key,path,wait_on_upload):
            assert wait_on_upload is True and Path(key).name==key
            dst=OUT/(key+'.json' if key=='direct-ci-worker-admission' else key+'.json.gz' if key in {f'unit{n}-direct-ci-review' for n in units} else key+'.log')
            with Path(path).open('rb') as src,dst.open('xb') as out:
                shutil.copyfileobj(src,out)
            return True

    def staged(task,key,pin,dest):
        path,r=refs[task.id,key]
        assert (r['bytes'],r['sha256'])==(pin['bytes'],pin['sha256'])
        with path.open('rb') as src,dest.open('xb') as out:
            shutil.copyfileobj(src,out,1024**2)
        assert dest.stat().st_size==r['bytes'] and sha(dest)==r['sha256']

    ns=dict(__name__='registered_direct',Task=Results)
    exec(compile(direct,str(source),'exec'),ns)
    ns['checked_download']=staged
    assert ns['UNITS']==(8,26)
    ns['UNITS']=units
    assert ns['UNITS']==units and manifest['catalog_sha256']==ns['CATALOG_SHA']
    sample=ns['verify_predecessor']()
    guard=Lock()
    with tempfile.TemporaryDirectory(dir=CACHE,prefix='v2v-direct-ci-') as work:
        root=Path(work)
        ns['extract_package'](root)
        catalog=root/'direct-ci-catalog.json'
        assert sha(catalog)==ns['CATALOG_SHA']
        doc=json.loads(catalog.read_bytes())
        assert [60,69,26,8] in doc['batches']
        rows={r['unit']:r for r in doc['units'] if r['unit'] in units}
        for n in units:
            r=rows[n]
            assert manifest['refs'][f'unit{n}.tar.gz']==dict(task=r['producer'],**r['archive'])
        for name in ns['RUNTIME_NAMES']:
            src=root/('original-persistent-forest.py' if name.endswith('/persistent_forest.py') else 'frozen-runtime/'+name)
            dst=root/'original-runtime'/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            os.link(src,dst)
        driver=root/'pending_direct_rank_checks.py'
        body=(INPUT/'history.py').read_bytes()
        assert hashlib.sha256(body).hexdigest()=='aa38420251fb6295287c3579e9ce564a94ce27f4c2bbbf4f5211a5fbb647fd9f'
        (root/'history.py').write_bytes(body)
        driver.write_text(rank)
        assert sha(driver)==rank_pin
        assert shutil.disk_usage(root).free>sum(r['archive']['bytes']+r['database']['bytes'] for r in rows.values())+128*1024**2
        admission=OUT/'direct-ci-worker-admission.json'
        if phase=='admit':
            ns['qualify'](Results(),root,[rows[n] for n in units],sample,WORKER,guard)
            seal('preflight.json',dict(worker=WORKER,stage_sha256=sha(INPUT/'stage.json'),runner_sha256=sha(Path(__file__)),source_sha256=SOURCE_SHA,admission_sha256=sha(admission),rank_sha256=rank_pin,units=units))
            return
        assert phase=='run'
        pre=json.loads((OUT/'preflight.json').read_bytes())
        assert pre==dict(worker=WORKER,stage_sha256=sha(INPUT/'stage.json'),runner_sha256=sha(Path(__file__)),source_sha256=SOURCE_SHA,admission_sha256=sha(admission),rank_sha256=rank_pin,units=list(units))
        def one(n):
            print('V2V_UNIT_START',n,WORKER,flush=True)
            ns['run_unit'](Results(),root,rows[n],WORKER,sample,sha(admission),guard)
            path=OUT/f'unit{n}-direct-ci-review.json.gz'
            wrapper=json.loads(gzip.decompress(path.read_bytes()))
            assert wrapper['unit']==n and wrapper['admission_sha256']==sha(admission) and wrapper['review']['database']==rows[n]['database']
            seal(f'unit{n}-terminal.json',dict(unit=n,status='passed',worker=WORKER,source_sha256=SOURCE_SHA,report_sha256=sha(path),preflight_sha256=sha(OUT/'preflight.json')))
        one(8)
        seal('terminal.json',dict(status='passed',units=units,terminals={n:sha(OUT/f'unit{n}-terminal.json') for n in units}))


if __name__=='__main__':
    run(sys.argv[1])
