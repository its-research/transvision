"""Stage immutable inputs of the registered 8/26 CI pair on 216."""
from concurrent.futures import ThreadPoolExecutor
import json
import shlex
from urllib.parse import urlsplit

from collect_revised_coverage import CoverageReader, ROOT, digest, encoded, metadata_for, save_once
from unit17_51_join_216 import FETCH, external
from join_216_stage import put

BASE = '/run/media/lbin/data/recover-before-fuse/V2V-units8-26-direct-ci-20261127'
FOLDER = ROOT/'unit8-26-direct-216'
SERVICE = 'rbf-v2v-units8-26-direct-ci'
REG = json.loads((ROOT/'a100-pending-quartets-20261127/mixed-without-68-62.json').read_bytes())


def stage():
    c = CoverageReader()
    t = c.get_task(REG['task'])
    src = t['script']['diff'].encode()
    assert digest(src)==REG['source_sha256'] and t['status'] in ('created','queued') and not t['execution'].get('artifacts')
    external('mountpoint -q /run/media/lbin/data && umask 077 && mkdir -p '+BASE+'/{inputs,result,cache}')
    put('registered.py',src,remote_root=BASE)
    sample=c.get_task('31be3a524b6c4db6ba141849aa8f0d54')
    assert sample['status']=='completed'
    catalog=(ROOT/'direct-ci-catalog.json').read_bytes()
    rows=[r for r in json.loads(catalog)['units'] if r['unit'] in (8,26)]
    assert sorted(r['unit'] for r in rows)==REG['units']
    refs={}
    def fetch(row):
        t=c.get_task(row['producer']); ref=dict(task=t['id'],**row['archive'])
        art=metadata_for(t,ref['key']);u=urlsplit(art['uri'])
        assert u.scheme=='http' and u.netloc in ('10.100.34.118:8081','10.100.35.118:8081') and not (u.query or u.fragment)
        assert (ref['bytes'],ref['sha256'])==(art['content_size'],art['hash'])
        name=f"unit{row['unit']}.tar.gz"
        external('umask 077; python3 -c '+shlex.quote(FETCH),input=encoded([art['uri'],c.authorization,BASE+'/inputs/'+name,ref['bytes'],ref['sha256']]))
        return name,ref
    with ThreadPoolExecutor(2) as pool:refs.update(pool.map(fetch,rows))
    art=metadata_for(sample,'ci-reference-revision-samples')
    raw=c.read_artifact(art)
    assert len(raw)==art['content_size'] and digest(raw)==art['hash']
    refs['sample.json']=dict(task=sample['id'],key=art['key'],sha256=art['hash'],bytes=len(raw))
    put('sample.json',raw,remote_root=BASE)
    plan=encoded(dict(registration=REG,refs=refs,catalog_sha256=digest(catalog)))
    put('stage.json',plan,remote_root=BASE)
    save_once(FOLDER/'stage.json',plan)
    print('verified both archives',flush=True)

if __name__=='__main__':
    stage()
