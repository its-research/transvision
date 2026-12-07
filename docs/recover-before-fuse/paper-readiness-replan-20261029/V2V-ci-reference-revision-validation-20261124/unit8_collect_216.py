"""Read back the unit 8 source join executed on 216."""
import gzip,io,json,subprocess,tarfile
from collect_revised_coverage import CoverageReader
from collect_revised_unit_receipts import FLAGS
from direct_ci_catalog import SEALED, READBACKS
from prepare_direct_ci_batches import CATALOG,CATALOG_SHA,verify_result
from prepare_control_census import ROOT,digest,encoded,metadata_for,save_once
from join_216_collect import RESULTS,publish
from join_216_stage import SSH
from runpy import run_path

folder=RESULTS/'unit8'
src=ROOT/'unit8-216-optimized'
base='/run/media/lbin/data/recover-before-fuse/V2V-unit8-optimized-20261127'
def make_entry(folder,revision):
    proof=run_path(str(src/'join.py'))['verify'](folder)
    raw=(folder/'unit8-source-join.json').read_bytes()
    assert json.loads(raw)==proof and proof['reference_sha256']==revision
    spec=json.loads((folder/'sources.json').read_bytes())
    assert digest(CATALOG.read_bytes())==CATALOG_SHA==spec['catalog_sha256']
    row=next(x for x in json.loads(CATALOG.read_bytes())['units'] if x['unit']==8)
    assert spec['catalog']==row
    verify_result(row,json.loads(gzip.decompress((folder/'unit8-direct-ci-review.json.gz').read_bytes()))['review'])
    return dict(unit=8,mode='ssh216_direct_six_checks_and_verified_unchanged_ci',database_sha256=proof['database_sha256'],events=proof['events'],factor_rows=proof['factor_rows'],proof=str((folder/'unit8-source-join.json').relative_to(ROOT)),sha256=digest(raw))
def main():
    folder.mkdir(parents=True,exist_ok=True)
    historical=(READBACKS/'verified-historical-source-bindings.json').read_bytes()
    assert digest(historical)==SEALED
    h=next(x for x in json.loads(historical)['units_with_verified_six_check_source_bindings'] if x['unit']==8)
    c=CoverageReader(); job=c.get_task(h['acceptance_task']); assert job['status']=='completed'
    files={}
    for ref in [h['terminal'],h['join'],h['index'],h['collection'],*h['reports'].values()]:
        art=metadata_for(job,ref['key']);data=c.read_artifact(art)
        assert digest(data)==art['hash']==ref['sha256'] and len(data)==art['content_size']==ref['bytes']
        files[ref['sha256']]=data
    files['decision.json']=(ROOT/'project-acceptance-reference.json').read_bytes()
    files['sources.json']=encoded(dict(historical=h,flags={k:list(v) for k,v in FLAGS.items()},catalog=next(x for x in json.loads(CATALOG.read_bytes())['units'] if x['unit']==8),catalog_sha256=CATALOG_SHA,runner_sha256=digest((src/'run.py').read_bytes()),rank_sha256=digest((src/'rank.py').read_bytes())))
    files['join.py']=(src/'join.py').read_bytes()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as ar:
        for name,data in files.items():
            save_once(folder/name,data); item=tarfile.TarInfo(name);item.size=len(data);ar.addfile(item,io.BytesIO(data))
    names=['terminal.json','unit8-terminal.json','preflight.json','direct-ci-worker-admission.json','unit8-direct-ci-review.json.gz']
    remote=base+'/source-join-'+digest(files['sources.json'])[:12]
    cmd=f'mkdir -p {remote} && cd {remote} && tar xf - && cp '+ ' '.join(base+'/result/'+n for n in names)+' . && python3 -B join.py .'
    subprocess.run([*SSH,cmd],input=buf.getvalue(),check=True)
    for name in names+['unit8-source-join.json']:
        save_once(folder/name,subprocess.check_output([*SSH,'cat '+remote+'/'+name]))
    rev=digest(files['decision.json']);publish([make_entry(folder,rev)],rev)
if __name__=='__main__':main()
