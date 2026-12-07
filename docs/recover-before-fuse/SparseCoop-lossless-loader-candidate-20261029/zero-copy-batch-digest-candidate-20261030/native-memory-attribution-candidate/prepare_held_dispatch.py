"""Prepare publication/dispatch helpers requiring new, exact one-shot authority."""
from pathlib import Path
import ast,json,hashlib
P=Path(__file__).resolve().parent;N=P.parents[1]/'native-eight-rank-integration'
prep=json.loads((P/'release-preparation.json').read_text());asset=prep['asset']
old=json.loads((N/'release-preparation.json').read_text())
pub=(N/'publish_native_package_once.py').read_text().replace(old['asset']['sha256'],asset['sha256']).replace('BYTES = 81920','BYTES = '+str(asset['bytes']))
pub=pub.replace('native-package-specific-authorization.json','specific-new-publication-and-model-once-authorization.json')
pub=pub.replace('original native transport source publication once 20261029','zero-copy native memory attribution candidate publication once 20261030')
(P/'publish_native_package_once.py').write_text(pub)
d=(N/'dispatch_native_once.py').read_text().replace(old['bootstrap_sha256'],prep['bootstrap_sha256']).replace(old['asset']['sha256'],asset['sha256'])
a=d.index('    original_authority=Path(');b=d.index("    os.environ['CLEARML_FILES_HOST']",a)
gate="""    grant_path=HERE/'specific-new-publication-and-model-once-authorization.json'
    if not grant_path.is_file():raise RuntimeError('new exact package and native-model retry authority required; old once consumed')
    grant=json.loads(grant_path.read_bytes())
    validate_new_authority(grant)
"""
d=d[:a]+gate+d[b:]
fn="""def validate_new_authority(grant):
    assert grant['human_approved'] is True
    assert grant['package_sha256']==PACKAGE_SHA and grant['package_bytes']==81920
    assert grant['destination']=='http://10.100.34.118:8081'
    assert grant['publication_once'] is True and grant['native_model_retry_once'] is True
    assert grant['maximum_native_attempts']==1 and grant['full_training_authorized'] is False
    assert grant['automatic_retry'] is False


"""
d=d.replace('def main():',fn+'def main():',1)
needle="        parent = Task.get_task(task_id=PARENT); parent.reload()"
extra="""        prior=Task.get_task(task_id='1ca6bdac80bf4ba5acd18b04e173d1ae');prior.reload()
        assert str(prior.status)=='failed', 'preserve previous failed native attempt'
"""
assert d.count(needle)==1;d=d.replace(needle,extra+needle)
d=d.replace('original8rank lossless image transport runtime qualification once 20261029','zero-copy original8rank memory-attribution runtime qualification once 20261030')
(P/'dispatch_native_once.py').write_text(d)
for name in ['publish_native_package_once.py','dispatch_native_once.py']:ast.parse((P/name).read_text())
print('Prepared exact new authority gate; publication and model remain held.')
