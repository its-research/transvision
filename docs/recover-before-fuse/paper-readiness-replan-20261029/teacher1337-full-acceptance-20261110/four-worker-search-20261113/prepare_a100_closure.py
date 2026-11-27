"""Linux-only binding of the existing strict ClearML join to actual A100 and index26."""
from pathlib import Path
import ast, datetime, hashlib, json

R=Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
D=R/'0008-a100-migration-20261113'
BASE='/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029'
DEST=BASE+'/0008-a100-index27-20261113'
INDEX26='original1337-twentysix-targets-twentysix-factors-current-source-join-20261110.json'
INDEX27='original1337-twentyseven-targets-twentyseven-factors-current-source-join-20261110.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):
    with p.open('x') as f:f.write(s)
def save(p,v):write(p,json.dumps(v,indent=2)+'\n')

def main():
    old=(R/'join0008_clearml_index26_5090.py').read_text()
    assert sha(R/'join0008_clearml_index26_5090.py')=='864786c38d40740de2ff3191c4ee2a5c5a99519755a17165c23ebf318f1f2252'
    node=next(n for n in ast.parse(old).body if isinstance(n,ast.FunctionDef) and n.name=='prior25')
    body='''def prior26():
    index = ROOT/'index26-0001-output'/PRIOR_NAME
    prior = load(index)
    assert sha(index) == 'cab4ec4da6a53b3c2a56f1491abaee8191f2527a46547b7f5fab25daad06f1b6'
    assert prior['full_scoped_qualified_sequences'] == 26
    assert prior['full_scoped_qualified_events'] == 3732 and prior['factor_qualified_rows'] == 97295
    assert {'0001','0010','0094'}.issubset(prior['full_scoped_qualified_sequence_ids'])
    assert '0008' not in prior['full_scoped_qualified_sequence_ids']
    external_path = ROOT/'index26-0001-external-readback.json'
    external = load(external_path)
    assert external['index_full_readback'] is True and external['index_SHA256'] == sha(index)
    return dict(index_path=str(index),index_SHA256=sha(index),external_preservation_SHA256=sha(external_path),qualified_sequences=26)
'''
    lines=old.splitlines(keepends=True);new=''.join(lines[:node.lineno-1])+body+''.join(lines[node.end_lineno:])
    changes=[('prior25()','prior26()'),('0008-clearml-index-join-on112-20261110','0008-a100-index27-20261113'),
        ('0008-clearml-v4-complete-readback-once','0008-a100-migration-20261113/collection-once'),
        ("PRIOR_NAME = 'original1337-twentyfive-targets-twentyfive-factors-current-source-join-20261110.json'",f"PRIOR_NAME = '{INDEX26}'"),
        ('0010-composite-index-join-on112-20261110','0001-native-index-join-on112-20261110'),
        ("INDEX_NAME = '"+INDEX26+"'","INDEX_NAME = '"+INDEX27+"'"),
        ('0008-external-preservation-once','0008-a100-migration-20261113/collection-external-once'),
        ('0008-collection-client-terminal.json','0008-a100-migration-20261113/collection-client-terminal.json'),
        ('36f556f12c0fedb07c24570628550843b4410e889c044853d4d6bd64b87cbe56','775f8282d86dd8de71b9c212d0910afb5c0af41820d6025768167576a66e95be'),
        ('collect_0008_clearml_v5_5090.py','0008-a100-migration-20261113/collect.py'),
        ('deaec0bea9227d7605e9a7d19e0132b846de03edd908c91e7bcac78928d34fbc',sha(D/'collect.py')),
        ('0008-collection-archive-manifest.json','0008-a100-migration-20261113/collection-archive-manifest.json'),
        ('0008-cache-route-5090-candidate-once/transport-adapter.py','0008-a100-migration-20261113/transport-adapter.py'),
        ('2a765f4ba79078152939b0127eee33c4ecd546d3e29e8c82fd742fa9d860d4c9',sha(D/'transport-adapter.py')),
        ("== 26 and result['remaining_target_sequences'] == 20","== 27 and result['remaining_target_sequences'] == 19"),
        ('+ 196 == 3745','+ 196 == 3928'),('+ 10579 == 102210','+ 10579 == 107874'),('qualified_sequences=26, full46_accepted=False','qualified_sequences=27, full46_accepted=False')]
    for a,b in changes:
        assert a in new,a
        new=new.replace(a,b)
    needle="    assert proof['sequence'] == '0008' and proof['ClearML_task_status'] == 'completed'\n"
    new=new.replace(needle,needle+"    assert proof['ClearML_task_id'] == '040e23ddd22144c8861eee3abd110e53'\n    assert proof['ClearML_worker'] == '10.100.34.18-A100:gpu0,1,2,3'\n")
    compile(new,'join.py','exec');write(D/'join.py',new)
    plan=json.loads((R/'0008-index26-mount-plan-5090.json').read_bytes())
    for m in plan['mounts']:
        m['source']=m['source'].replace('0008-clearml-v4-complete-readback-once','0008-a100-migration-20261113/collection-once').replace('/index26-output','/0008-a100-migration-20261113/index27-output')
        m['destination']=m['destination'].replace('0008-clearml-index-join-on112-20261110','0008-a100-index27-20261113')
    plan['mounts'].append(dict(source=str(R/'index26-0001-output'),destination=BASE+'/0001-native-index-join-on112-20261110',readonly=True))
    plan.update(entry=str(D/'join.py'),entry_SHA256=sha(D/'join.py'),new_output=DEST,
        prior=BASE+'/0001-native-index-join-on112-20261110/'+INDEX26)
    save(D/'index27-mount-plan.json',plan)
    save(D/'index27-preparation.json',dict(mount_plan_SHA256=sha(D/'index27-mount-plan.json'),entry_SHA256=sha(D/'join.py')))
    run=(R/'run_0008_index_5090_on112.py').read_text()
    pairs=[('rbf0008-clearml-index26-20261110','rbf0008-a100-index27-20261113'),(INDEX26,INDEX27),
        ('0008-index26-actual-launch.json','0008-a100-migration-20261113/index27-actual-launch.json'),
        ("'0008-index26-' + name", "'0008-a100-migration-20261113/index27-' + name"),
        ('0008-index26-terminal.json','0008-a100-migration-20261113/index27-terminal.json'),
        ("ROOT / 'index26-output'","ROOT / '0008-a100-migration-20261113/index27-output'"),
        ("== 26 and value['remaining_target_sequences'] == 20","== 27 and value['remaining_target_sequences'] == 19"),
        ("== 3745 and value['factor_qualified_rows'] == 102210","== 3928 and value['factor_qualified_rows'] == 107874"),
        ('qualified_sequences=26','qualified_sequences=27'),
        ('0008-index26-mount-plan-5090.json','0008-a100-migration-20261113/index27-mount-plan.json'),
        ('0008-index26-preparation-5090.json','0008-a100-migration-20261113/index27-preparation.json'),
        ('join0008_clearml_index26_5090.py','0008-a100-migration-20261113/join.py'),('join.prior25()','join.prior26()'),
        ('0008-index26-launch-once.json','0008-a100-migration-20261113/index27-launch-once.json'),
        ('0008-index26-docker-create.json','0008-a100-migration-20261113/index27-docker-create.json'),
        ('0008-index26-launch-failure.json','0008-a100-migration-20261113/index27-launch-failure.json')]
    for a,b in pairs:
        assert a in run,a
        run=run.replace(a,b)
    compile(run,'run_index.py','exec');write(D/'run_index.py',run)
    archive=(R/'archive_0008_evidence_5090_on112.py').read_text()
    # Keep the original size, state, SHA, member and exact EOF checks; bind only this attempt.
    archive=archive.replace('0008-clearml-v4-complete-readback-once','0008-a100-migration-20261113/collection-once').replace(INDEX26,INDEX27)
    archive=archive.replace("choices=['collection', 'index26']","choices=['collection', 'index27']").replace("args.phase == 'index26'","args.phase == 'index27'")
    archive=archive.replace("('0008-' + args.phase + '-small-evidence.tar')","('0008-a100-migration-20261113/' + args.phase + '-small-evidence.tar')")
    archive=archive.replace("('0008-' + args.phase + '-archive-manifest.json')","('0008-a100-migration-20261113/' + args.phase + '-archive-manifest.json')")
    archive=archive.replace('0008-collection-client-terminal.json','0008-a100-migration-20261113/collection-client-terminal.json')
    start=archive.index('        controls = ');end=archive.index('        for name in controls:',start)
    names=['collection-client-terminal.json','collection-preparation.json','attempt-once.json','preparation.json','synthetic-controls.json',
        'sequence0008_a100.py','controller.py','collect.py','transport-adapter.py','join.py','run_index.py','archive.py',
        'index27-mount-plan.json','index27-preparation.json','prior-native-failure.json','collection-subprocess-terminal.json','producer-terminal-observation.json']
    controls=['0008-a100-migration-20261113/'+n for n in names]+['verify_complete_artifact_archive.py','verify_registered_source_seven.py',
        'verify_0008_numerical_reports.py','original-source-and-capacity-inputs.json','complete-artifact-archive-controls-on112.json',
        'explicit_cache_v2_transport.py','cache-v2-explicit-route-full-readback-once/complete.json','index26-0001-external-readback.json']
    archive=archive[:start]+'        controls = '+repr(controls)+'\n'+archive[end:]
    archive=archive.replace("ROOT / 'index26-output'","ROOT / '0008-a100-migration-20261113/index27-output'")
    archive=archive.replace("== 26 and value['full_scoped_qualified_events'] == 3745","== 27 and value['full_scoped_qualified_events'] == 3928").replace("== 102210","== 107874")
    archive=archive.replace("'index26/' + path.name","'index27/' + path.name")
    archive=archive.replace('0008-index26-launch-once.json','0008-a100-migration-20261113/index27-launch-once.json').replace('0008-index26-terminal.json','0008-a100-migration-20261113/index27-terminal.json')
    archive=archive.replace('0008-external-preservation-once','0008-a100-migration-20261113/collection-external-once')
    archive=archive.replace("else 'index26-external-preservation-once'","else '0008-a100-migration-20261113/index27-external-once'")
    compile(archive,'archive.py','exec');write(D/'archive.py',archive)
    save(D/'closure-preparation.json',dict(at=datetime.datetime.now().astimezone().isoformat(),
        files={n:sha(D/n) for n in ['collect.py','transport-adapter.py','join.py','run_index.py','archive.py','index27-mount-plan.json']},
        prior_index26_SHA256='cab4ec4da6a53b3c2a56f1491abaee8191f2527a46547b7f5fab25daad06f1b6',
        original_joined_index_and_checked_prior_unchanged=True,actual_collection_and_external_preservation_still_required=True,
        formal_index_advanced=False))
    print('Prepared A100 collection, external readback and index27; no formal join executed.')

if __name__=='__main__':main()
