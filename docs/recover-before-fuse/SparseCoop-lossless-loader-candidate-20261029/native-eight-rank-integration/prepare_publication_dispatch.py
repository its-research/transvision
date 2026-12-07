from pathlib import Path
import ast,hashlib,json
P=Path(__file__).resolve().parent
prep=json.loads((P/'release-preparation.json').read_text());asset=prep['asset']
pub=(P.parent/'publish_boundary_package_once.py').read_text().replace('BYTES = 61440','BYTES = '+str(asset['bytes'])).replace('b063733f650a187e03ac379c1b4760c62db723b0994e4416f25069616e72da55',asset['sha256']).replace('boundary-publication','native-publication').replace('frozen-pipeline-boundary-candidate','frozen-native-transport-candidate').replace('frozen pipeline boundary source publication','original native transport source publication')
guard="""    grant_path=HERE/'native-package-specific-authorization.json'
    if not grant_path.is_file():raise RuntimeError('new native source-package publication authority not recorded')
    grant=json.loads(grant_path.read_bytes())
    assert grant['human_approved'] is True and grant['package_sha256']==SHA and grant['package_bytes']==BYTES
    assert grant['destination']=='http://10.100.34.118:8081' and grant['publication_once'] is True
"""
needle="    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'"
assert pub.count(needle)==1;pub=pub.replace(needle,guard+needle,1)
(P/'publish_native_package_once.py').write_text(pub);ast.parse(pub)
d=(P.parent/'dispatch_boundary_once.py').read_text()
d=d.replace('CPU pipeline control only','Original native8-rank one-step qualification only').replace('--explicit-CPU-boundary-once-approved','--explicit-original-eight-rank-once-approved').replace('args.explicit_CPU_boundary_once_approved','args.explicit_original_eight_rank_once_approved').replace('explicit CPU boundary authority','original eight-rank one-shot authority')
d=d.replace('4ab0628d3be758731367d63484ad190f8dacccf24019a66a1d1774acae55d865',prep['bootstrap_sha256']).replace('b063733f650a187e03ac379c1b4760c62db723b0994e4416f25069616e72da55',asset['sha256'])
d=d.replace('boundary-execution','native-execution').replace('boundary-publication','native-publication').replace('frozen-pipeline-boundary-candidate','frozen-native-transport-candidate').replace('artifact.size == 61440','artifact.size == '+str(asset['bytes'])).replace('boundary-only-clearml-bootstrap.py','native-eight-rank-bootstrap.py')
d=d.replace("pub['bytes'] == 61440", "pub['bytes'] == "+str(asset['bytes']))
assert '61440' not in d, 'obsolete boundary-only package size in native dispatcher'
d=d.replace("'original Linux CPU full-pipeline boundary64batches384samples; no model or optimizer'","'both original native sides one-step8rank batch6 workers24 prefetch2; lossless transport; not full training'")
d=d.replace("'original_eight_rank_once_authorization_consumed': False","'original_eight_rank_once_authorization_consumed': True")
d=d.replace('SparseCoop original Linux pipeline lossless transport boundary CPU once 20261029','SparseCoop original8rank lossless image transport runtime qualification once 20261029').replace('boundary_bootstrap.py','native_bootstrap.py').replace('General/boundary_publication_task','General/native_publication_task').replace('General/boundary_once_authorized','General/native_once_authorized')
authority=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/cuda-runtime-gate-package-20261024/ubuntu26-2-entry/cuda-host-transfer-fix/authorized-attempt-20261025/human-authorization.json')
authsha=hashlib.sha256(authority.read_bytes()).hexdigest()
validation="    original_authority=Path("+repr(str(authority))+")\n    assert hashlib.sha256(original_authority.read_bytes()).hexdigest()=="+repr(authsha)+"\n    assert json.loads(original_authority.read_bytes())['SparseCoop_one_retry_authorized_subject_to_resource_admission'] is True\n"
assert d.count(needle)==1;d=d.replace(needle,validation+needle,1)
(P/'dispatch_native_once.py').write_text(d);ast.parse(d)
print(json.dumps({'publication_helper':'prepared_requires_new_specific_grant','dispatch_helper':'prepared_uses_existing_original_once_grant_after_publication_and_fresh_admission','authority_sha256':authsha,'no_network_or_task_mutation':True}))
