"""Local source and explicit first-unit authority gate; no API imports or calls."""
from pathlib import Path
import hashlib,json,datetime
P=Path(__file__).resolve().parent
PINS={'unit6-qualified-output-prefilter-bootstrap.py': '43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e', 'readonly_four_gpu_resources.py': '2f4c9c52b6431386c5b3239de849b54d7a58aef3ba9ed88d1f707510fa4c1342', 'collect_four_card_probe_once.py': '908d88393abb9615e36a8c9bec8ef591ffbc68c0a13b286db0fe1df8d84ecf4a', 'unit6-source-bound-execution-contract.json': '85ffd823f1068b48e45f8905e03ee619e2b0daee80b152ca21f207bdef878c4d', 'run_complete_unit6_six_checks.py': 'd4786941fc15fcd1f1260957c2ba1e5f90b8f5444665b90322c3c751527c4211', 'collect_complete_unit6_candidate.py': 'f377dd948957bfb17d0280bbb4e51a8073ce1a509396f8f0c6ade07e9d0d9e3c', 'collect_unit6_six_checks.py': '6802773c74510a32277ab377b4f6afcf1fc4b6435c85b1331e4a98ec3e5d3575'}
API_DESTINATION='http://10.100.35.118:8008'
FILES_DESTINATION='http://10.100.34.118:8081'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sources():
    for n,h in PINS.items():assert sha(P/n)==h,n
    release=json.loads((P/'unit6-release-identity.json').read_bytes())
    for n,h in release['files'].items():assert sha(P/n)==h,n
    c=json.loads((P/'unit6-source-bound-execution-contract.json').read_bytes())
    assert c['unit_index']==6 and c['events']==304 and c['factor_rows']==38754
    assert c['semantic_ATOL_RTOL']==[1e-8,1e-8] and c['factor_ATOL_RTOL']==[1e-4,1e-4]
    assert c['first_attempt_only'] and not c['unit5_failed_or_diagnostic_authority_reused']
    return c

def validate_authority(a):
    assert a['human_approved'] is True and isinstance(a['question_item_id'],str) and a['question_item_id']
    assert isinstance(a['actual_human_answer'],str) and a['actual_human_answer'].strip()
    assert a['release_identity_sha256']==sha(P/'unit6-release-identity.json')
    assert a['kind']=='direct_specific_unit6_first_publication_and_execution_once_v1'
    assert a['api_destination']==API_DESTINATION and a['artifact_destination']==FILES_DESTINATION
    assert a['unit_index']==6 and a['events']==304 and a['factor_rows']==38754
    assert a['bootstrap_sha256']==PINS['unit6-qualified-output-prefilter-bootstrap.py']
    assert a['resource_probe_sha256']==PINS['readonly_four_gpu_resources.py']
    assert a['maximum_probe_attempts']==a['maximum_production_attempts']==a['maximum_independent_pipeline_attempts']==1
    assert a['complete_six_checks_authorized'] is True
    assert a['automatic_retry'] is False and a['unit5_retry_authorized'] is False
    assert a['full81_acceptance_predeclared'] is False and a['teacher_modification_authorized'] is False
    return a

def authority():
    sources()
    return validate_authority(json.loads((P/'specific-unit6-first-once-authorization.json').read_bytes()))

def now():return datetime.datetime.now().astimezone().isoformat()
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
