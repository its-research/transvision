"""Build and verify a reviewable candidate contract; no remote actions."""
import hashlib,json
from pathlib import Path
import launch_real_virtual_storage_clustered_sha_candidate_ssh112 as baseline
from eta_storage_programs_candidate import programs
HERE=Path(__file__).resolve().parent
ROOT=baseline.ROOT
ATTEMPT='rbf-teacher-rank2-0002-eta-candidate-20261019'
NEW_SOURCES=('run_virtual_teacher_storage_eta_candidate.py','compact_verified_pages_eta_candidate.py',
 'storage_stage_eta_candidate.py','sqlite_read_eta_candidate.py','periodic_storage_eta_candidate.py','sha_eta_pages_candidate.py',
 'seal_storage_eta_candidate.py','durable_eta_log_candidate.py','conditional_eta_extension_candidate.py',
 'eta_guard_observation_candidate.py','conditional_container_wall_guard_candidate.py',
 'conditional_container_supervisor_candidate.py')
PROOFS=('eta-production-prefix-linux-verified-v2-20261019.json','conditional-eta-lifecycle-linux-verified-v2-20261019.json')
def sha(raw):return hashlib.sha256(raw).hexdigest()

def build():
    raw=baseline.CONTRACT.read_bytes();old=json.loads(raw);baseline.verify_contract(old)
    c=dict(old)
    c.update(kind='conditional_ETA_storage_contract_candidate',baseline_clustered_contract_sha256=sha(raw),
        attempt_id=ATTEMPT,remote_root='/home/lbin/'+ATTEMPT,
        eta_extension={'authority':'112可以超过四小时，只要eta日志齐全','attempt_id':ATTEMPT,
                       'poll_seconds':30,'max_log_age_seconds':180,'max_log_bytes':64*1024**2,'allow_unknown_eta':True},
        eta_policy_notes={'status':'candidate engineering settings, not a new user-specified deadline',
                          'unknown_active_ETA':'explicitly allowed when logs are truthful and complete',
                          'freshness_seconds':180,'report_interval_seconds':30,
                          'extra_log_reservation':'within existing 6GiB other_reserved_bytes'},
        deployment_ready=False,approved_retry=False)
    authorization=(HERE/'unknown-eta-user-authorization-20261019.json').read_bytes()
    assert json.loads(authorization)['allow_unknown_eta'] is True
    c['unknown_ETA_authorization_sha256']=sha(authorization)
    c['candidate_sources']=dict(old['candidate_sources'])
    for n in NEW_SOURCES:
        f=HERE/n;b=f.read_bytes();c['candidate_sources'][str(f.relative_to(ROOT))]={'bytes':len(b),'sha256':sha(b)}
    c['eta_program_sha256']={k:sha(v.encode()) for k,v in zip(('job','supervisor'),programs())}
    c['eta_Linux_evidence']={n:sha((HERE/n).read_bytes()) for n in PROOFS}
    c['preserve_clustered_attempt']={
        'root':baseline.REMOTE,'container_id':'cbec522542a96daac3b82cd86f56a596155bc8842075b37aed0b76af26281806',
        'exit_code':137,'OOMKilled':False,
        'terminal_files':{'supervision/supervisor-terminal.json':'10dfb13aa9f5051d2ec06b52444c9ecaa13577fe4b34c1b6bb770f734e94caca',
                          'supervision/guard/terminal.json':'803418815b79f463004048c8d551d0fd2ff8d9e7a350bb1902ef9c56cae79550'},
        'preserved_output_file_sizes':{'qualified/selected-source-pages.cache':415051696}}
    c['remaining_admission']=['Deployment program must verify this contract and latest failed attempt',
        'Exact retry authority must be resolved before a new real attempt',
        'Keep unknown ETA explicit; do not invent remaining work percentages']
    return c

def verify(c):
    expected=build()
    if c!=expected:raise ValueError('candidate contract/source/evidence differs')
    # Exact equality to the old resource block preserves CPU, RAM, disk and
    # initial wall; conditional extension is a separate explicit policy.
    old=json.loads(baseline.CONTRACT.read_bytes())
    if c['resource_contract']!=old['resource_contract']:raise ValueError('resource contract changed')
    prefix=json.loads((HERE/PROOFS[0]).read_bytes())
    observed=prefix['files']['output/profile.json']
    if observed['production_prefix_sha256']!=sha(programs()[0].split('binding_raw=',1)[0].encode()):
        raise ValueError('Linux production prefix differs')
    for n in NEW_SOURCES:
        f=str((HERE/n).relative_to(ROOT));pin=c['candidate_sources'][f]['sha256']
        if n in observed['source_pins'] or f in observed['source_pins']:
            if observed['source_pins'].get(f,observed['source_pins'].get(n))!=pin:raise ValueError('Linux source mismatch')
        else:
            lifecycle=json.loads((HERE/PROOFS[1]).read_bytes())
            if lifecycle['source_sha256'].get(n)!=pin:raise ValueError('source lacks matching Linux evidence')
    return True

if __name__=='__main__':
    c=build();verify(c)
    with (HERE/'eta-storage-reviewable-contract-v2-20261019.json').open('x') as f:json.dump(c,f,indent=2)
    print('Reviewable contract built; deployment_ready=false; no remote action.')
