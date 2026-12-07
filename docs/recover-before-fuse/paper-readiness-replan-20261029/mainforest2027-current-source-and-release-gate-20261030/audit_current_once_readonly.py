"""Rebind the existing unused full46 grant to exact published storage-only candidate.
No source upload, task creation, queueing, computation, cleanup or signal.
"""
from pathlib import Path
import ast,datetime,hashlib,json,tarfile
P=Path(__file__).resolve().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
G=P.parents[1]/'teacher1337-bounded-sequence-stage-20261027/mainforest2027-split-publication-and-once-retry-direct-human-authorization-20261028.json'
BOOT='971c5f8069c5def1a323fb248aedda476584a019c7b2902c219baa86f5e76884'
def sha(b):return hashlib.sha256(b).hexdigest()
def ref(p):return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p.read_bytes()))
def archive(path):
    out={}
    with tarfile.open(path) as t:
        for m in t:
            assert m.isfile() and m.name not in out and not m.name.startswith('/') and '..' not in Path(m.name).parts
            out[m.name]=t.extractfile(m).read()
    return out

def main():
    grant=json.loads(G.read_bytes());assert grant['approved'] and grant['execution_count']==1 and grant['direct_human_reply_received']
    assert grant['scope']=='mainforest2027_split_candidate_publication_full_SHA_readback_and_once_full46_retry'
    assert (grant['sequences'],grant['reuse'],grant['recompute'],grant['events'],grant['factor_rows'])==(46,6,40,7445,225177)
    assert grant['factor_ATOL_RTOL']==1e-4 and grant['semantic_ATOL_RTOL']==1e-8 and grant['new_failure_no_automatic_retry']
    assert not (C/'authorized-full46-submission.json').exists(),'Existing once attempt must be inspected, never duplicated'
    package=C/'paired-runtime-job.tar.gz';assert package.stat().st_size==grant['job_package_bytes']==1791255
    assert sha(package.read_bytes())==grant['job_package_SHA256']=='a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14'
    oldpackage=C.parent/'paired-runtime-job-package-20261024/paired-runtime-job.tar.gz'
    assert sha(oldpackage.read_bytes())=='eb2bf8d1e243862f95f1d4ffe8224ad8c443f4878d69733419b600ea49d9aa1b'
    before=archive(oldpackage);after=archive(package);budget=json.loads((C/'package-and-budget.json').read_bytes())
    assert set(after)-set(before)=={'split_storage_guard.py'} and not set(before)-set(after)
    changed={n for n in before if before[n]!=after[n]};assert changed=={'run_paired_rank_candidate.py','preserve_attempt_candidate.py','source-pins.json'}
    same={n for n in before if before[n]==after[n]};assert len(same)==95
    assert set(after)==set(budget['members']) and len(after)==99
    for n,b in after.items():assert len(b)==budget['members'][n]['bytes'] and sha(b)==budget['members'][n]['sha256']
    pins=json.loads(after['source-pins.json']);assert set(pins)==set(after)-{'source-pins.json'}
    for n,h in pins.items():assert sha(after[n])==h
    old=before['run_paired_rank_candidate.py'].decode()
    old=old.replace(" free=shutil.disk_usage(out).free;assert free>=TEACHER_FLOOR+GLOBAL_RESERVE+failure_reserve+exact", " from split_storage_guard import check_split_storage\n durable(out/'split-storage.json',check_split_storage(out))\n free=shutil.disk_usage(out).free;assert free>=GLOBAL_RESERVE+failure_reserve+exact")
    old=old.replace('free_reserve_bytes=TEACHER_FLOOR+GLOBAL_RESERVE+failure_reserve,','free_reserve_bytes=GLOBAL_RESERVE+failure_reserve,')
    assert old.encode()==after['run_paired_rank_candidate.py'],'Non-storage rank execution change'
    old=before['preserve_attempt_candidate.py'].decode()
    old=old.replace('import os,tarfile,hashlib,json,shutil,datetime','import os,tarfile,hashlib,json,shutil,datetime\nfrom split_storage_guard import check_split_storage')
    old=old.replace('  assert shutil.disk_usage(self.destination.parent).free>=TEACHER_FLOOR+max(n,0)', '  check_split_storage(self.destination.parent)\n  assert shutil.disk_usage(self.destination.parent).free>=max(n,0)')
    old=old.replace(' assert shutil.disk_usage(archive.parent).free>=TEACHER_FLOOR+extent+1024*1024', ' split_proof=check_split_storage(archive.parent)\n assert shutil.disk_usage(archive.parent).free>=extent+1024*1024')
    old=old.replace('teacher_free_space_reservation_bytes=TEACHER_FLOOR,original_directory_retained=True', 'teacher_free_space_reservation_bytes=TEACHER_FLOOR,split_filesystem_reservations=split_proof,original_directory_retained=True')
    assert old.encode()==after['preserve_attempt_candidate.py'],'Non-storage preservation change'
    oldpins=json.loads(before['source-pins.json']);assert {n for n in oldpins if oldpins[n]!=pins[n]}=={'run_paired_rank_candidate.py','preserve_attempt_candidate.py'}
    bootstrap=C/'split-bootstrap-either-four-20261029.py';assert sha(bootstrap.read_bytes())==BOOT
    dispatch=C/'dispatch_split_either_four_once_20261029.py';assert BOOT in dispatch.read_text()
    # Import only the existing pure routing validator and its literal constants.
    tree=ast.parse(bootstrap.read_text());nodes=[]
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id in ('A100_GROUPS','A100_QUEUE','A100_EIGHT') for v in n.targets):nodes.append(n)
        elif isinstance(n,ast.FunctionDef) and n.name=='validate_worker_ownership':nodes.append(n)
    env={'datetime':datetime};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(bootstrap),'exec'),env)
    from clearml import Task
    from clearml.backend_api.session import Session
    assert Session.get_api_server_host()=='http://10.100.35.118:8008'
    publications=[]
    for file,flag in [(C.parent/'authorized-two-package-publication.json','all_two_packages_full_SHA_readback_passed'),(C/'authorized-job-publication.json','all_job_package_full_SHA_readback_passed')]:
        pub=json.loads(file.read_bytes());assert pub['status']=='completed' and pub[flag]
        t=Task.get_task(task_id=pub['task_id']);t.reload();assert str(t.status)=='completed'
        for r in pub['files']:
            a=t.artifacts[r['name']];assert r['full_byte_SHA_readback_passed'] and a.size==r['bytes'] and a.hash==r['sha256']
        publications.append(dict(receipt=ref(file),task_id=t.id,platform_status=str(t.status),registered_size_SHA_still_match=True,prior_full_stream_SHA_readback_not_repeated=True))
    parent_status=[]
    for tid in ['832a23d19dec4ddab3aa07963e5f6b27','780b98fe452046249fdddcb33b3c7b7b']:
        t=Task.get_task(task_id=tid);t.reload();assert str(t.status)=='completed'
        parent_status.append(dict(task_id=tid,status=str(t.status),last_worker=t.data.last_worker))
    s=Session();r=s.send_request('workers','get_all',json={});r.raise_for_status();workers=r.json()['data']['workers'];observed=datetime.datetime.now(datetime.timezone.utc)
    try:env['validate_worker_ownership'](workers,observed);idle=True;reason=None
    except AssertionError as e:idle=False;reason=str(e)
    qs=[]
    for q in ['9350f33af13a448da8339eb7bea52fdf','b4848a934ecc4aa6b48a80e6fc8ec602']:
        r=s.send_request('queues','get_by_id',json={'queue':q});r.raise_for_status();x=r.json()['data']['queue'];qs.append(dict(queue=q,waiting_task_count=len(x.get('entries',[]))))
    out=dict(at=observed.astimezone().isoformat(),kind='existing_mainforest_full46_unused_once_current_release_audit_v1',human_authorization=ref(G),grant_is_still_unused=True,source_job_archive=ref(package),source_member_count=99,unchanged_original_members=95,original_member_changes=sorted(changed),added_storage_guard_only=True,all99_members_current_complete_SHA_passed=True,rank_numerical_and_all_nonstorage_logic_strict_byte_equal_after_exact_storage_only_replacement=True,all98_source_pins_full_SHA_passed=True,bootstrap=ref(bootstrap),dispatch=ref(dispatch),published_receipts_current_platform_metadata=publications,legacy_dispatch_parent_status=parent_status,source_publication_or_Task_creation_performed=False,physical_idle_admitted=idle,physical_rejection=reason,queues=qs,all_resource_and_original_runtime_admission_still_required=True,queue_or_task_mutation_calls=0,teacher_modified=False,new_attempt_started=False,full_forest_accepted=False,goal_complete=False)
    f=P/('release-current-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json');f.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(path=str(f),original_members_SHA_passed=99,unchanged_original_members=95,once_unused=True,physical_idle_admitted=idle,physical_rejection=reason,queues=qs,attempt_started=False)))
if __name__=='__main__':main()
