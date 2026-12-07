"""Join member inventories, never inherit numerical acceptance from metadata."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import stream_original_archive_selected_batch_wire as engine

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
SOURCE = P/'rank0-via112-original-member-SHA-metadata-only-20261028'
OUT = P/'original46-complete-member-SHA-inventory-cohort-20261028.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def main():
    from clearml import Task
    ap=argparse.ArgumentParser();ap.add_argument('--observed-root-exit',type=Path,required=True);a=ap.parse_args()
    assert not OUT.exists()
    observed=read(a.observed_root_exit)
    assert observed['observed_exit_code']==0 and observed['stage']=='rank0_metadata_source_discovery'
    assert observed['output_directory']==str(SOURCE)
    assert read(SOURCE/'actual-SSH-observed-exit.json')['observed_exit_code']==0
    assert read(SOURCE/'discovery-pipeline-terminal.json')['failure'] is None
    provenance=SOURCE/'complete-member-SHA-provenance.json';proof=read(provenance)
    inventory=SOURCE/'rank0-original-complete-member-SHA-inventory.json'
    assert proof['source_task']==TASK and proof['rank']==0
    assert proof['current_platform_before_after_size_SHA_and_URL_unchanged']
    assert proof['actual_SSH_exit_code']==0 and proof['archive_or_member_payload_bytes_exported']==0
    assert proof['new_inventory_SHA']==sha(inventory)
    for path,pin in proof['source_code_pins'].items():assert sha(path)==pin
    frozen=BASE/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
    assert sha(frozen)=='c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
    baseline=read(frozen);registered={r['rank']:r for r in baseline['registered_archives']}
    prior=P/'batch-original-source-frozen46-matrix-after-rank6-member-SHA-20261028.json'
    previous=read(prior)
    ranks=previous['rank_matrix']
    row=next(r for r in ranks if r['rank']==0)
    old_inventory=Path(row['source_inventory'])
    assert sha(old_inventory)==row['source_inventory_sha256']==proof['old_inventory_SHA']
    raw=read(old_inventory);messages=[json.loads(line) for line in raw['stdout'].splitlines()]
    old=next(r['result'] for r in messages if r.get('stage')=='inventory_complete')
    new=read(inventory)
    assert {r['name']:r['bytes'] for r in new['files']}=={r['name']:r['bytes'] for r in old['files']}
    row['historical_unqualified_inventory']={'path':str(old_inventory),'sha256':sha(old_inventory)}
    row.update(source_inventory=str(inventory),source_inventory_sha256=sha(inventory),
        derived_inventory_provenance={'path':str(provenance),'sha256':sha(provenance)},
        original_full_member_SHA_contract_compatible=True)
    for key in ('contract_gap_type','contract_gap','required_next_step'):row.pop(key,None)
    task=Task.get_task(task_id=TASK);task.reload();assert str(task.status)=='completed'
    cases=[];names=set();directories=0
    for row in ranks:
        path=Path(row['source_inventory']);assert sha(path)==row['source_inventory_sha256']
        data=read(path);rank=row['rank'];asset=task.artifacts[f'replay-rank{rank}']
        anchor=registered[rank]
        assert data['archive_bytes']==asset.size==anchor['registered_bytes']
        assert data['archive_sha256']==asset.hash==anchor['registered_sha256']
        if 'derived_inventory_provenance' in row:
            ref=row['derived_inventory_provenance'];assert sha(ref['path'])==ref['sha256']
            producer=read(ref['path']);assert producer['source_task']==TASK and producer['rank']==rank
            assert producer['current_platform_before_after_size_SHA_and_URL_unchanged']
            assert producer['new_inventory_SHA']==sha(path)
            assert any(Path(r['path']).resolve()==Path(producer['old_inventory']).resolve()
                and r['sha256']==producer['old_inventory_SHA'] for r in baseline['source_pins'])
        else:
            assert any(Path(r['path']).resolve()==path.resolve() and r['sha256']==sha(path)
                for r in baseline['source_pins'])
        expected,dirs,chosen=engine.inventory_contract(data,row['sequences'])
        assert len(chosen)==len(expected)==anchor['inventory_files']==7*len(row['sequences'])
        assert not names.intersection(expected);names.update(expected);directories+=len(dirs)
        row.update(original_full_member_SHA_contract_compatible=True,complete_member_count=len(expected),
            complete_directory_count=len(dirs),selected_member_count=len(chosen),
            validated_selected_bytes=sum(r['bytes'] for r in chosen.values()),
            current_platform_registered_size_and_SHA_rechecked=True)
        for sid in row['sequences']:
            members=[r for name,r in sorted(chosen.items()) if name.split('/')[1]==sid]
            assert len(members)==7
            cases.append({'rank':rank,'sequence':sid,'source_inventory':str(path),
                'source_inventory_SHA':sha(path),'registered_archive_SHA':data['archive_sha256'],
                'registered_archive_bytes':data['archive_bytes'],'members':members,
                'source_payload_readback_or_numeric_admission_inherited':False})
    assert len(ranks)==8 and len(cases)==len({r['sequence'] for r in cases})==46
    assert len(names)==322 and directories==54
    now=datetime.datetime.now().astimezone().isoformat()
    ledger=P.parent/'full-A-K-post-optimized-audit-reconciliation-20261021.json'
    raw=ledger.read_bytes();current=json.loads(raw)
    qualified=[r for k,r in current.items() if k.startswith('original_teacher1337_')
        and isinstance(r,dict) and 'represented_cases' in r and 'path' in r and 'sha256' in r]
    numeric=max(qualified,key=lambda r:r['represented_cases'])
    assert sha(numeric['path'])==numeric['sha256']
    result={'at':now,'kind':'complete46_original_member_SHA_metadata_inventory_only',
        'source_task':TASK,'frozen_source_index':str(frozen),'frozen_source_index_SHA':sha(frozen),
        'previous40_case_compatibility':{'path':str(prior),'sha256':sha(prior)},
        'rank0_actual_root_exit_proof':{'path':str(a.observed_root_exit),'sha256':sha(a.observed_root_exit)},
        'rank_matrix':ranks,'cases':sorted(cases,key=lambda r:r['sequence']),
        'ranks':8,'sequences':46,'original_files_with_SHA':322,'original_directories':54,
        'current_platform_all8_registered_archive_size_SHA_matched':True,
        'all_member_names_sizes_and_SHA_preserved':True,'old_frozen_inventories_not_modified':True,
        'current_separate_numeric_index':numeric,'numeric_index_modified':False,
        'all46_original_payloads_local':False,'full46_numerical_accepted':False,
        'factor_reference_and_global_source_join_still_required':True,
        'priority_training_admitted':False,'new_real_batch_transfer_started':False,
        'existing_transfers_and_downloads_preserved':True,'source_deleted':False,
        'numeric_execution':False,'full_A_K_complete':False}
    with OUT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')
    (ledger.parent/f'full-A-K-post-optimized-audit-reconciliation-before-complete46-source-inventories-{stamp}.json').write_bytes(raw)
    current['complete46_original_member_SHA_inventory_metadata_20261028']={
        'path':str(OUT),'sha256':sha(OUT),'sequences':46,'original_members':322,
        'all8_current_registered_archive_size_SHA_rechecked':True,'source_payloads_not_all_local':True,
        'not_full46_numeric_acceptance':True,'priority_training_admitted':False,'full_A_K_complete':False}
    current['current_progress_updated_at']=now
    temp=ledger.with_name(ledger.name+'.tmp-'+stamp);temp.write_text(json.dumps(current,ensure_ascii=False,indent=2)+'\n');os.replace(temp,ledger)
    print(json.dumps({'source_inventory_cohort':str(OUT),'sequences':46,'members_with_SHA':322,
        'numeric_index_unchanged':numeric['represented_cases'],'full46_numeric_accepted':False}))


if __name__=='__main__':main()
