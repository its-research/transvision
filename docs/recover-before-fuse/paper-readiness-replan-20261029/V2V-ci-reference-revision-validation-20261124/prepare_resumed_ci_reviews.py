"""Prepare a numerical successor only for registered, verified charge results."""
import argparse
import ast
import base64
import json
import fcntl
import math

from prepare_direct_ci_batches import ROOT, IMAGE, POOLS, ClearML, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_resumed_activation_task import collect, source as charge_program
from prepare_historical_ci_followup import json_receipt
from prepare_same_sequence_ci_controls import assignments
from direct_ci_case import PREFILTER
from review_unit73_roundoff import FIRST, FIRST_CODE
from historical_worker_placement import POOL_WORKERS, checked_program, verify_worker
from start_revised_structure_causal import replace_once

ENTRY='review-resumed-ci-histories.py'


def build(base, reviews, *, allow_3090=False):
    assert digest(base.encode())==FIRST_CODE
    tree=ast.parse(base)
    guard=tree.body[-1]
    assert isinstance(guard,ast.If) and ast.unparse(guard.test)=="__name__ == '__main__'"
    assert [ast.unparse(n) for n in guard.body]==['main()'] and not guard.orelse
    library='\n'.join(base.splitlines()[:guard.lineno-1])
    case=(ROOT/'resumed_ci_case.py').read_bytes()
    header=f'PREFILTER_SHA={PREFILTER!r}\nREVIEWS={reviews!r}\nRESUMED_CASE={base64.b64encode(case).decode()!r}\nRESUMED_CASE_SHA={digest(case)!r}\n'
    if any(int(n) in (50,59,68) for n in reviews):
        lookup=(ROOT/'compare_retired_prefix_lookup.py').read_bytes()
        header+=f'LOOKUP_CODE={base64.b64encode(lookup).decode()!r}\nLOOKUP_SHA={digest(lookup)!r}\n'
    program=library+'\n'+header+(ROOT/'resumed_ci_numerical_worker.py').read_text()
    if allow_3090:
        workers = assignments(base, {'POOLS'})['POOLS']
        program = replace_once(program, '    assert worker in POOLS\n    sample_sha=verify_predecessor()',
                               '    assert worker in '+repr(workers)+' and not sys.flags.optimize\n    sample_sha=verify_predecessor()')
        program = checked_program(program, workers)
    compile(program,ENTRY,'exec')
    return program


def verify_charge_program(c,job,reg):
    if reg.get('direct_charge_trio'):
        from prepare_direct_charge_trio import verify_program
        verify_program(job, reg)
    elif reg.get('compact_charge_trio'):
        from prepare_compact_charge_trio import verify
        verify(c, job, reg)
    elif reg.get('compact_charge'):
        from prepare_compact_charge_quartet import verify, WORKERS, FOUR_UNIT_BATCH
        assert tuple(reg['units'])==FOUR_UNIT_BATCH and reg['workers']==list(WORKERS)
        assert reg['processes_per_unit']==16 and job['parent']==reg['parent'] and job['id']==reg['task']
        assert verify(c,job)==reg['source_sha256']
    elif reg.get('processes_per_unit') == 8:
        from prepare_charge_quartet import build as quartet, ENTRY as quartet_entry, OLD, WORKERS
        from prepare_resumed_activation_task import FOUR_UNIT_BATCH
        assert tuple(reg['units']) == FOUR_UNIT_BATCH and reg['workers'] == list(WORKERS)
        assert job['parent'] == reg['parent'] == json.loads(OLD.read_bytes())['task']
        assert job['script']['entry_point'] == quartet_entry and job['script']['diff'] == quartet()
    elif reg.get('mixed_a100'):
        from prepare_a100_5_23_32_35 import registered_job, CHARGE_UNITS
        mixed,_=registered_job(c)
        assert job['id']==mixed['id'] and tuple(reg['units'])==CHARGE_UNITS
    else:
        assert job['script']['diff']==charge_program(tuple(reg['units']))
    assert digest(job['script']['diff'].encode())==reg['source_sha256']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--charge-task',required=True)
    ap.add_argument('--dispatch',action='store_true')
    args=ap.parse_args()
    records=[json.loads(p.read_bytes()) for p in ROOT.glob('resumed-activation-task-*.json')]
    record,=[d for d in records if d['task']==args.charge_task]
    c=ClearML()
    task=c.get_task(record['task'])
    verify_charge_program(c,task,record)
    accepted=collect(c,task,record['units'])
    if not accepted:
        print('Awaiting verified charge receipts',record['units'],task['status'])
        return
    parent=c.get_task(FIRST)
    assert parent['container']['image']==IMAGE
    prefix=f'resumed-ci-successor-{task["id"]}-'
    jobs=[]
    with (ROOT/f'resumed-activation-task-{record["source_sha256"][:12]}.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        claimed=set()
        for f in sorted(ROOT.glob(prefix+'*.json')):
            prior=json.loads(f.read_bytes())
            members=set(prior['units'])
            assert prior['charge_task']==task['id'] and members<=set(accepted) and not members&claimed
            job=c.get_task(prior['task'])
            assert job['parent']==FIRST and job['script']['entry_point']==ENTRY
            assert digest(job['script']['diff'].encode())==prior['source_sha256']
            from prepare_resumed_step_retry import resolve
            jobs.append(resolve(c,job,prior))
            claimed.update(members)
        ready=[n for n in accepted if n not in claimed]
        if ready:
            jobs.append(register_ready(c,parent,task,ready,prefix))
    for job,registration in jobs:
        print(job['id'],job['status'])
        if job['status']!='created':
            collect_numerical(c,job,task,registration)
        if args.dispatch and job['status']=='created':
            pools = dict(POOLS)
            if registration.get('tested_3090_groups') == list(POOL_WORKERS):
                pools = {'GPU4-3090':POOL_WORKERS[0].split(':')[0], **pools}
            from prepare_resumed_step_retry import OLD, QUEUE
            if registration.get('parent') == OLD or registration.get('processes_per_unit') == 16:
                pools = QUEUE
            print('assigned queue',enqueue_on_idle_four(c,job['id'],pool_hosts=pools))


def collect_numerical(c,job,parent,registration):
    specs=assignments(job['script']['diff'],{'REVIEWS'})['REVIEWS']
    keys={a['key'] for a in job['execution'].get('artifacts',[])}
    found=[]
    if 'resumed-ci-admission' in keys:
        if registration.get('optimized_trio_ci'):
            from prepare_trio_resumed_ci import verify
            verify(c, job, registration)
            assert job['last_worker'] in assignments(job['script']['diff'], {'POOLS'})['POOLS']
        elif job['last_worker'] in POOL_WORKERS:
            assert registration['tested_3090_groups'] == list(POOL_WORKERS)
            verify_worker(c,job,registration)
        else:
            assert job['last_worker'] in assignments(job['script']['diff'], {'POOLS'})['POOLS']
        admitted,pin=json_receipt(c,job,'resumed-ci-admission')
        a=json.loads(admitted)
        assert a['task']==job['id'] and a['worker']==job['last_worker'] and set(map(str,a['units']))==set(specs)
        assert a['manifest']==PREFILTER and set(a['full_witnesses']['reports'])=={'34','43'}
        assert all(r['all_nine_means_and_full_covariance_match_QR'] for r in a['full_witnesses']['reports'].values())
        dest=ROOT/'resumed-ci-numerical-readbacks'/job['id']
        dest.mkdir(parents=True,exist_ok=True)
        save_once(dest/'admission.json',admitted)
        for n,src in specs.items():
            key=f'unit{n}-resumed-ci-review'
            if key not in keys:
                continue
            raw,_=json_receipt(c,job,key)
            report=json.loads(raw)
            manifest=json.loads(src['manifest'])
            charge_raw,charge_pin=json_receipt(c,parent,src['charge']['key'])
            charge=json.loads(charge_raw)
            assert report['task']==job['id'] and report['admission_sha256']==pin['hash']
            assert report['unit']==int(n) and report['archive']==manifest['archive']
            assert report['database_sha256']==charge['database_sha256']==manifest['database_sha256']
            assert report['charge_task']==parent['id']==src['charge']['task']
            assert report['charge_receipt_sha256']==charge_pin['hash']==src['charge']['sha256']
            assert report['manifest_sha256']==charge['manifest_sha256']==src['manifest_sha256']
            assert report['inputs']['events']==manifest['case']['events']
            assert report['inputs']['rows']==manifest['case']['expected_original_factor_rows']
            assert report['retained_states']==charge['retained_states'] and report['committed_state_charges']==charge['state_charges']
            assert 0<=report['positive_input_corrections_verified']<=report['nonpositive_logical_steps']<=report['logical_late_ci_steps']
            assert 0<=report['non_bitwise_final_states']<=report['late_histories']<=report['retained_states']
            assert all(math.isfinite(report[k]) and report[k]>=0 for k in ('max_abs_mean_error','max_abs_covariance_error'))
            assert report['requires_recursive_replay'] is (report['nonpositive_logical_steps']>0)
            assert report['requires_roundoff_review'] is (report['non_bitwise_final_states']>0)
            assert report['formal_acceptance'] is False
            if job['script']['entry_point'] in ('quartet_resumed_numerical.py', 'trio_resumed_numerical.py'):
                ranks_raw,_=json_receipt(c,job,f'unit{n}-ci-ranks')
                ranks=json.loads(ranks_raw)
                is_trio = registration.get('optimized_trio_ci', False)
                width = a['resource_plan']['width'] if is_trio else 16
                assert type(width) is int and 4 <= width <= 25
                for stage in ('census','replay'):
                    rows=ranks[stage]
                    assert [r['rank'] for r in rows]==list(range(width)) and len({r['pid'] for r in rows})==width
                if is_trio:
                    assert all(r['components'] == len(r['component_ids']) for r in ranks['census'])
                    assert sorted(n for r in ranks['census'] for n in r['component_ids']) == sorted(
                        n for r in charge['rank_processes'] for n in r['components'])
                else:
                    assert [r['components'] for r in ranks['census']]==[len(r['components']) for r in sorted(charge['rank_processes'],key=lambda r:r['rank'])]
                assert sum(r['histories'] for r in ranks['replay'])==report['late_histories']
                assert sum(r['ci_steps'] for r in ranks['replay'])==report['logical_late_ci_steps']
                save_once(dest/f'unit{n}-ci-ranks.json',ranks_raw)
            save_once(dest/(key+'.json'),raw)
            if int(n) in (50,59,68):
                lookup_key=f'unit{n}-retired-prefix-lookup'
                if lookup_key in keys:
                    lookup_raw,_=json_receipt(c,job,lookup_key)
                    lookup=json.loads(lookup_raw)
                    code=assignments(job['script']['diff'],{'LOOKUP_SHA'})['LOOKUP_SHA']
                    assert lookup['unit']==int(n) and lookup['task']==job['id'] and lookup['code_sha256']==code
                    assert lookup['database_sha256']==manifest['database_sha256']
                    assert all(type(lookup[k]) is int and lookup[k]>0 for k in ('verified_rows','components','lookups','temp_index_bytes'))
                    assert all(math.isfinite(lookup[k]) and lookup[k]>=0 for k in ('setup_seconds','original_lookup_seconds','indexed_lookup_seconds'))
                    save_once(dest/(lookup_key+'.json'),lookup_raw)
                elif job['status']=='completed':
                    raise ValueError('Lookup timing receipt is missing')
            found.append(n)
    if job['status']=='completed' and set(found)!=set(specs):
        raise ValueError('Missing registered numerical review receipts')
    print('numerical receipts',found)


def register_ready(c,parent,task,accepted,prefix):
    reviews={}
    for n in accepted:
        k=f'unit{n}-activation-charges'
        a,=[a for a in task['execution']['artifacts'] if a['key']==k]
        raw=(ROOT/'resumed-activation-inputs'/f'unit{n}.json').read_bytes()
        reviews[str(n)]=dict(manifest=raw.decode(),manifest_sha256=digest(raw),
                             charge=dict(task=task['id'],key=k,bytes=a['content_size'],sha256=a['hash']))
    allow_3090 = set(accepted) <= {5,23,32,35,62,80}
    program=build(parent['script']['diff'],reviews,allow_3090=allow_3090)
    sha=digest(program.encode())
    job=register_derived_task(c,parent,'V2V resumed intermediate CI '+' '.join(reviews)+' '+sha[:12],ENTRY,program)
    assert job['container']['image']==IMAGE and job['script']['requirements']==parent['script']['requirements']
    registration = dict(task=job['id'],charge_task=task['id'],units=accepted,source_sha256=sha,formal_acceptance=False)
    if allow_3090:
        registration['tested_3090_groups'] = list(POOL_WORKERS)
    save_once(ROOT/(prefix+sha[:12]+'.json'),encoded(registration))
    return job,registration


if __name__=='__main__':
    main()
