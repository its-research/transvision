"""Bind the strict six-way join, activation charges and both CI replays to one archived DB."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile

BASE=Path(__file__).resolve().parents[1]
HOST='lbin-LEGION-REN7000K-26IOB'
SOURCE='V2V-unit77/unit77-bounded-steps-cpu8-cgroup-production-once'
PIN='46522a16769a2f55ecbccfc20dbc2aaea97e7c1ac4064c8b28b948fb9c15489d'
REV='ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
STAGE='a0bab27c5eaddbac36be8cacc03adcb2218f584ad1a848359ca0937bfa657f9b'
JOIN='unit77-revised-six-check-join.json'
KINDS={'raw','factors','structure','causal','fresh_state','conditional_action_search'}
RUNNERS=('unit77_control_launch.py','unit77_control_216.py','unit77_join_216.py','parallel_fresh_state.py','unit77_seal_216.py')
RESULTS=('charges.json','index-readback.json','ci-review.json','direct-frozen-control.json',
         'unit77-strict-six-check-join.json','strict-join-summary.json','reopened-fresh-state-binding.json')
FRESH=('terminal.json','step-readback.json','source-gate.json','science/result.json','science/terminal.json','science/binding.json')


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def evidence(root):
    stage=read(root/'inputs/stage.json')
    assert sha(root/'inputs/stage.json')==STAGE
    return ([f'inputs/{name}' for name in ['stage.json',*sorted(stage['files']),*RUNNERS]]+
            [f'result/{name}' for name in RESULTS]+[f'result/unit77/rank-{i}-result.json' for i in range(8)]+
            [f'fresh/{name}' for name in FRESH])


def distinct_ranks(rows):
    assert [r['rank'] for r in rows]==list(range(8)) and len({r['pid'] for r in rows})==8


def verify(root):
    files={name:sha(root/name) for name in evidence(root)}
    inputs=root/'inputs'
    result=root/'result'
    fresh=root/'fresh'
    assert sha(inputs/'decision.json')==REV
    s=read(inputs/'stage.json')
    assert all(files['inputs/'+name]==pin for name,pin in s['files'].items())
    manifest=read(inputs/'unit77.json')
    arc=manifest['archive']
    assert s['archive']==arc and manifest['database_sha256']==PIN
    h=read(result/'unit77-strict-six-check-join.json')
    summary=read(result/'strict-join-summary.json')
    assert summary['verified_cases']==[h] and summary['pending']==summary['failed']==[]
    assert h['case_acceptance_verified'] is True and h['unit']==77 and h['cases']==1
    assert h['case']==[3407,manifest['case']['sequence_id'],200000]
    assert h['original_case_join_sha256']=='c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
    assert s['template_sha256']==sha(inputs/'registered-join.py')=='26bd434c5366f3dc8a75993782e6b7a4fa767760f40aa5be1fef92b5e4bb5902'
    assert h['archive_readback_sha256']==sha(inputs/'archive-readback.json')
    assert h['producer']==arc['task'] and h['archive']=={k:arc[k] for k in ('sha256','bytes')}
    assert set(h['sources'])==KINDS
    for k,ref in h['sources'].items():
        if k=='fresh_state':
            p=fresh/'science/result.json'
        else:
            p=inputs/(k+'.json')
            assert ref==s['refs'][p.name]
        assert p.stat().st_size==ref['bytes'] and sha(p)==ref['sha256']
    b=read(result/'reopened-fresh-state-binding.json')
    term=read(fresh/'terminal.json')
    assert b['numerical_receipt']==h['sources']['fresh_state'] and sha(fresh/'terminal.json')==b['terminal_sha256']
    assert b['step_readback_sha256']==term['step_readback_sha256']==sha(fresh/'step-readback.json')
    assert b['source_gate_sha256']==term['source_gate_sha256']==sha(fresh/'source-gate.json')
    assert term['status']=='passed' and sha(fresh/'science/result.json')==term['report_sha256']
    assert (b['states'],b['predictions'],b['rank_coverage']['component_count'])==(83753,161780,394)
    charges=read(result/'charges.json')
    ci=read(result/'ci-review.json')
    direct=read(result/'direct-frozen-control.json')
    idx=read(result/'index-readback.json')
    ar=read(inputs/'archive-readback.json')
    assert all(r['unit']==77 for r in [charges,ci,direct,b,ar])
    assert all(r['database_sha256']==PIN for r in [h,charges,ci,direct,idx,b]) and ar['database']==manifest['database']
    assert ar['all_event_ids_and_serialized_outputs_verified'] is True and ar['producer']==arc['task']
    assert ci['archive']==charges['archive']==arc and ci['reference_sha256']==REV
    assert ci['index_readback_sha256']==charges['index_readback_sha256']==sha(result/'index-readback.json')
    assert idx['runtime_sha256']=='8abf20e0d3d7e0edd48b76c6a71036cd25b3fc3230fce617f10a905449e1a1c9'
    assert charges['manifest_sha256']==sha(inputs/'unit77.json')
    assert ci['inputs']['rows']==h['rows']==ar['factor_rows']==39391
    assert ci['inputs']['events']==h['events']==ar['events']==b['events']==charges['events']==310
    assert ci['inputs']['potential_entries']==h['potential_entries'] and ci['inputs']['feature_dimensions']==203
    assert all(ci['inputs'][k] is True for k in ('all_raw_hashes_and_scalar_columns_verified','all_physical_input_rows_verified','all_event_factor_digests_verified'))
    assert charges['retained_states']==ci['totals']['retained_states']==b['states']
    assert charges['state_charges']==ci['totals']['committed_state_charges'] and charges['state_charges']>0
    distinct_ranks(charges['rank_processes'])
    assert all(r['activations']>0 for r in charges['rank_processes'])
    assert sum(r['activations'] for r in charges['rank_processes'])==charges['component_activations']
    assert sum(r['retained'] for r in charges['rank_processes'])==charges['retained_states']
    assert ci['ranks']==[sha(result/f'unit77/rank-{i}-result.json') for i in range(8)]
    ranks=[read(result/f'unit77/rank-{i}-result.json') for i in range(8)]
    distinct_ranks(ranks); distinct_ranks(direct['ranks'])
    cc=ci['counts'];dc=direct['counts']
    for counts,rows in [(cc,ranks),(dc,direct['ranks'])]:
        assert counts=={key:sum(r['counts'][key] for r in rows) for key in counts}
    assert cc['histories']==dc['histories']==ci['totals']['late_histories']==9798
    assert cc['ci_steps']==dc['ci_steps']==ci['totals']['late_history_steps']-cc['histories']==153174
    assert cc['frozen_archive_nonbitwise']==dc['nonbitwise'] and direct['frozen_checker_sha256']=='64bab27050ad0db83e0a48a119324c81ce51c601cc8661eee53609190ad6b5ae'
    assert ci['within_registered_tolerance'] is True and ci['requires_recursive_replay'] is False
    assert cc['archive_outside_tolerance']==cc['intermediate_outside_tolerance']==cc['nonpositive_or_branch_disagreement']==dc['nonpositive']==0
    peak=max(p['fraction_of_tolerance'] for r in ranks for p in r['peaks'].values())
    assert peak<=1. and read(inputs/'decision.json')['trace_tolerance']=={'rtol':1e-8,'atol':1e-8}
    return dict(unit=77,host=HOST,reference_sha256=REV,archive=arc,database_sha256=PIN,
           original_join_sha256=sha(result/'unit77-strict-six-check-join.json'),reports=h['sources'],
           events=h['events'],factor_rows=h['rows'],states=b['states'],predictions=b['predictions'],
           component_activations=charges['component_activations'],state_charges=charges['state_charges'],
           ci_steps=cc['ci_steps'],late_histories=cc['histories'],frozen_archive_nonbitwise=dc['nonbitwise'],
           max_fraction_of_tolerance=peak,within_registered_tolerance=True,revised_reference_applicability_verified=True,
           case_acceptance_verified=True,files=files)


def main():
    assert __debug__ and socket.gethostname()==HOST
    dest=BASE/'result/verified-readback'
    fresh=BASE.parent/SOURCE
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        root=Path(tmp)/'unit77'
        (root/'inputs').mkdir(parents=True)
        shutil.copyfile(BASE/'inputs/stage.json',root/'inputs/stage.json')
        for name in evidence(root):
            p=root/name
            p.parent.mkdir(exist_ok=True,parents=True)
            src=(fresh/name.removeprefix('fresh/')) if name.startswith('fresh/') else BASE/name
            shutil.copyfile(src,p)
        joined=verify(root)
        for name,pin in read(fresh/'step-readback.json')['log_sha256'].items():
            assert sha(fresh/'steps'/name)==pin
        (root/JOIN).write_text(json.dumps(joined,indent=2,sort_keys=True,allow_nan=False)+'\n')
        if dest.exists():
            assert verify(dest)==read(dest/JOIN)==joined
        else:
            os.rename(root,dest)
    print('216 verified revised six-check join',sha(dest/JOIN),flush=True)


if __name__=='__main__':
    main()
