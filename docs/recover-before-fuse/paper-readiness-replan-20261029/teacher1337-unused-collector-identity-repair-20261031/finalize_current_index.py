"""Publish only local preparation pointers after identity controls; no dispatch."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json

HERE=Path(__file__).resolve().parent
PLAN=HERE.parent

def ref(path):
    p=Path(path).resolve();b=p.read_bytes()
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def load(pin):
    assert ref(pin['path'])==pin
    return json.loads(Path(pin['path']).read_bytes())

def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    ready=json.loads((HERE/'repaired-entries-ready.json').read_bytes())
    index=load(ready['previous_index']);assert len(index['unused_full_entry_preparations'])==12
    spec=importlib.util.spec_from_file_location('source_identity_control',HERE/'prepare_repaired_collectors.py')
    control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)
    accepted={};replacement={};bindings=[]
    for entry in ready['entries']:
        pin=entry['preparation'];p=load(pin);c=load(p['contract']);folder=Path(pin['path']).parent
        sealed=json.loads((folder/c['metadata']['sealed']['name']).read_bytes())
        assert ref(folder/c['metadata']['sealed']['name'])['sha256']==c['metadata']['sealed']['sha256']
        for k in ('manifest','controller','collector'):load_pin=p[k];assert ref(load_pin['path'])==load_pin
        for name in ('stage-local-once-request.json','preflight-local-once-request.json','numeric-local-once-request.json'):
            assert not (folder/name).exists()
        text=Path(p['collector']['path']).read_text()
        checks=control.exercise_actual_identity_gates(text,c,sealed)
        assert checks==entry['checks']
        accepted[entry['sequence']]=dict(pin=pin,contract=c,sealed=sealed,source=text)
        if entry['changed']:
            proof=load(entry['proof']);old_pin=proof['prior_preparation'];old=load(old_pin)
            assert p['prior_preparation']==old_pin
            assert ref(old['collector']['path'])==old['collector']==proof['previous_collector']
            assert ref(p['collector']['path'])==proof['current_collector']
            for k in ('contract','manifest','controller'):
                assert Path(old[k]['path']).read_bytes()==Path(p[k]['path']).read_bytes()
            assert proof['collector_all_other_AST_unchanged'] and proof['controller_contract_manifest_runner_preflight_byte_identical']
            replacement[entry['sequence']]=dict(old=old_pin,new=pin,proof=entry['proof'])
            bindings.append(dict(sequence=entry['sequence'],before=old_pin,after=pin,proof=entry['proof']))
    # Each real candidate must reject every other candidate's original/decoded
    # database pair, even when they share a producer rank or numeric budget.
    rejections=[]
    for sid,a in accepted.items():
        nodes=control.source_nodes(a['source'])
        code=compile(ast.fix_missing_locations(ast.Module(body=[nodes['original_database_sha256'],nodes['compact_database_sha256']],type_ignores=[])),'cross-sequence-collector','exec')
        for other,b in accepted.items():
            if other==sid:continue
            report=dict(original_database_sha256=b['contract']['original_database']['sha256'],compact_database_sha256=b['sealed']['decoded_sha256'])
            try:exec(code,dict(report=report))
            except AssertionError:rejections.append(dict(collector=sid,wrong_sequence=other))
            else:raise AssertionError('cross-sequence report accepted')
    assert len(rejections)==132 and len(replacement)==10
    now=datetime.datetime.now().astimezone().isoformat()
    save(HERE/'all12-real-cross-sequence-collector-controls.json',dict(at=now,real_contracts=12,
        rejected_cross_sequence_pairs=rejections,checks=132,actual_collector_assertions_executed=True,
        no_numerical_model_or_database_replay=True,script=ref(Path(__file__))))
    op_path=PLAN/'operating-plan-current.json';op=json.loads(op_path.read_bytes());t=op['current_snapshot']['teacher1337']
    assert t['unused_complete_entry_current_index']==ready['previous_index']
    assert t['full_sequences']==15 and t['remaining']==31 and t['current_active_sequence_attempt']['sequence']=='0016'
    save(HERE/'operating-plan-before-current-collector-selection.json',op)
    new=copy.deepcopy(index)
    for row in new['unused_full_entry_preparations']:
        sid=row['sequence']
        if sid in replacement:
            assert row['complete_preparation']==replacement[sid]['old']
            row['complete_preparation']=replacement[sid]['new'];row['collector_identity_repair']=replacement[sid]['proof']
    new.update(at=now,previous_index=ready['previous_index'],collector_identity_corrections=bindings,
        source_identity_controls=ref(HERE/'all12-real-cross-sequence-collector-controls.json'),
        prior_candidates_preserved=True,same_once_slots_no_new_attempts=True,
        current0016_collector_unchanged=True,current0016_launch_or_source_changes=False,
        new_source_transfer_or_numerical_calls=0,new_qualified_sequences=0)
    out=HERE/'current-twelve-unused-identity-corrected-index.json';save(out,new)
    q={r['id']:r for r in op['operating_queue']}
    t['unused_complete_entry_current_index']=ref(out)
    q['teacher1337_remaining36']['unused_complete_entry_current_index']=ref(out)
    for sid,item in replacement.items():
        for owner in (t,q['teacher1337_remaining36']):
            for key,value in list(owner.items()):
                if value==item['old'] and not any(x in key for x in ('prior','historical','superseded')):
                    owner[key]=copy.deepcopy(item['new'])
        t[f'sequence{sid}_complete_entry_preparation']=item['new']
    t.setdefault('unused_collector_identity_correction_history',[]).append(dict(at=now,replacements=bindings))
    for item in t['unused_sequence_current_preparation_replacements']:
        sid=item['sequence']
        if sid in replacement:
            item['before_collector_identity_repair']=item['current_preparation']
            item['current_preparation']=replacement[sid]['new']
            item['collector_identity_controls']=replacement[sid]['proof']
    obs=json.loads((HERE/'0016-current-bounded-observation.json').read_bytes())
    assert obs['actual_SSH_exit_code']==0
    v=json.loads(obs['stdout']);a=t['current_active_sequence_attempt']
    assert v['container_ID']==a['container_ID'] and v['PID']==a['PID'] and v['state_after']['Running']
    phase=v['last_actual_callback'];a.setdefault('historical_observations',[]).append(dict(at=a['observed_at'],evidence=a['phase_evidence'],phase=a['phase']))
    a['phase']=str(phase);a['observed_at']=v['CPU_after']['at'];a['phase_evidence']=ref(HERE/'0016-current-bounded-observation.json')
    a['last_callback_at']=datetime.datetime.fromtimestamp(phase['observed_at']).astimezone().isoformat() if 'observed_at' in phase else None
    a['actual_wall_seconds_at_sample']=(datetime.datetime.fromisoformat(v['CPU_after']['at'])-datetime.datetime.fromisoformat(a['actual_started_UTC'].replace('Z','+00:00'))).total_seconds()
    a['CPU_cumulative_seconds_at_sample']=v['CPU_after']['CPU_seconds'];a['CPU_delta_seconds']=v['CPU_delta_seconds'];a['CPU_sample_wall_seconds']=v['sample_wall_seconds']
    t['sequence0016_current_first_attempt']=copy.deepcopy(a)
    op['evidence_refs']['teacher1337_current0016_production_after_identity_audit']=ref(HERE/'0016-current-bounded-observation.json')
    op['evidence_refs']['teacher1337_unused_collector_identity_corrected_index']=ref(out)
    op['evidence_refs']['teacher1337_unused_collector_cross_sequence_controls']=ref(HERE/'all12-real-cross-sequence-collector-controls.json')
    op['at']=now;op_path.write_text(json.dumps(op,ensure_ascii=False,indent=2)+'\n')
    step=dict(at=now,kind='bounded_goal_step_evidence_v1',classification='progress',
        previous_goal_turn_classification='progress',
        reason='Found and corrected10 unused collector identity mismatches before execution; original collectors and numerical/controller/input bytes preserved; actual12-candidate cross-source132rejections pass. Original0016 and0068 waits remain live.',
        new_evidence=[ref(out),ref(HERE/'all12-unused-and-live0016-identity-audit.json'),ref(HERE/'all12-real-cross-sequence-collector-controls.json')],
        current_live_evidence=[ref(HERE/'0016-current-bounded-observation.json')],new_numeric_acceptance=False,
        new_numeric_run_started=False,new_source_transfer_started=False,new_qualified_sequences=0,goal_complete=False)
    save(HERE/'bounded-step.json',step)
    print(json.dumps(dict(corrected_unused=10,unused_total=12,cross_sequence_rejections=132,sequence0016_latest=phase,step=str(HERE/'bounded-step.json'))))

if __name__=='__main__':main()
