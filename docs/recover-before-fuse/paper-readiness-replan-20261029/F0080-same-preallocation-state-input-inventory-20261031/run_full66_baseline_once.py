"""Authorized independent baseline of all66 prepared steps, not a recovery-off experiment."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,sys,time,traceback
P=Path(__file__).resolve().parent
INPUT_SHA='7e1ec70efbe91c3340c683582984f3ad8a2e5cf1141a371cfe47d0251077c0f6'
PINS_SHA='9abd8808702413ffc287a878c4cf7fb603baff297ba089b297665d335f2722f5'
EXPECTED_PY='/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'
def ref(f):
 f=Path(f);b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load_pin(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())
def save(f,v):
 with f.open('x') as out:json.dump(v,out,ensure_ascii=False,indent=2);out.write('\n')
def validate_authority(a,entry_SHA):
 assert a['approved'] is True and a['direct_human_reply_received'] is True
 assert a['scope']=='F0080_complete66_preallocation_independent_baseline_once'
 assert a['entry_SHA']==entry_SHA and a['input_manifest_SHA']==INPUT_SHA and a['oracle_pins_SHA']==PINS_SHA
 assert a['execution_count']==1 and a['sequence']=='0080' and a['seed']==1337 and a['event_ordinal']==10
 assert a['allocation_steps']==66 and a['candidate_labels']==396 and a['components']==7
 assert a['semantic_ATOL_RTOL']==[1e-8,1e-8] and a['factor_tolerance_inherited_only']==[1e-4,1e-4]
 for k in ('independent_search_and_action_baseline_only','no_counterfactual_GT_or_model_execution','preserve_current_processes_and_sources','no_new_CPU_RAM_thread_affinity_GPU_limits'):assert a[k] is True
 assert a['automatic_retry'] is False

def numerical_baseline(manifest,modules):
    trajectory=modules['trajectory'];numeric=trajectory.numeric;action=modules['action_capacity']
    assert numeric.ATOL==numeric.RTOL==action.ATOL==action.RTOL==1e-8
    audit=load_pin(manifest['original_full66_audit']);context=load_pin(manifest['same_preallocation_context']);config=context['original_config']
    first=context['first_allocation_context'];clock=first['decision_us'];indices=audit['decision_indices']
    assert len(audit['allocation_trace'])==66 and config['state']['expansion_budget']==256 and config['state']['paper_action_budget']==4096
    raw={key:Path(pin['path']).read_bytes() for key,pin in manifest['snapshot_objects'].items()}
    def witness(key):
        b=raw[key];assert hashlib.sha256(b).hexdigest()==key
        return json.loads(b)
    live=sorted(int(c) for c in context['initial_search_witnesses']['components'])
    assert len(live)==7 and set(map(str,live))==set(first['components'])
    states={c:witness(context['initial_search_witnesses']['components'][str(c)]) for c in live}
    trees={c:numeric.snapshot(states[c]) for c in live}
    full_prefixes={int(c):load_pin(pin) for c,pin in manifest['final_committed_prefixes'].items()}
    summaries={v['component']:v for v in audit['components']};assert set(summaries)==set(live)
    memberships={c:first['components'][str(c)]['members'] for c in live}
    scopes={c:first['scope_by_component'][str(c)] for c in live}
    assert sorted(g for values in memberships.values() for g in values)==list(range(audit['observation_count']))
    assert all(scopes[c]==[i for i,g in enumerate(memberships[c]) if g in indices] for c in live)
    proposals={c:list(context['initial_search_witnesses']['proposals'][str(c)]) for c in live}
    bases={c:set(context['initial_search_witnesses']['completion_bases'][str(c)]) for c in live}
    prefix_total=first['global_prefix_count'];frontier_total=first['global_frontier_count']
    assert prefix_total==sum(v['prefix_count'] for v in context['initial_search_witnesses']['catalog'])
    assert frontier_total==sum(len(v['frontier']) for v in states.values())
    previous={v['component']:dict(prefix_count=v['prefix_count']) for v in context['initial_search_witnesses']['catalog'] if not v['live']}
    eligible=trajectory.eligible;maximum=0.;labels=selections=selected_steps=0
    remaining,blocked=config['state']['expansion_budget'],set()
    spent,proposed=dict.fromkeys(live,0),dict.fromkeys(live,0)
    for selection in audit['allocation_trace']:
        training = selection['allocation_training']
        assert training['feature_recipe'] == numeric.FEATURE_RECIPE and training['target_recipe'] == numeric.TARGET_RECIPE
        assert training['labels_are_model_not_true_risk'] and not training['future_or_gt_inputs']
        assert training['behavior'] == 'weighted_eta_deterministic'
        context = training['causal_search_context']
        assert context['decision_us'] == clock and context['remaining'] == remaining
        assert context['global_prefix_count'] == prefix_total and context['global_frontier_count'] == frontier_total
        assert context['scope_by_component'] == {str(c): scopes[c] for c in live}
        assert set(context['components']) == {str(c) for c in live}
        for c in live:
            expected = dict(nodes=states[c]['nodes'], prefix_count=states[c]['prefix_count'],
                            frontier_count=len(states[c]['frontier']), members=memberships[c],
                            loss_weight=len(scopes[c]) / len(indices) if indices else 0.,
                            proposal_handles=proposals[c], completion_bases=sorted(bases[c]))
            assert context['components'][str(c)] == expected, 'current all-live search context mismatch'
        candidates = eligible(states, trees, scopes, blocked)
        records = training['candidates']
        assert [r['component'] for r in records] == candidates and remaining > 0, 'teacher omitted or added eligible candidate'
        chosen = min(candidates, key=lambda c: (-len(scopes[c]) / len(indices) * numeric.mass(states[c], trees[c])[-1], c))
        assert selection['component'] == chosen, 'teacher behavior priority changed'
        checked, after_states = {}, {}
        for record in records:
            c = record['component']
            before = witness(record['probe_witness']['before_sha256'])
            assert before == states[c], 'probe before-state discontinuity'
            result = numeric.verify_candidate(record, context, config, witness)
            maximum = max(maximum, result['max_abs_error'])
            checked[c] = result
            after_states[c] = witness(record['probe_witness']['after_sha256'])
            labels += 1
        done = checked[chosen]['charged_steps']
        assert done == selection['charged_search_steps'] and 0 <= done <= remaining
        maximum = max(maximum, numeric.close(selection['weighted_eta_before'],
                                            len(scopes[chosen]) / len(indices) * numeric.mass(states[chosen], trees[chosen])[-1]))
        old = states[chosen]
        value = after_states[chosen]
        assert value['prefixes'] == full_prefixes[chosen][:value['prefix_count']], 'selected actual operation lacks immutable committed prefix binding'
        prefix_total += value['prefix_count'] - old['prefix_count']
        frontier_total += len(value['frontier']) - len(old['frontier'])
        states[chosen], trees[chosen] = value, numeric.snapshot(value)
        maximum = max(maximum, numeric.close(selection['eta_after'], numeric.mass(value, trees[chosen])[-1]))
        record = next(r for r in records if r['component'] == chosen)
        assert selection['work_kind'] == record['operation']['kind']
        h = record['operation']['base']
        if h is not None:
            proposals[chosen].remove(h)
            proposed[chosen] += done
        else:
            spent[chosen] += done
        remaining -= done
        if not done:
            blocked.add(chosen)
        selected_steps += done
        selections += 1
    assert remaining == 0 or not eligible(states, trees, scopes, blocked), 'allocation stopped with available work'
    assert audit['search_steps'] == config['state']['expansion_budget'] - remaining
    assert audit['total_frontier'] == frontier_total
    for c in live:
        value, tree, s = states[c], trees[c], summaries[c]
        assert sorted(r['handle'] for r in s['active']) == value['active']
        assert [r['handle'] for r in s['frontier']] == value['frontier']
        assert s['expansions'] == spent[c] and s['proposal_steps'] == proposed[c]
        # Final action decoding can materialize only its chosen legal path.
        full = dict(value, prefixes=full_prefixes[c][:s['prefix_nodes']], prefix_count=s['prefix_nodes'])
        final_tree = numeric.snapshot(full)
        output = s['output_handle']
        choices = numeric.path_choices(final_tree, output)
        assert len(choices) == value['nodes'] and final_tree.p[output][7] == s['output_sha256']
        children = {(r[1], r[3]): r[0] for r in value['prefixes'] if r[0]}
        count, h = value['prefix_count'], 0
        for p in choices:
            if (h, p) not in children:
                r = full['prefixes'][count]
                assert r[0] == count and r[1] == h and r[3] == p
                children[h, p] = count
                count += 1
            h = children[h, p]
        assert h == output and count == full['prefix_count'], 'unaccounted final action branches'
        assert s['decision']['action_materialization_prefixes'] == count - value['prefix_count']
        previous[c] = dict(full, output=output)
    assert audit['total_prefix_nodes'] == sum(v['prefix_count'] for v in previous.values())
    assert audit['priority_feature_rows'] == sum(len(s['allocation_training']['candidates']) for s in audit['allocation_trace'])
    assert selections==66 and labels==396 and selected_steps==256
    action_remaining=config['state']['paper_action_budget'];action_reports={}
    for c in live:
        v=previous[c];tree=numeric.snapshot(v);summary=summaries[c]
        support=tuple(tuple(p for p,w in row) for row in tree.factors)
        prefix_index={r[0]:(r[1],r[2],r[3]) for r in v['prefixes']}
        report=action.verify_summary(summary,support,tree.slots,prefix_index,action_remaining,config['state']['paper_action_frontier'],summary['eta_upper'],config['max_decision_nodes'])
        maximum=max(maximum,report['max_abs_error']);action_remaining-=report['action_search_steps'];assert action_remaining>=0
        action_reports[str(c)]=report
    assert config['state']['paper_action_budget']-action_remaining==audit['action_search_steps']
    assert summaries[41]['output_handle']==667
    return dict(allocation_steps=selections,candidate_labels=labels,features_per_label=18,independent_charged_search_steps=selected_steps,components=len(live),action_reports=action_reports,independent_action_search_steps=config['state']['paper_action_budget']-action_remaining,max_abs_error=maximum,ATOL=1e-8,RTOL=1e-8,original66_step_loop_and_tail_AST_unchanged=True,all_recorded_candidate_operations_features_targets_and_selected_prefixes_verified=True,all7_final_action_roots_verified_with_original_capacity_oracle=True,conditional9D_states_or_emitted_geometry_not_recomputed=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);a=ap.parse_args()
    assert ref(a.authorization)['sha256']==a.authorization_sha256
    authority=json.loads(a.authorization.read_bytes());validate_authority(authority,ref(Path(__file__))['sha256'])
    out=P/'baseline-once';out.mkdir(exist_ok=False);started=datetime.datetime.now().astimezone().isoformat();wall=time.monotonic();cpu=time.process_time()
    save(out/'actual-start.json',dict(at=started,PID=os.getpid(),entry=ref(Path(__file__)),authorization=ref(a.authorization),automatic_retry=False))
    try:
        assert str(Path(sys.executable).absolute())==EXPECTED_PY
        assert ref(P/'complete66-source-input-manifest.json')['sha256']==INPUT_SHA
        assert ref(P/'baseline-original-oracle-pins.json')['sha256']==PINS_SHA
        manifest=json.loads((P/'complete66-source-input-manifest.json').read_bytes());pins=json.loads((P/'baseline-original-oracle-pins.json').read_bytes())
        assert manifest['selected_allocation_steps']==66 and manifest['recorded_candidate_labels']==396 and manifest['unique_snapshot_objects']==79
        for name in ('source_inventory','same_preallocation_context','original_full66_audit','original_event_prediction','prior_event_audit','qualified_source_lineage'):load_pin(manifest[name])
        for key,pin in manifest['snapshot_objects'].items():assert ref(pin['path'])==pin and pin['sha256']==key
        for pin in manifest['final_committed_prefixes'].values():load_pin(pin)
        for pin in pins.values():assert ref(pin['path'])==pin
        modules={}
        for name in ('trajectory','action_capacity'):
            spec=importlib.util.spec_from_file_location('pinned_original_baseline_'+name,pins[name]['path']);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);modules[name]=m
        assert ref(modules['trajectory'].numeric.__file__)==pins['numeric']
        result=numerical_baseline(manifest,modules)
        save(out/'baseline-result.json',dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_all66_original_independent_preallocation_baseline_v1',input_manifest=ref(P/'complete66-source-input-manifest.json'),original_oracles=ref(P/'baseline-original-oracle-pins.json'),result=result,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,new_counterfactual_or_GT_or_model_execution=False,full_F_H_I_K_A_K_complete=False))
        save(out/'actual-exit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=0,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,automatic_retry=False))
        print(json.dumps(dict(path=str(out/'baseline-result.json'),result=result,wall_seconds=time.monotonic()-wall)),flush=True)
    except BaseException as e:
        save(out/'failure.json',dict(at=datetime.datetime.now().astimezone().isoformat(),error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),sources_and_existing_tasks_preserved=True,automatic_retry=False))
        save(out/'actual-exit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=1,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,automatic_retry=False))
        raise
if __name__=='__main__':main()
