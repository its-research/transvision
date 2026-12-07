"""Read existing receipts and join current model identity; no numerical replay."""
from pathlib import Path
import datetime,hashlib,json
D=Path(__file__).resolve().parent;P=D.parent;R=P.parent

def pin(path,expected=None):
    path=Path(path).resolve();data=path.read_bytes();sha=hashlib.sha256(data).hexdigest()
    if expected is not None:assert sha==expected,(str(path),sha,expected)
    return {'path':str(path),'bytes':len(data),'sha256':sha},json.loads(data)

def main():
    registry_ref,registry=pin(P/'BC-six-model-reuse-and-claim-boundaries-20261031/current-six-model-registry-and-limits.json','44ee9ccaa7afdd2703e4bc5a458b4c51903e419cdb40c3cb486b38757fc69200')
    inventory_ref,inventory=pin(R/'A-fixed-baseline-existing-acceptance-inventory-current.json','11318bf362fa9fd965faa184a0620326e69a4803fedd9719454c0ce395f617d7')
    models={r['seed']:r for r in registry['current_models'] if r['dataset']=='spd'};assert set(models)=={1337,2027,3407}
    checkpoints=[]
    for seed,r in models.items():
        cp,_=pin(r['current_checkpoint']['path'],r['current_checkpoint']['sha256']);assert cp==r['current_checkpoint'];checkpoints.append(cp)
    keys=['seed','checkpoint_sha256','final_model_sha256','original_model_sha256','cache_admission_sha256','cache_manifest_sha256','schedule_sha256','independently_admitted_forward_sha256','original_frozen_runtime_source_sha256','events','rows','delivered_frames','class_counts']
    groups={};cohorts=[];all_files=[]
    for c in inventory['existing_cohorts']:
        acceptance_ref,a=pin(c['path'],c['sha256']);seed,K=a['seed'],a['K'];model=a['final_model_binding'];current=models[seed]
        assert seed==c['seed'] and K==c['K'] and a['method']=='topk'
        assert model['checkpoint_sha256']==current['current_checkpoint']['sha256'] and model['final_model_sha256']==current['model_sha256']
        assert model['rows']==current['previously_qualified_numeric_rows']
        assert a['atol']==a['rtol']==1e-8 and a['completed_sequences']==46 and a['completed_events']==7445
        for flag in ['complete_online_method_accepted','same_resource_performance_accepted','paper_performance_complete']:assert a[flag] is False
        rows={};total_events=total_rows=0
        for name,h in c['sequence_receipt_SHA'].items():
            f,r=pin(Path(c['path']).parent/name,h);all_files.append(f);sid=r['sequence_id'];ctx=r['runtime_raw_cache203_context']
            assert ctx['sequence_id']==r['fresh_state']['sequence']==sid and sid not in rows and ctx['seed']==seed
            assert ctx['checkpoint_sha256']==current['current_checkpoint']['sha256'] and ctx['final_model_sha256']==current['model_sha256']
            for field in ['original_model_sha256','index_sha256','training_byte_proof_sha256','forward_byte_proof_sha256','full_NN_numeric_completion_sha256']:assert ctx[field]==model[field]
            assert ctx['complete_original_sequence'] and ctx['original_cache_and_row_protocol_unchanged']
            assert ctx['all_203_features_and_world_state_values_bound_to_raw_cache'] and ctx['all_contexts_bound_to_exact_first_arrival_history']
            assert ctx['atol']==ctx['rtol']==1e-8 and ctx['scope']=='original supplied paired train schedule'
            assert ctx['GT_read'] is False and ctx['test_read'] is False and ctx['NN_numeric_repeated'] is False
            assert ctx['events']==ctx['original_sequence_events']==r['causal']['events']==r['fresh_state']['events']
            assert ctx['rows']==r['causal']['observations'] and r['database_sha256']==ctx['database_sha256']==r['fresh_state']['database_sha256']
            rows[sid]={'receipt':f,'context':ctx};total_events+=ctx['events'];total_rows+=ctx['rows']
        assert len(rows)==46 and total_events==7445 and total_rows==a['observations']==current['previously_qualified_numeric_rows']
        assert (seed,K) not in groups;groups[seed,K]=rows
        cohorts.append({'seed':seed,'K':K,'task_id':a['task_id'],'original_acceptance':acceptance_ref,'current_checkpoint':current['current_checkpoint'],'current_model_sha256':current['model_sha256'],'events':total_events,'rows':total_rows,'sequence_receipts':46,'original_acceptance_time':a['checked_at_utc']})
    pairs=[]
    for seed in [1337,2027,3407]:
        a,b=groups[seed,1],groups[seed,4];assert set(a)==set(b)
        for sid in sorted(a):
            x,y=a[sid]['context'],b[sid]['context'];assert all(x[k]==y[k] for k in keys),(seed,sid)
            pairs.append({'seed':seed,'sequence':sid,'Top1_receipt':a[sid]['receipt'],'K4_receipt':b[sid]['receipt'],'common_recorded_input_model_context':{k:x[k] for k in keys}})
    assert len(cohorts)==6 and len(pairs)==138 and len(all_files)==276
    result={'at':datetime.datetime.now().astimezone().isoformat(),'kind':'BC_current_model_to_existing_train_Top1_K4_source_pair_join_v1','reader':{'path':str(Path(__file__).resolve()),'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},'current_model_registry':registry_ref,'original_inventory':inventory_ref,'current_checkpoints':checkpoints,'cohorts':cohorts,'paired_sequences':pairs,'all_original_sequence_receipt_files':all_files,'compared_context_fields':keys,'cohort_count':6,'sequence_receipt_count':276,'same_input_seed_sequence_pairs':138,'three_seed_row_instances':sum(models[s]['previously_qualified_numeric_rows'] for s in models),'unique_train_sequences':46,'unique_schedule_events':7445,'same_recorded_inputs_per_seed_between_K1_and_K4':True,'current_checkpoint_and_model_match_all6':True,'all_receipt_bytes_match_original_registry':True,'reuse_decision':'Reuse these exact accepted train input/model/context scopes for same-source Top1/K4; no duplicate fit or numerical acceptance needed solely to reconnect current model registration. New formal val/test/runtime/resource repeat paths require their own complete evidence.','large_cache_or_database_payload_rehashed':False,'new_numerical_or_model_or_training_execution':False,'fresh_numerical_acceptance':False,'formal_G_H_or_I_accepted':False,'B_C_complete':False,'full_A_K_complete':False}
    output=D/'complete-existing-train-current-model-pair-join.json'
    with output.open('x') as h:json.dump(result,h,ensure_ascii=False,indent=2);h.write('\n')
    print(json.dumps({'report':str(output),'cohorts':6,'sequence_receipts':276,'same_input_pairs':138,'new_numeric_execution':False}))
if __name__=='__main__':main()
