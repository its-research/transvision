"""Small synthetic parser/source checks only; never executes the preserved real-prefix control."""
import copy,datetime,hashlib,importlib.util,json,tempfile
from pathlib import Path
P=Path(__file__).resolve().parent
path=P/'project_original_groups_storage_v2_candidate.py'
spec=importlib.util.spec_from_file_location('storage_projection_software',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
row={'kind':'persistent_exclusive_completion_teacher_shared_probe_witness_v2','raw_probe_witness_storage':'canonical_json_shared_list_chunks_v2','raw_probe_witness_recipe':m.WITNESS_RECIPE,'initial_search_witnesses':{'recipe':m.INITIAL_RECIPE},'training_trace_only':True,'offline_counterfactual_probes':True,'explicit_residual_partition':True,'residual_partition_version':1,'teacher_latency_is_not_deployment_latency':True,'sequence_id':'0000','event_id':'synthetic-control','prediction_sha256':'0'*64,'cache_ingestion':{},'allocation_trace':[{'allocation_training':{'feature_recipe':m.RECIPE,'target_recipe':m.TARGET,'future_or_gt_inputs':False,'labels_are_model_not_true_risk':True,'raw_probe_witness_recipe':m.WITNESS_RECIPE,'causal_search_context':{'synthetic':True},'candidates':[{'component':1,'features':[0.]*18,'target':0.,'model_bound_before':0.,'model_bound_after':0.,'charged_steps':1,'probe_witness':{'recipe':m.WITNESS_RECIPE,'component':1,'before_sha256':'a'*64,'after_sha256':'b'*64}}]}}]}
checks=[]
with tempfile.TemporaryDirectory(prefix='synthetic-source-control-',dir=P) as directory:
    audit=Path(directory)/'audit.jsonl'
    def evaluate(value,mode):
        audit.write_text(json.dumps(value)+'\n')
        function,_,_=m.build(mode)
        result=function(audit)
        return [('0000',r) for r in result['0000']] if mode=='materialized' else list(result)
    a=evaluate(row,'materialized');b=evaluate(row,'stream');assert a==b and len(a)==1 and a[0][1]=={'features':[[0.]*18],'targets':[0.]}
    checks.append({'case':'original_group_projection_equals_stream_projection','passed':True})
    variants=[]
    changed=copy.deepcopy(row);changed['raw_probe_witness_storage']='unqualified';variants.append(('unknown_storage_format',changed))
    changed=copy.deepcopy(row);changed['kind']='unknown';variants.append(('unknown_audit_kind',changed))
    changed=copy.deepcopy(row);changed['allocation_trace'][0]['allocation_training']['future_or_gt_inputs']=True;variants.append(('GT_or_future_input',changed))
    changed=copy.deepcopy(row);changed['allocation_trace'][0]['allocation_training']['candidates'][0]['target']=2.;variants.append(('invalid_target_range',changed))
    changed=copy.deepcopy(row);changed['initial_search_witnesses']['recipe']='unknown';variants.append(('wrong_initial_recipe',changed))
    for name,value in variants:
        for mode in ['materialized','stream']:
            try:
                evaluate(value,mode)
                raise RuntimeError('invalid input passed: '+name+'/'+mode)
            except (AssertionError,ValueError):
                checks.append({'case':name,'mode':mode,'rejected':True})
try:
    m.require_preserved_prefix(m.B/'teacher-hotpath-candidate-v2-20261022/readback/results/original/audit.jsonl','0'*64)
    raise RuntimeError('wrong real-prefix digest admitted')
except AssertionError:
    checks.append({'case':'unbound_real_prefix_digest','rejected_before_projection':True})
result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'synthetic_checks':checks,'real_prefix_control_executed':False,'teacher_or_model_rerun':False,'training_started':False,'real_prefix_retry_authorized_by_this_check':False}
out=P/'storage-v2-software-checks.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'synthetic_source_checks_passed':len(checks),'real_prefix_control_executed':False}))
