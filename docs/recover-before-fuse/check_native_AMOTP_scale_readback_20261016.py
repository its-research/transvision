from pathlib import Path
import ast,json,hashlib,io,datetime
p=Path('/Users/lbin/transvision/docs/recover-before-fuse');prior=json.loads((p/'V2V-native-AMOTP-semantics-source-audit-20261012.json').read_text());source=Path(prior['source']);raw=source.read_bytes();pin=hashlib.sha256(raw).hexdigest();assert pin==prior['sha256'];tree=ast.parse(raw,filename=str(source));nodes=[]
for node in tree.body:
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='num_sample_pts' for t in node.targets):nodes.append(node)
 if isinstance(node,ast.ClassDef) and node.name=='stat':nodes.append(node)
assert len(nodes)==2;namespace={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
assert namespace['num_sample_pts']==41.0
cases=[]
for name,values,expected in [('forty_perfect_IoU_samples',[1.0]*40,1.0),('forty_half_IoU_samples',[.5]*40,.5),('one_available_perfect_sample',[1.0],.025),('forty_zero_samples',[0.0]*40,0.0)]:
 stream=io.StringIO();meter=namespace['stat']('synthetic-semantics-only','Car','',stream,True)
 for value in values:meter.update({'mota':0.,'motp':value,'F1':0.,'precision':0.,'fp':0,'fn':0,'sMOTA':0.,'recall':0.})
 meter.output();assert meter.amotp==expected;printed=meter.print_summary();assert f'{expected:.4f}' in printed
 cases.append({'case':name,'samples_updated':len(values),'raw_AMOTP':meter.amotp,'expected_raw_AMOTP':expected,'exact_original_stat_methods_executed':True})
wrapper=p.parents[1]/'tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py'
# p=/repo/docs/recover-before-fuse; parents[1] is repo.
assert wrapper.is_file();wtree=ast.parse(wrapper.read_bytes());pins=next(ast.literal_eval(n.value) for n in wtree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCE_HASHES' for t in n.targets));assert pins['AB3DMOT/scripts/KITTI/evaluate.py']==pin
report={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'native_AMOTP_scale_and_fixed_denominator_source_bound_readback_passed','source':str(source),'source_sha256':pin,'native_source_matches_current_wrapper_pin':True,'wrapper_sha256':hashlib.sha256(wrapper.read_bytes()).hexdigest(),'unit':'dimensionless mean3D IoU precision','raw_scale':'fraction; perfect40-threshold aggregate is1.0, not100','direction':'higher_is_better','original_recall_denominator':40,'summary_print_scaling':'original print_summary formats raw fraction with4decimals; no100 multiplier','return_scaling':'original evaluate returns stat_meter.amotp directly at source line1259','source_support_lines':{'cost_is_one_minus_IoU':588,'accumulate_IoU':627,'mean_IoU_at_threshold':936,'aggregate_fixed_denominator':1108,'summary_raw_fraction':1116,'return_raw_AMOTP':1259},'cases':cases,'scientific_acceptance':False,'new_prediction_evaluated':False,'matching_or_IoU_rerun':False,'full_K_acceptance':False,'scope':'exact original aggregation class and static source-locked matching/return semantics only; reuse existing matching fixture qualification, not a formal experiment metric','remaining':['Full protocol-matched predictions and per-sequence independent metrics','Three learned seeds and paired10000 sequence-cluster bootstrap recomputing native matched-score thresholds per draw','Formal tables and conclusions']}
f=p/'V2V-native-AMOTP-scale-readback-20261016.json';assert not f.exists();f.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'path':str(f),'cases':cases,'source_sha256':pin}))
