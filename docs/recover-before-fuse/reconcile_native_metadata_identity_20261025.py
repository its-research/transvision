"""Bind available metadata evidence without executing pickle payloads."""
from pathlib import Path
import datetime,hashlib,json
B=Path('/Volumes/Data/test/recover-before-fuse')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for z in iter(lambda:f.read(4*1024**2),b''):h.update(z)
 return h.hexdigest()
def pin(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
pf=B/'native-protocol-fingerprints-20261025/parser-v2/protocol-fingerprints.json'
v=json.loads(pf.read_text());binding=next(Path(x['path']) for x in v['source_pins'] if x['path'].endswith('/full-native-cooperative-staged-binding.json'))
assert sha(binding)==next(x['sha256'] for x in v['source_pins'] if x['path']==str(binding))
d=json.loads(binding.read_text());key=next(k for k in d['metadata_files'] if '/CoopTrack/cooperative/' in k and k.endswith('/spd_infos_temporal_val.pkl'));expected=d['metadata_files'][key]
r=B/'artifacts/rbf-CoopTrack-exact-mmdetection3d-native-source-20261006T232725831265Z'
root=r/'original-native-SparseCoop-67-train-val-metadata-conversion-inputs/CPU-original-native-67-conversion-results-resume-v3/independent-full-byte-readback'
candidates=[]
for rel in ['native-infos/cooperative/spd_infos_temporal_val.pkl','before-author-velocity-update/cooperative/spd_infos_temporal_val.pkl']:
 p=root/rel;q=pin(p);q['matches_actual_CoopTrack_runtime_input']=q['bytes']==expected['bytes'] and q['sha256']==expected['sha256'];assert not q['matches_actual_CoopTrack_runtime_input'];candidates.append(q)
old=r/'original-native-val-metadata-conversion-inputs'
conversion=old/'CPU-original-native-metadata-conversion-complete-process-and-byte-readback.json'
c=json.loads(conversion.read_text());assert c['generated_files'][key]==expected
kin=old/'all-author-native-interpolation-velocity-and-forecast-GT-independent-readback-v3.json'
k=json.loads(kin.read_text());assert k['tolerance']==1e-8 and k['methods']['CoopTrack']['cooperative']['frames']==3316
assert k['forecasting_contains_future_GT_and_is_not_a_causal_prediction_input_qualification']
frame=old/'all-two-author-native-frame-selection-original-GT-geometry-and-JSON-graph-independent-readback-v3.json'
f=json.loads(frame.read_text());assert f['methods']['CoopTrack']['cooperative']['frames']==3316
out=B/'native-protocol-fingerprints-20261025/actual-infos-identity-review';out.mkdir(exist_ok=False)
report={'checked_at':datetime.datetime.now().astimezone().isoformat(),'runtime_binding':pin(binding),'actual_input_relative_path':key,'actual_input_expected':expected,'available_candidates_rejected':candidates,'conversion_receipt_matches_runtime_input_identity':True,'conversion_receipt':pin(conversion),'existing_independent_GT_kinematics':{'receipt':pin(kin),'cooperative':k['methods']['CoopTrack']['cooperative'],'new_numeric_rerun':False},'existing_independent_frame_graph':{'receipt':pin(frame),'cooperative':f['methods']['CoopTrack']['cooperative']},'scope':{'actual_model_infos_bytes_recovered_this_review':False,'actual_model_infos_clock_values_newly_verified':False,'native_evaluation_sample_clock_already_verified_separately':True,'SparseCoop_infos_substitution_allowed':False,'GT_forecast_fields_do_not_qualify_causal_prediction_inputs':True,'accepted_native_metrics_invalidated_by_this_review':False,'author_private_training_records_added_as_new_gate':False,'full_J_complete':False,'model_or_teacher_modified':False},'next_action':'Locate the original CoopTrack infos bytes with exact runtime size/SHA; inspect timestamp fields without executing pickle reducers. Preserve previously accepted native metrics and distinguish model, evaluation, and metric-unit clocks.'}
(out/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
(out/'source.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({'report':str(out/'review.json'),'sha256':sha(out/'review.json'),'rejected_candidates':len(candidates),'runtime_infos_identity_bound_to_conversion':True}))
