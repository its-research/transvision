"""Paper-described native protocol only, not executable/config/weight qualification."""
from pathlib import Path
from html.parser import HTMLParser
import copy,datetime,hashlib,json
P=Path(__file__).resolve().parent
URL='https://arxiv.org/html/2604.09206v1'
HTML_SHA='3a987c7772704937f8f17f4e516c1cc525f5d8461c7a8291eb436106f042a622'
def ref(p):
 p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
class SectionParser(HTMLParser):
 def __init__(self):super().__init__();self.stack=[];self.parts={};self.github_links=set()
 def handle_starttag(self,t,a):
  a=dict(a)
  if t=='section':self.stack.append(a.get('id'))
  if t=='a' and 'github.com/' in a.get('href',''):self.github_links.add(a['href'])
 def handle_endtag(self,t):
  if t=='section':self.stack.pop()
 def handle_data(self,d):
  for key in self.stack:
   if key in ['S4.SS1','S4.SS2']:self.parts.setdefault(key,[]).append(d)
def source_sections():
 raw=(P/'arxiv-2604.09206v1.html').read_bytes();assert hashlib.sha256(raw).hexdigest()==HTML_SHA
 p=SectionParser();p.feed(raw.decode());sections={k:' '.join(' '.join(v).split()) for k,v in p.parts.items()}
 assert set(sections)=={'S4.SS1','S4.SS2'}
 for key,value in sections.items():assert (P/(key+'-text.txt')).read_text()==value+'\n'
 return sections,p.github_links
s,links=source_sections()
# Assert exact section-local claims before recording compact typed values.
for phrase in ['official data splits and protocol of the CVPR 2025 challenge','50 meters to 150 meters','50 meters to 100 meters','car','Average Precision','Average Multi-Object Tracking Accuracy','Bytes Per Second','Frames Per Second']:assert phrase in s['S4.SS1']
for phrase in ['ResNet50','900 queries','at most 40','4 iterative refinement layers','48 epochs','24 epochs','AdamW','batch size of 16','weight decay of 0.01','2\\times 10^{-4}','cosine annealing','960\\times 540','800\\times 448','four NVIDIA 3090 GPUs']:assert phrase in s['S4.SS2']
expected=dict(kind='paper_stated_native_protocol_not_runtime_qualification_v1',paper_version='arXiv:2604.09206v1',primary_URL=URL,paper_source=ref(P/'arxiv-2604.09206v1.html'),section_evidence={k:ref(P/(k+'-text.txt')) for k in s},architecture=dict(backbone='ResNet50',pretraining='ImageNet',static_queries=900,maximum_dynamic_queries=40,CAA_refinement_layers=4),training=dict(single_agent_epochs=48,cooperative_finetune_epochs=24,optimizer='AdamW',global_batch=16,weight_decay=.01,initial_learning_rate=.0002,schedule='cosine',paper_reported_GPUs=4,paper_reported_GPU='RTX3090'),evaluation=dict(V2X_Seq=dict(class_name='car',stated_protocol='official CVPR2025 challenge',radial_horizon_m=150,resized_image_WH=[960,540]),Griffin_25m=dict(class_name='car',stated_protocol='official dataset protocol',radial_horizon_m=100,resized_image_WH=[800,448]),reported_metric_names=['AP','AMOTA','BPS','FPS']),unknown_until_actual_assets=dict(author_implementation_version=None,checkpoint_files_and_SHA=None,precise_split_member_list=None,frequency_Hz=None,full_3D_ROI_bounds=None,padding_and_actual_tensor_shape=None,per_GPU_batch_distribution=None,worker_and_prefetch_settings=None,software_lock=None,native_evaluator_code_and_units=None),scope=dict(actual_implementation_or_checkpoint_verified=False,native_prediction_or_metrics_qualified=False,full_training_admitted=False,paper_performance_numbers_copied=False,paper_contract_is_not_SparseCoop_8rank_configuration=True,paper_resize_is_not_proof_of_unpadded_tensor_shape=True,paper_or_search_absence_does_not_prove_assets_do_not_exist=True,author_contact_sent=False,live_process_changes=0))

def validate(contract):
 # No unknown runtime settings may be filled from a different native method.
 assert contract==expected
 assert all(x is None for x in contract['unknown_until_actual_assets'].values())
 assert not contract['scope']['native_prediction_or_metrics_qualified']
 assert not contract['scope']['actual_implementation_or_checkpoint_verified']
 return True
checks=[]
def run(name,c,reject=False):
 try:validate(c)
 except (AssertionError,KeyError):
  if not reject:raise
 else:
  if reject:raise AssertionError('invalid protocol promotion accepted')
 checks.append(dict(name=name,passed=True))
run('exact_versioned_paper_fields_only',expected)
mutations=[('no_global_batch48_from_SparseCoop',('training','global_batch'),48),('no_8GPU_from_SparseCoop',('training','paper_reported_GPUs'),8),('no_800epoch_from_SparseCoop',('training','single_agent_epochs'),800),('no_50m_from_mechanism_table',('evaluation','V2X_Seq','radial_horizon_m'),50),('no_544tensor_inferred_from_resize',('unknown_until_actual_assets','padding_and_actual_tensor_shape'),[544,960]),('no_frequency_inferred_from_SparseCoop',('unknown_until_actual_assets','frequency_Hz'),2),('no_split_guessed',('unknown_until_actual_assets','precise_split_member_list'),['val']),('no_native_qualification_from_paper',('scope','native_prediction_or_metrics_qualified'),True),('no_checkpoint_identity_from_citation',('scope','actual_implementation_or_checkpoint_verified'),True),('no_model_run_from_protocol',('scope','full_training_admitted'),True)]
for name,keys,value in mutations:
 bad=copy.deepcopy(expected);target=bad
 for key in keys[:-1]:target=target[key]
 target[keys[-1]]=value;run(name,bad,True)
contract=P/'paper-stated-native-protocol.json'
with contract.open('x') as f:json.dump(expected,f,indent=2);f.write('\n')
report=dict(at=datetime.datetime.now().astimezone().isoformat(),primary_URL=URL,source=ref(P/'arxiv-2604.09206v1.html'),protocol=ref(contract),checks=checks,all_checks_passed=True,GitHub_links_in_paper_HTML=sorted(links),observed_GitHub_links_are_rendering_feedback_not_author_implementation=all(any(x in link for x in ['arXiv/html_feedback','brucemiller/LaTeXML']) for link in links),source_scope='Only author paper sections4.1/4.2; actual repository/checkpoint/config/evaluator still missing. No exhaustive absence claim.',new_scientific_acceptance=False,model_or_metric_execution=False,teacher_or_other_live_tasks_changed=False)
(P/'paper-protocol-source-and-scope-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(checks=len(checks),all_passed=True,native_runtime_qualified=False,protocol=str(contract))))
