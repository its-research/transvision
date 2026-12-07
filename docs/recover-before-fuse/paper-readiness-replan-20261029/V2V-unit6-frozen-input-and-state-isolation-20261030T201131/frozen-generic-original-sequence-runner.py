"""Original V2V replay per complete sequence; defaults to admission only.
Full nominal schedule is admitted before selecting a byte-bound sequence.
No changed budgets, no automatic retries, no numerical acceptance claim.
"""
import argparse,hashlib,json,pathlib,sys,datetime
P=pathlib.Path

def sha(p):
 h=hashlib.sha256()
 with P(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['runtime','runtime-manifest','runtime-manifest-sha256','units','units-sha256','inputs','device','output']:p.add_argument('--'+name,required=True)
 p.add_argument('--unit-index',required=True,type=int);p.add_argument('--execute',action='store_true');a=p.parse_args()
 assert not sys.flags.optimize
 assert sha(a.units)==a.units_sha256 and sha(a.runtime_manifest)==a.runtime_manifest_sha256
 units=json.loads(P(a.units).read_bytes());assert len(units['units'])==81 and units['complete_original_coverage'];u=units['units'][a.unit_index];root=P(a.runtime).resolve();manifest=json.loads(P(a.runtime_manifest).read_bytes())
 def verify_sources():
  for name,r in manifest['sources'].items():assert sha(root/name)==r['sha256']
 verify_sources();sys.path.insert(0,str(root))
 from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
 from transvision.models.event_track_v2x.paper_protocol import PaperProtocol
 from transvision.models.event_track_v2x.paper_nominal_admission import validate
 from transvision.models.event_track_v2x.paper_evaluation_policy import require_vehicle_binding,vehicle_binding
 from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
 from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
 from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
 from transvision.models.event_track_v2x.paper_runtime_selection import runtime
 base=P(a.inputs)/f"seed{u['seed']}";case=json.loads((base/'deployment-plan.json').read_bytes())['cases'][u['case_index']];pins=case['original_bindings']
 schedule=base/case['schedule'];configfile=base/case['configuration'];assert sha(schedule)==u['full_schedule_sha256']==pins['schedule']['sha256'];assert sha(configfile)==u['configuration_sha256']==pins['configuration']['sha256']
 config=json.loads(configfile.read_bytes());assert config['allocation']=='bound' and config.get('history_features',True)
 lines=schedule.read_bytes().splitlines(keepends=True);events=[json.loads(x) for x in lines];assert len(events)==1993
 selected=[i for i,e in enumerate(events) if e['sequence_id']==u['sequence_id']];assert selected==u['event_indices'] and len(selected)==u['events'];assert hashlib.sha256(b''.join(lines[i] for i in selected)).hexdigest()==u['partition_original_bytes_sha256']
 cache=NativePaperCache(base/'cache',u['cache_manifest_sha256']);producer=json.loads(cache.manifest_json);assert not producer.get('fixture',False);require_vehicle_binding(producer['producer'])
 nominal=validate(cache,events,config,base/case['nominal_admission'],pins['nominal_admission']['sha256'])
 protocol=PaperProtocol('v2v4real','official_test',evaluation_class='vehicle');scorer,ck=load_identity_checkpoint(base/'checkpoint',u['checkpoint_sha256'],config=PaperForestTrackingConfig(**config['state']),device=a.device)
 assert ck['dataset']=='v2v4real' and ck['seed']==u['seed'] and ck['fixture'] is False and ck['frozen_cache_identity']==frozen_cache_identity(cache)
 binding=dict(candidate_protocol=protocol.candidates,dataset='v2v4real',fit_split='train',checkpoint_sha256=u['checkpoint_sha256'],model_sha256=ck['model_sha256'],seed=ck['seed'],frozen_cache_identity=ck['frozen_cache_identity'],nominal_schedule_binding=nominal);binding.update(vehicle_binding())
 out=P(a.output).absolute();assert not out.exists() and not any(x.is_symlink() for x in (out,*out.parents));out.mkdir(parents=True)
 report=dict(at=datetime.datetime.now().astimezone().isoformat(),unit=u,entry_sha256=sha(__file__),units_sha256=a.units_sha256,runtime_manifest_sha256=a.runtime_manifest_sha256,original_full_nominal_passed=True,admission_only=not a.execute,full_dataset_accepted=False,independent_semantic_accepted=False)
 (out/'admission.json').write_text(json.dumps(report,indent=2)+'\n')
 if a.execute:
  import torch
  with torch.inference_mode():result=runtime(config).replay(cache,[events[i] for i in selected],out/'replay',protocol=protocol,configuration=config,scorer=scorer,model_binding=binding,allocation_policy=None,fixture=False)
  (out/'runtime-result.json').write_text(json.dumps(result,indent=2)+'\n')
 verify_sources();assert sha(a.units)==a.units_sha256 and sha(a.runtime_manifest)==a.runtime_manifest_sha256;assert sha(schedule)==u['full_schedule_sha256'] and sha(configfile)==u['configuration_sha256']
 print(json.dumps(dict(seed=u['seed'],sequence_id=u['sequence_id'],events=u['events'],admission_only=not a.execute,full_dataset_accepted=False)))
if __name__=='__main__':main()
