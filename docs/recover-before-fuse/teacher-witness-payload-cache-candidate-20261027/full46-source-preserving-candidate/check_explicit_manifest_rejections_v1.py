from pathlib import Path
import sys,json,copy,datetime
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/explicit-verification-chain-v1');sys.path.insert(0,str(P))
import run_mixed_teacher_numeric as d
m=json.loads((P/'candidate-input-manifest.json').read_bytes());out=P/'manifest-tamper-controls';out.mkdir(exist_ok=False)
cases=[('changed_producer_plan',lambda x:x['published_plan'].__setitem__('seed',1337)),('removed_sequence',lambda x:x['rows'].pop()),('changed_original_source_inventory',lambda x:x['source_bindings']['frozen_runtime_files'].__setitem__('runtime/independent-storage-v2/oracle.py','0'*64)),('spoof_candidate_entry',lambda x:x['verification_source_chain'].__setitem__('candidate_entry_sha256',d.ORIGINAL_ENTRY_SHA)),('spoof_candidate_reader',lambda x:x['verification_source_chain'].__setitem__('candidate_reader_sha256','0'*64)),('wrong_effective_inventory',lambda x:x['verification_source_chain']['effective_runtime_files'].__setitem__('runtime/independent-storage-v2/oracle.py','0'*64)),('unbound_actual_driver',lambda x:x['driver_pins'].__setitem__('run_mixed_teacher_numeric.py','0'*64)),('unbound_actual_join',lambda x:x['verification_source_chain']['source_files'].__setitem__('join_mixed_teacher_numeric.py','0'*64))]
checks=[]
for name,change in cases:
 x=copy.deepcopy(m);change(x);p=out/(name+'.json');p.write_text(json.dumps(x,indent=2)+'\n')
 try:d.read_manifest(p,d.sha(p))
 except AssertionError:checks.append({'case':name,'rejected':True,'mutated_manifest_SHA256':d.sha(p)})
 else:raise AssertionError('unexpected acceptance: '+name)
r={'at':datetime.datetime.now().astimezone().isoformat(),'all_rejected':True,'cases':checks,'real_original_input_fields_used':True,'numerical_execution':False,'teacher_modified':False,'deployment_ready':False}
(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'all_rejected':True,'cases':len(checks),'numerical_execution':False}))
