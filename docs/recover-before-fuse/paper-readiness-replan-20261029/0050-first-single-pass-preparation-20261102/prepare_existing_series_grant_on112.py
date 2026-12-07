"""Metadata byte transport only on Mac; source/authority/software controls run on112."""
from pathlib import Path
import subprocess, json, shlex
P=Path(__file__).absolute().parent.parent
H=P/'teacher1337-rank1-portable-full-entry-preparation-20261031/sequence0050'
OUT=Path(__file__).absolute().parent
paths={'parent':P/'teacher1337-series-direct-authorization-20261030T130246/direct-human-series-approval.json','controller':OUT/'control_first0050_single_pass_once.py','manifest':H/'candidate-stage-manifest.json','contract':H/'first0050-complete-cache-candidate-contract.json','canonical':P/'canonical-source-rank1-first-once-20261101/stream-complete.json','complete':P/'canonical-source-rank1-first-once-20261101/complete-source-only.json'}
code=r'''
import sys,json,hashlib,datetime,copy
p=json.load(sys.stdin);h=lambda s:hashlib.sha256(s.encode()).hexdigest()
assert h(p['parent'])=='cff87e1d778160b0d48c5163e6513f819822adcaddcd06c2383dcda0dd48f415'
assert h(p['canonical'])=='122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'
a=json.loads(p['parent']);c=json.loads(p['contract']);m=json.loads(p['manifest']);s=json.loads(p['canonical']);done=json.loads(p['complete'])
assert a['approved'] is True and a['actual_human_message']=='该系列任务全部批准'
slot=next(x for x in a['slots'] if x['sequence']=='0050')
assert slot['execution_count']==slot['source_staging_count']==slot['source_preflight_count']==1
assert done['all_original_archive_and_member_SHA_verified'] and done['registered_artifact_before_after_unchanged']
assert c['sequence_id']=='0050' and c['expected_events']==slot['events']==169
assert c['expected_factor_rows']==slot['factor_rows']==3895
assert h(p['contract'])=='9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4'
rows={x['name']:x for x in s['proof']['original_frozen_producer_proof']['selected_members']}
assert len(c['original_files'])==7
for x in c['original_files']:
 r=rows[x['archive_member']];assert (r['bytes'],r['sha256'])==(x['bytes'],x['sha256'])
assert len(m['files'])==23 and m['total_bytes']==318442429
ns={'__name__':'metadata_control_only','__file__':'/tmp/controller-not-executed.py'}
exec(compile(p['controller'],'pinned-control.py','exec'),ns)
g={'approved':True,'direct_human_reply_received':True,'actual_human_message':a['actual_human_message'],'authorization_type':'derived_existing_series_not_new_human_reply','parent_SHA256':h(p['parent']),'scope':'original1337_first0050_full_independent_numeric_once','stage_manifest_SHA':h(p['manifest']),'controller_SHA':h(p['controller']),'stage_count':1,'source_preflight_count':1,'execution_count':1,'preserve_current_tasks':True,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4],'sequence':'0050','seed':1337,'expected_events':169,'expected_factor_rows':3895,'source_task':'da292c8e4a084b689f8b1daedbc42cbd','automatic_retry':False,'canonical_rank1_source_receipt_SHA256':h(p['canonical']),'no_extra_first_attempt_slot':True}
for mode in ['stage','preflight','numeric']:ns['validate_authorization'](g,mode,h(p['manifest']),h(p['controller']))
checks=0
for key,val in [('approved',False),('direct_human_reply_received',False),('scope','wrong'),('stage_manifest_SHA','bad'),('controller_SHA','bad'),('stage_count',2),('source_preflight_count',2),('execution_count',2),('preserve_current_tasks',False),('semantic_ATOL_RTOL',[1e-7,1e-7]),('factor_ATOL_RTOL',[1e-3,1e-3]),('sequence','0010'),('seed',3407),('expected_events',124),('expected_factor_rows',0),('source_task','wrong'),('automatic_retry',True)]:
 bad=copy.deepcopy(g);bad[key]=val
 try:ns['validate_authorization'](bad,'numeric',h(p['manifest']),h(p['controller']))
 except AssertionError:checks+=1
 else:raise AssertionError('tamper accepted:'+key)
raw=json.dumps(g,ensure_ascii=False,indent=2)+'\n'
print(json.dumps({'grant_text':raw,'grant_SHA256':h(raw),'proof':{'at':datetime.datetime.now().astimezone().isoformat(),'existing_series_authority_verified':True,'canonical_original7_metadata_bindings_match':True,'canonical_source_receipt_SHA256':h(p['canonical']),'original_controller_validation_positive_modes':3,'tamper_rejections':checks,'numeric_or_model_executed':False,'input_staging_attempt_consumed':False,'Mac_SHA_or_tests':False,'grant_SHA256':h(raw)}}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps({k:v.read_text() for k,v in paths.items()}),text=True,capture_output=True,timeout=60)
if r.returncode: raise SystemExit(r.stderr)
x=json.loads(r.stdout)
for name,raw in [('derived-existing-series-authorization.json',x['grant_text']),('existing-series-grant-controls-on112.json',json.dumps(x['proof'],indent=2)+'\n')]:
 with (OUT/name).open('x') as f:f.write(raw)
print(json.dumps(x['proof']))
