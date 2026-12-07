"""Prepare additional release gates only on112; does not publish or dispatch."""
from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent;OLD=H.parents[1]/'fused-image-prefix-candidate-20261030/native-eight-rank-candidate'
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,datetime,copy,importlib.util
p=json.load(sys.stdin);r=Path('/home/lbin/rbf-SparseCoop-GC-original8rank-candidate-20261102');prep=json.loads((r/'release-preparation.json').read_bytes());asset=prep['asset']
assert asset['sha256']=='d696191a429fdab045fc260843dea29ebe6b341c437e6df976c0f408b4b602d0' and asset['bytes']==276480
old=r/'old';pub=base64.b64decode(p['publish'],validate=True).decode();dispatch=base64.b64decode(p['dispatch'],validate=True).decode()
old_pub=pub;old_dispatch=dispatch
assert hashlib.sha256(pub.encode()).hexdigest()==p['old_publisher_pin'] and hashlib.sha256(dispatch.encode()).hexdigest()==p['old_dispatcher_pin']
oldsha='17a6828df53dd1d008cf0b6df09921bbdc42adcf9f09bb574538a30c98814c46';oldboot='3bad569b66ae194a41d9ad3b7cb3959f7c389006324a91c9e4bbbd5d801c9723'
pub=pub.replace(oldsha,asset['sha256']).replace('BYTES = 92160','BYTES = 276480').replace('fused prefix original8rank candidate publication once 20261030','GC lifecycle original8rank candidate publication once 20261102')
extra_authority="""    assert type(grant['maximum_native_attempts']) is int
    assert grant['GC24_complete_proof_SHA256']=='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca'
    assert grant['native_configuration']=={'world_size':8,'workers_per_rank':24,'prefetch_factor':2,'per_rank_batch':6,'optimizer_steps_per_side':1,'sides':['vehicle-side','infrastructure-side']}
    assert grant['preserve_all_live_tasks'] is True and grant['new_resource_limits_added'] is False
"""
dispatch=dispatch.replace(oldsha,asset['sha256']).replace(oldboot,prep['bootstrap_sha256']).replace('==92160','==276480').replace('== 92160','== 276480').replace('fused prefix original8rank runtime qualification once 20261030','GC lifecycle original8rank runtime qualification once 20261102')
needle="    assert grant['automatic_retry'] is False\n";assert dispatch.count(needle)==1;dispatch=dispatch.replace(needle,needle+extra_authority)
extra_runtime="""        latest=Task.get_task(task_id='bee9ce794b6a409da94e810ea7c5529c');latest.reload()
        assert str(latest.status)=='failed', 'Preserve the preceding fused native failure'
        GC_control=Task.get_task(task_id='49b7ee412456475d9514b7f78ccbada6');GC_control.reload()
        assert str(GC_control.status)=='completed'
        assert GC_control.artifacts['qualification-result'].hash=='3bf43ab5e7d10a790125a65515c35d9fd3ec8a058820fffc28473462e1b112ad'
        assert GC_control.artifacts['partial-or-complete-rank-reports'].hash=='857ece58d391d168e0a7854ed44bd2dac65a56e2860fa38c6a60015fec99a44d'
"""
needle='        parent = Task.get_task(task_id=PARENT); parent.reload()';assert dispatch.count(needle)==1;dispatch=dispatch.replace(needle,extra_runtime+needle)
restpub=pub.replace(asset['sha256'],oldsha).replace('BYTES = 276480','BYTES = 92160').replace('GC lifecycle original8rank candidate publication once 20261102','fused prefix original8rank candidate publication once 20261030')
restdis=dispatch.replace(extra_authority,'').replace(extra_runtime,'').replace(asset['sha256'],oldsha).replace(prep['bootstrap_sha256'],oldboot).replace('==276480','==92160').replace('== 276480','== 92160').replace('GC lifecycle original8rank runtime qualification once 20261102','fused prefix original8rank runtime qualification once 20261030')
shape=lambda s:ast.dump(ast.parse(s),include_attributes=False)
assert shape(restpub)==shape(old_pub) and shape(restdis)==shape(old_dispatch)
for name,raw in [('publish_native_package_once.py',pub),('dispatch_native_once.py',dispatch)]:
 compile(raw,name,'exec');ast.parse(raw,feature_version=(3,8));(r/name).write_text(raw)
spec=importlib.util.spec_from_file_location('only_GC_native_guard_fixtures',r/'dispatch_native_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
g=dict(human_approved=True,package_sha256=asset['sha256'],package_bytes=asset['bytes'],destination='http://10.100.34.118:8081',publication_once=True,native_model_retry_once=True,maximum_native_attempts=1,full_training_authorized=False,automatic_retry=False,GC24_complete_proof_SHA256='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca',native_configuration={'world_size':8,'workers_per_rank':24,'prefetch_factor':2,'per_rank_batch':6,'optimizer_steps_per_side':1,'sides':['vehicle-side','infrastructure-side']},preserve_all_live_tasks=True,new_resource_limits_added=False)
cases=[]
def reject(name,fn):
 try:fn()
 except (AssertionError,ValueError,KeyError):cases.append(dict(case=name,rejected=True));return
 raise AssertionError('not rejected: '+name)
m.validate_new_authority(g);cases.append(dict(case='exact_original_model_scope',passed=True))
for key,val in [('human_approved',False),('package_sha256',oldsha),('package_bytes',276481),('destination','http://other:8081'),('publication_once',False),('native_model_retry_once',False),('maximum_native_attempts',2),('maximum_native_attempts',True),('full_training_authorized',True),('automatic_retry',True),('GC24_complete_proof_SHA256','b'*64),('preserve_all_live_tasks',False),('new_resource_limits_added',True)]:
 x=copy.deepcopy(g);x[key]=val;reject('grant_'+key+'_'+str(val),lambda:m.validate_new_authority(x))
for key,val in [('world_size',4),('workers_per_rank',23),('prefetch_factor',1),('per_rank_batch',3),('optimizer_steps_per_side',2)]:
 x=copy.deepcopy(g);x['native_configuration'][key]=val;reject('configuration_'+key,lambda:m.validate_new_authority(x))
now=datetime.datetime.now(datetime.timezone.utc)
workers=[dict(id=w,last_activity_time=now.isoformat(),task=None,queues=[{'id':m.Q8}] if w==m.WORKER else [{'id':m.Q4}]) for w in sorted(m.EXPECTED)]
m.worker_gate(workers,now);cases.append(dict(case='all_original_physical_aliases_idle',passed=True))
x=copy.deepcopy(workers);x[0]['task']={'id':'preserved_live_task'};reject('physical_overlap',lambda:m.worker_gate(x,now))
x=copy.deepcopy(workers);x[0]['last_activity_time']=(now-datetime.timedelta(seconds=181)).isoformat();reject('stale_worker',lambda:m.worker_gate(x,now))
reject('missing_alias',lambda:m.worker_gate(workers[:-1],now))
x=copy.deepcopy(workers);x.append(dict(id='other:gpu0,1,2,3,4,5,6,7',queues=[{'id':m.Q8}]));reject('unintended_queue_consumer',lambda:m.worker_gate(x,now))
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),source_reversal_pub_and_dispatch_AST_exact=True,original_worker_queue_attempt_and_source_guards_retained=True,controls=cases,control_count=len(cases),publication_or_model_executed=False)
(r/'release-guard-controls-on112.json').write_text(json.dumps(proof,indent=2)+'\n')
prep['publisher_sha256']=hashlib.sha256(pub.encode()).hexdigest();prep['dispatcher_sha256']=hashlib.sha256(dispatch.encode()).hexdigest();prep['release_guard_controls']=proof
(r/'release-preparation.json').write_text(json.dumps(prep,indent=2)+'\n')
files=[dict(name=n,bytes=(r/n).stat().st_size,sha256=hashlib.sha256((r/n).read_bytes()).hexdigest(),data=base64.b64encode((r/n).read_bytes()).decode()) for n in ['publish_native_package_once.py','dispatch_native_once.py','release-guard-controls-on112.json','release-preparation.json']]
print(json.dumps(dict(files=files,publication_or_model_executed=False,controls=len(cases))))
'''
payload=dict(publish=base64.b64encode((OLD/'publish_native_package_once.py').read_bytes()).decode(),dispatch=base64.b64encode((OLD/'dispatch_native_once.py').read_bytes()).decode(),old_publisher_pin='91923f3d8cdb286e483c912f2d49d6fea8312c802fe4c0ac3bc6756202b63671',old_dispatcher_pin='4071c82728fddaf405fec66e24190b2e6ed33c99e4ac752805bacd7da9e19b03')
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True)
with (H/'release-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,publication_or_model_executed=False),f,indent=2)
assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
for row in v['files']:
 target=H/row['name']
 if target.exists():target.with_name(target.name+'.before-release-controls').write_bytes(target.read_bytes())
 target.write_bytes(base64.b64decode(row['data'],validate=True))
print(json.dumps({'release_guard_controls':v['controls'],'publication':False,'model_execution':False}))
