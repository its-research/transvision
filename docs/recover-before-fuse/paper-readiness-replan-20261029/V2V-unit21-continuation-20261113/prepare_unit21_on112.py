"""Derive unit21 from accepted unit9 on Linux; no publication or science."""
from pathlib import Path
import ast, copy, datetime, hashlib, importlib.util, json, sys, tarfile

assert sys.platform == 'linux'
P = Path('/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109')
R = Path('/home/lbin/rbf-V2V-unit21-static-candidate-preparation-20261110')
assert not R.exists()
H = R / 'bound-helper-candidate'
H.mkdir(parents=True)
sha = lambda b: hashlib.sha256(b).hexdigest()
now = datetime.datetime.now().astimezone().isoformat()
inventory = Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/namespace/V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json')
assert sha(inventory.read_bytes()) == '028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
unit = json.loads(inventory.read_bytes())['units'][21]
assert (unit['seed'], unit['events'], unit['expected_original_factor_rows'], unit['delay_us']) == (1337,198,25280,200000)
original = (P/'unit9-native-production-root-unsubmitted-candidate.py').read_text()
assert sha(original.encode()) == '301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd'
tree = ast.parse(original)
plan_node = next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PLAN' for t in n.targets))
old_plan = ast.literal_eval(plan_node.value)
plan = copy.deepcopy(old_plan)
plan['unit_index'] = 21
plan['scope'] = plan['scope'].replace('unit9','unit21')
segment = ast.get_source_segment(original,plan_node.value)
assert original.count(segment)==1
production = original.replace(segment,repr(plan),1).encode()
restored = ast.parse(production)
restored_node = next(n for n in restored.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PLAN' for t in n.targets))
restored_node.value = copy.deepcopy(plan_node.value)
assert ast.dump(restored)==ast.dump(tree)
(H/'unit21-native-production-root-candidate.py').write_bytes(production)
(R/'unit21-native-production-root-unsubmitted-candidate.py').write_bytes(production)
hash_map = {sha(original.encode()):sha(production)}

def strings(s):
    return s.replace(str(P),str(R)).replace('unit9','unit21').replace('unit-0009','unit-0021').replace('testoutput_CAV_data_2022-03-15-09-54-40_0',unit['sequence_id']).replace('a5fa70d6b3b3e511f3f907ef48de557983d0e5f45e0592d6557eee5860ddf210',unit['partition_original_bytes_sha256']).replace('once 20261109','once 20261110')

class Convert(ast.NodeTransformer):
    def __init__(self, extra=None): self.extra=extra or {}
    def visit_Constant(self,n):
        v=n.value
        if isinstance(v,str):v=strings(hash_map.get(v,v))
        elif type(v) is int:v=self.extra.get(v,{9:21,147:198,12189:25280,100000:200000}.get(v,v))
        return ast.copy_location(ast.Constant(v),n)

checks=[]
def convert(raw,extra=None):
    old=ast.parse(raw);new=ast.fix_missing_locations(Convert(extra).visit(copy.deepcopy(old)))
    reverse=copy.deepcopy(new)
    before=[n for n in ast.walk(old) if isinstance(n,ast.Constant)]
    after=[n for n in ast.walk(reverse) if isinstance(n,ast.Constant)]
    assert len(before)==len(after)
    for a,b in zip(after,before):a.value=b.value
    assert ast.dump(reverse)==ast.dump(old)
    out=(ast.unparse(new)+'\n').encode();compile(out,'prepared-unit21','exec')
    checks.append(dict(parent_SHA256=sha(raw),candidate_SHA256=sha(out),reverse_AST_identical=True))
    return out

sources={p.name:p.read_bytes() for p in (P/'bound-helper-candidate').glob('*.py') if 'native-production' not in p.name}
by_hash={sha(v):k for k,v in sources.items()}
visiting=set()
def derive(name):
    old=sources[name];key=sha(old)
    if key in hash_map:return
    assert name not in visiting,'cyclic source pins'
    visiting.add(name)
    for n in ast.walk(ast.parse(old)):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in by_hash:derive(by_hash[n.value])
    new=convert(old);(H/strings(name)).write_bytes(new);hash_map[key]=sha(new);visiting.remove(name)
for name in sources:derive(name)

binding=json.loads((P/'bound-helper-candidate/original-unit9-binding.json').read_bytes())
binding.update(prepared_at=now,unit_index=21,unit=unit,production_candidate=str(R/'unit21-native-production-root-unsubmitted-candidate.py'),production_candidate_bytes=len(production),production_candidate_SHA256=sha(production),parent_unit9_source_SHA256=sha(original.encode()))
binding.pop('parent_unit8_source_SHA256',None)
metadata=[]
raw=unit['independent_raw_report']
for ref in [raw,raw['resource_admission'],raw['relocation_map']]:
    p=Path(ref['path'].replace('/Volumes/Data/test/recover-before-fuse','/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/namespace',1))
    b=p.read_bytes();assert sha(b)==ref['sha256'];metadata.append(dict(path=str(p),bytes=len(b),sha256=sha(b)))
binding['original_metadata_current_SHA_verified']=metadata
(H/'original-unit21-binding.json').write_text(json.dumps(binding,indent=2)+'\n')
manifest=json.loads((P/'bound-helper-candidate/unit9-derived-six-file-source-manifest.json').read_bytes())
manifest.update(at=now,kind='unit21_derived_source_candidate_not_admitted',unit_index=21,events=198,factor_rows=25280)
for row in manifest['files']:
    p=H/strings(Path(row['path']).name);row.update(path=str(p),bytes=p.stat().st_size,sha256=sha(p.read_bytes()))
mp=H/'unit21-derived-six-file-source-manifest.json';mp.write_text(json.dumps(manifest,indent=2)+'\n')
def metadata_convert(v):
    if isinstance(v,str):return strings(hash_map.get(v,v))
    if isinstance(v,list):return [metadata_convert(x) for x in v]
    if isinstance(v,dict):return {strings(k):metadata_convert(x) for k,x in v.items()}
    return v
c=metadata_convert(json.loads((P/'bound-helper-candidate/unit9-source-bound-execution-contract-prepared.json').read_bytes()))
c.update(full_schedule_sha256=unit['full_schedule_sha256'], configuration_sha256=unit['configuration_sha256'], delay_us=200000,prepared_at=now,unit_index=21,events=198,factor_rows=25280,source_manifest_sha256=sha(mp.read_bytes()),unit9_scientific_authority_reused=False)
cp=H/'unit21-source-bound-execution-contract-prepared.json';cp.write_text(json.dumps(c,indent=2)+'\n')
validator=H/'validate_unit21_prepared_sources_prefix_fixed.py'
ns={'__name__':'unit21_prepared_validation'};exec(compile(validator.read_bytes(),str(validator),'exec'),ns)
ns['validate'](c,manifest,H,sha(mp.read_bytes()))
negative=0
for key,value in [('unit_index',9),('events',148),('factor_rows',12189),('semantic_ATOL_RTOL',[1e-4,1e-4]),('original_work_cap',100)]:
    bad=copy.deepcopy(c);bad[key]=value
    try:ns['validate'](bad,manifest,H,sha(mp.read_bytes()))
    except AssertionError:negative+=1
    else:raise AssertionError('missing source rejection '+key)
package=R/'unit21-derived-full-pipeline-unsubmitted-candidate.tar'
members=sorted(p for p in H.iterdir() if p.is_file())
assert len(members)==11
with tarfile.open(package,'w') as tar:
    for p in members:tar.add(p,arcname=p.name,recursive=False)
with tarfile.open(package) as tar:
    seen=set()
    for m in tar:
        assert m.isfile() and Path(m.name).name==m.name and m.name not in seen
        seen.add(m.name);assert sha(tar.extractfile(m).read())==sha((H/m.name).read_bytes())
assert len(seen)==11
hash_map['8bcf47657718e3d323146e8694acef6724e7c215c46bd86b4696caec2e1ae60d']=sha(package.read_bytes())
for name in ['unit9_namespace_preflight_prepared.py','publish_unit9_prepared_package_once.py','dispatch_unit9_namespace_preflight_once_prepared.py','collect_unit9_namespace_preflight_once_prepared.py']:
    raw=(P/name).read_bytes();new=convert(raw,{11386880:package.stat().st_size});(R/strings(name)).write_bytes(new);hash_map[sha(raw)]=sha(new)
report=dict(at=now,unit_index=21,events=198,factor_rows=25280,seed=1337,sequence_id=unit['sequence_id'],delay_us=200000,package_bytes=package.stat().st_size,package_SHA256=sha(package.read_bytes()),production_SHA256=sha(production),source_positive=1,source_rejections=negative,only_scope_and_source_constants_changed=True,production_only_PLAN_scope_and_index_changed=True,source_checks=checks,files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p.read_bytes())) for p in R.glob('*.py')},scientific_execution=False,Task_created=False,automatic_retry=False)
(R/'unit21-preparation-controls.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
