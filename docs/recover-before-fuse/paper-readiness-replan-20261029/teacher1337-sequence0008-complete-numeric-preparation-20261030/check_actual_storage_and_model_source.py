"""Actual metadata/storage guard and final reference source checks; no numeric oracle."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
ROOT=P.parents[3]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
c=json.loads((P/'first0008-complete-cache-candidate-contract.json').read_bytes());s=json.loads((P/'source_preparation.json').read_bytes());t=json.loads((P/'source_terminal.json').read_bytes())
spec=importlib.util.spec_from_file_location('source0008',P/'batch_source_admission.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);files=m.admit_batch_source(s,t,c)
report=json.loads((P/'storage.json').read_bytes());sealed=json.loads((P/'sealed.json').read_bytes());proof=json.loads((P/'independent_storage.json').read_bytes())
runner=P/c['runner']['name'];tree=ast.parse(runner.read_text());wanted=[]
for n in ast.walk(tree):
 if isinstance(n,ast.Assert):
  text=ast.get_source_segment(runner.read_text(),n)
  if text.startswith(('assert storage_proof','assert report[\'all_witness_raw_bytes_equal\']','assert report[\'source_bytes\']','assert report[\'output_bytes\']')):wanted.append(n)
assert len(wanted)==9
code=compile(ast.Module(body=wanted,type_ignores=[]),str(runner),'exec')
def check(a,b,d,e,f):exec(code,dict(storage_proof=a,report=b,source_files=d,sealed=e,contract=f))
check(proof,report,files,sealed,c);rejects=[]
for name,mutate in [('source_bytes',lambda a,b,d,e,f:b.update(source_bytes=1)),('decoded_bytes',lambda a,b,d,e,f:b.update(output_bytes=1)),('witness_count',lambda a,b,d,e,f:b.update(witnesses=1)),('compact_SHA',lambda a,b,d,e,f:e.update(decoded_sha256='0'*64)),('table_count',lambda a,b,d,e,f:(b['tables'].pop(next(iter(b['tables']))),a['tables'].pop(next(iter(a['tables'])))))]:
 a,b,d,e,f=copy.deepcopy((proof,report,files,sealed,c));mutate(a,b,d,e,f)
 try:check(a,b,d,e,f)
 except AssertionError:rejects.append(name)
 else:raise AssertionError('accepted invalid actual storage metadata '+name)
call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='open_compressed');cap=next(k.value for k in call.keywords if k.arg=='max_scratch_bytes');cap_value=eval(compile(ast.Expression(cap),str(runner),'eval'),dict(contract=c));assert cap_value==sealed['decoded_bytes']==1911611392
stage=json.loads((P/'candidate-stage-manifest.json').read_bytes());reader_path=Path(next(r['source'] for r in stage['files'] if r['name']=='runtime/compact_teacher_reader.py'));assert sha(reader_path)==c['reader_sources']['compact_teacher_reader.py']['sha256'];spec=importlib.util.spec_from_file_location('reader0008',reader_path);reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
manifest=json.loads((P/'candidate-stage-manifest.json').read_bytes());gz=next(v for v in manifest['files'] if v['name'].endswith('.gz'))
try:
 with reader.open_compressed(gz['source'],stored_sha256=sealed['stored_sha256'],decoded_sha256=sealed['decoded_sha256'],decoded_bytes=sealed['decoded_bytes'],scratch_parent=P,max_scratch_bytes=cap_value-1,min_free_bytes=0):raise AssertionError('one-byte-short file boundary unexpectedly admitted file')
except ValueError as e:assert str(e)=='decoded database exceeds scratch contract';rejects.append('one_byte_short_file_cap_rejected_before_decompression')
counts={};assets=[]
for pin in c['factor_reference_assets']:
 path=Path(pin['path']);h=hashlib.sha256();n=0
 with path.open('rb') as stream:
  for raw in stream:
   h.update(raw);n+=len(raw);row=json.loads(raw);sid=row['sequence_id'];assert row['row']==counts.get(sid,0);counts[sid]=row['row']+1
 assert n==pin['bytes'] and h.hexdigest()==pin['sha256'];assets.append(dict(path=str(path),bytes=n,sha256=h.hexdigest()))
assert len(counts)==46 and sum(counts.values())==229212 and counts['0008']==10579
result=dict(at=datetime.datetime.now().astimezone().isoformat(),actual_runner_storage_assertions=9,rejected=rejects,exact_decoded_file_boundary_bytes=cap_value,new_CPU_RAM_thread_affinity_GPU_limits=False,all4_final_model_reference_files_full_SHA_read=True,reference_files=assets,reference_total_rows=229212,reference_sequences=46,sequence0008_reference_rows=10579,numerical_oracles_executed=False,model_or_forward_run=False,source_stage_or_SSH_calls=0)
with (P/'actual-storage-and-model-source-controls.json').open('x') as out:json.dump(result,out,indent=2);out.write('\n')
print(json.dumps(dict(actual_storage_guards=9,rejections=len(rejects),model_reference_files=4,sequence0008_factor_rows=10579,numeric_execution=False)))
