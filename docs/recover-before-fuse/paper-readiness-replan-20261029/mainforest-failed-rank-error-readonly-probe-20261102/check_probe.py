"""Synthetic temporary files only; no ClearML, GPU, real task tree or model."""
from pathlib import Path
import importlib.util,tempfile,json,hashlib,copy,ast,os
root=Path(__file__).absolute().parent
spec=importlib.util.spec_from_file_location('probe',root/'probe.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
r=Path(tempfile.mkdtemp())/('rbf-full46-'+m.TARGET);r.mkdir();(r/'request.json').write_text(json.dumps(dict(attempt_id=m.TARGET)))
log=r/'attempt/ranks/rank1/eta.jsonl';log.parent.mkdir(parents=True)
def encoded(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
body=dict(attempt_id=m.TARGET+'-rank1',sequence=1,previous_sha256='0'*64,record=dict(stage='fresh_state',completed=3,unit='states',scientific_acceptance=False,not_whitelisted='redacted'))
row=dict(body,sha256=hashlib.sha256(encoded(body)).hexdigest());raw=encoded(row)+b'\n';log.write_bytes(raw)
before={str(q):q.read_bytes() for q in r.rglob('*') if q.is_file()}
result=m.snapshot(r);assert result['ranks'][0]['eta']['last']['completed']==3 and 'not_whitelisted' not in result['ranks'][0]['eta']['last'];checks=['valid exact attempt with strict source chain and filtered metadata']
for key,val in [('attempt_id','wrong'),('sequence',2),('previous_sha256','1'*64),('sha256','2'*64),('record',dict(stage='fresh_state',completed=4))]:
 bad=copy.deepcopy(row);bad[key]=val;log.write_bytes(encoded(bad)+b'\n')
 assert 'eta_read_diagnostic' in m.snapshot(r)['ranks'][0];checks.append('reject altered '+key)
log.write_bytes(raw+b'{partial');assert m.eta(r,1)['partial_trailing_line'] and m.eta(r,1)['complete_records_verified']==1;checks.append('partial current append remains explicit')
log.write_bytes(b'{partial');assert m.eta(r,1)['complete_records_verified']==0 and m.eta(r,1)['last'] is None;checks.append('no complete line never fabricates progress')
log.write_bytes(raw)
for relative in ['/tmp/other','../outside']:
 try:m.bounded(r,relative,32)
 except AssertionError:checks.append('reject unsafe path '+relative)
 else:raise AssertionError('unsafe path accepted')
sym=r/'symlink';sym.symlink_to(log)
try:m.bounded(r,'symlink',32)
except ValueError:checks.append('symlink rejected')
else:raise AssertionError('symlink accepted')
sym.unlink()
try:m.bounded(r,'request.json',1)
except AssertionError:checks.append('oversize evidence not silently truncated')
else:raise AssertionError('oversize accepted')
(r/'request.json').write_text(json.dumps(dict(attempt_id='wrong')))
try:m.snapshot(r)
except AssertionError:checks.append('foreign task identity rejected')
else:raise AssertionError('foreign task accepted')
(r/'request.json').write_bytes(before[str(r/'request.json')])
for raw_json in [b'{"x":1,"x":2}',b'{"x":NaN}']:
 try:m.strict(raw_json)
 except ValueError:checks.append('ambiguous JSON rejected')
 else:raise AssertionError('ambiguous JSON accepted')
assert before=={str(q):q.read_bytes() for q in r.rglob('*') if q.is_file()};checks.append('fixture source bytes unchanged by diagnostic reads')
missing=r.parent/'missing'/r.name;assert m.snapshot(missing)['actual_progress_unknown'] is True;checks.append('absent workspace stays unknown')

for rank in (1,2,3,4):
 d=r/f'attempt/ranks/rank{rank}';d.mkdir(parents=True,exist_ok=True);(d/'terminal.json').write_text(json.dumps(dict(rank=rank,exit_code=1)));(d/'stderr.log').write_text('synthetic traceback only')
v=m.snapshot(r)
for rank in (1,3,4):
 assert v['ranks'][rank-1]['failed_rank_stderr_text']=='synthetic traceback only';checks.append('read exact failed rank '+str(rank))
assert 'failed_rank_stderr_text' not in v['ranks'][1];checks.append('rank2 error body excluded')
(r/'attempt/ranks/rank1/terminal.json').write_text(json.dumps(dict(rank=1,exit_code=0)))
assert 'failed_rank_stderr_text' not in m.snapshot(r)['ranks'][0];checks.append('successful rank body excluded')
(r/'attempt/ranks/rank1/terminal.json').unlink()
assert 'failed_rank_stderr_text' not in m.snapshot(r)['ranks'][0];checks.append('nonterminal rank body excluded')
(r/'attempt/ranks/rank3/stderr.log').write_bytes(b'x'*(16*1024+1))
try:m.snapshot(r)
except AssertionError:checks.append('oversize failure error rejected')
else:raise AssertionError('oversize error accepted')

source=(root/'probe.py').read_bytes();tree=ast.parse(source)
imports=[ast.unparse(n) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))];assert not any('torch' in v or 'numpy' in v or 'subprocess' in v for v in imports)
assert b'/proc' not in source and b'CUDA_VISIBLE_DEVICES' not in source and b'os.kill' not in source;checks.append('no GPU proc subprocess or environment masking interface')
proof=dict(checks=checks,count=len(checks),probe_sha256=hashlib.sha256(source).hexdigest(),probe_bytes=len(source),actual_API_calls=0,actual_target_workspace_read=False,model_or_GPU_executed=False)
(root/'software-controls.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
