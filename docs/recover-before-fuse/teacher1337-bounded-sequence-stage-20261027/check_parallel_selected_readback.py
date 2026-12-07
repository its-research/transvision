"""Local integrity requirements for real partition/receive/reassembly functions."""
from pathlib import Path
import copy,hashlib,io,json,importlib.util
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('parallel_transport_under_test',P/'parallel_original_selected_readback.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ROOT=P/'parallel-readback-integrity-fixtures-20261028';assert not ROOT.exists();ROOT.mkdir()
pattern=bytes(range(256));lengths=[4*1024**2+19,0,1,4095,4096,4*1024**2+8193,4097]
data={name:(pattern*(n//256+1))[:n] for name,n in zip(sorted(m.NAMES),lengths)}
expected={name:{'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()} for name,b in data.items()};groups=m.partitions(expected);assert len(groups)==4
for name,b in data.items():
 ranges=sorted([r for g in groups for r in g if r['name']==name],key=lambda r:r['offset']);offset=0
 for r in ranges:assert r['offset']==offset;offset+=r['bytes']
 assert offset==len(b)
def receive(label,mutate=None):
 out=ROOT/label;out.mkdir();rows=[]
 for lane,g in enumerate(groups):
  body=b''.join(data[r['name']][r['offset']:r['offset']+r['bytes']] for r in g)
  pins=[{'name':r['name'],'offset':r['offset'],'bytes':r['bytes'],'sha256':hashlib.sha256(data[r['name']][r['offset']:r['offset']+r['bytes']]).hexdigest()} for r in g]
  if mutate and lane==0:body=mutate(body)
  local=m.consume(io.BytesIO(body),g,out,lane);m.check_remote(local,{'ranges':pins,'source_modified':False,'numeric_execution':False});rows+=local
 return out,rows
passed=[]
out,rows=receive('exact');copied=m.assemble(expected,rows,out/'assembled');assert len(copied)==7 and all(Path(r['path']).read_bytes()==data[Path(r['path']).name] for r in copied);passed.append('all seven exact files and original SHA preserved including zero and unaligned sizes')
def reject(label,fn):
 try:fn()
 except AssertionError:passed.append(label);return
 raise AssertionError('must reject '+label)
reject('truncated stream rejected',lambda:receive('truncated',lambda b:b[:-1]))
reject('extra stream byte rejected',lambda:receive('extra',lambda b:b+b'!'))
reject('same length corruption rejected',lambda:receive('corrupt',lambda b:bytes([b[0]^1])+b[1:]))
reject('missing range rejected',lambda:m.assemble(expected,rows[:-1],ROOT/'missing'))
reject('duplicate range rejected',lambda:m.assemble(expected,rows+[rows[0]],ROOT/'duplicate'))
zero=next(r for r in rows if r['bytes']==0);reject('duplicate zero byte range rejected',lambda:m.assemble(expected,rows+[zero],ROOT/'duplicate-zero'))
bad=copy.deepcopy(expected);bad['sequence-0.sqlite']['sha256']='0'*64;reject('wrong original full file SHA rejected',lambda:m.assemble(bad,rows,ROOT/'wrong-original-SHA'))
foreign=copy.deepcopy(expected);foreign['foreign.bin']=foreign.pop('plan.json');reject('foreign source member rejected',lambda:m.partitions(foreign))
proof={'entry_sha256':hashlib.sha256((P/'parallel_original_selected_readback.py').read_bytes()).hexdigest(),'checks_passed':len(passed),'checks':passed,'network_contacted':False,'large_source_readback_started':False,'scientific_acceptance':False}
f=P/'parallel-selected-readback-integrity-checks.json';assert not f.exists();f.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
