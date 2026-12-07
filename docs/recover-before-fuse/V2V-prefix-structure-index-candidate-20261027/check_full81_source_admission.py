"""Source-binding controls only; synthetic binding fixture is not a numeric report."""
import importlib.util,json,copy,datetime
from pathlib import Path
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('join_source_controls',P/'join_full81_qualified_prefix_structure_candidate.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=json.loads((P/'full-unit0-control-once/result.json').read_bytes())
b={'kind':'fresh_state','entry_sha256':m.STRUCTURE_ENTRY_SHA,'original_source_sha256':'46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58','qualified_candidate_sha256':m.STRUCTURE_CANDIDATE_SHA,'qualification_readback_sha256':m.STRUCTURE_PROOF_SHA,'NumPy':'1.26.4','BLAS':r['BLAS'],'original_checker_replaced':False,'automatic_retry':False}
m.require_semantic_entry('fresh_state',b)
cases=[]
for field,value in [('entry_sha256','0'*64),('original_source_sha256','0'*64),('qualified_candidate_sha256','0'*64),('qualification_readback_sha256','0'*64),('NumPy','unknown'),('original_checker_replaced',True),('automatic_retry',True),('kind','causal')]:
 x=copy.deepcopy(b);x[field]=value;cases.append((field,'fresh_state',x))
x=copy.deepcopy(b);x['BLAS'][0]['interfaces'][0]['threads']=8;cases.append(('BLAS_threads','fresh_state',x))
x=copy.deepcopy(b);x['BLAS'][0]['sha256']='0'*64;cases.append(('BLAS_binary','fresh_state',x))
x=copy.deepcopy(b);x['BLAS'][0]['RTLD_NOLOAD']=False;cases.append(('BLAS_probe_mode','fresh_state',x))
cases.append(('wrong_oracle_kind','structure',copy.deepcopy(b)))
for name,kind,row in cases:
 try:m.require_semantic_entry(kind,row)
 except AssertionError:pass
 else:raise AssertionError(('bad binding accepted',name))
# The full81 gate must reject partial, duplicate, and mismatched case sets.
expected={(i,'sequence-'+str(i),0):None for i in range(81)}
full=[{'seed':i,'sequence_id':'sequence-'+str(i),'delay_us':0} for i in range(81)];m.require_coverage(full,expected)
for bad in [full[:3],full[:-1]+[full[0]],full[:-1]+[{'seed':99,'sequence_id':'unknown','delay_us':0}]]:
 try:m.require_coverage(bad,expected)
 except AssertionError:pass
 else:raise AssertionError('invalid full81 coverage accepted')
out=P/'full81-source-admission-controls.json';assert not out.exists();out.write_text(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'scope':'synthetic source-binding controls only; no numeric report fabricated or accepted','positive_source_fixture_passed':True,'tampered_source_bindings_rejected':[x[0] for x in cases],'invalid_full81_coverages_rejected':3,'full81_join_executed':False,'unit3_terminal_gate_changed':False},indent=2)+'\n');print(json.dumps({'source_tamper_rejections':len(cases),'coverage_rejections':3,'full81_accepted':False}))
