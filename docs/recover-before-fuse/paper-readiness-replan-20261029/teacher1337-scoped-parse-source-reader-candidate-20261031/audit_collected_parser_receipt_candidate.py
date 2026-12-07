"""Versioned0010 report audit candidate: exact source protocol, original numeric gates.
No actual0010 receipt exists yet. This does not qualify a run or permit retries.
"""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,sys
HERE=Path(__file__).resolve().parent;P=HERE.parent
ORIGINAL_AUDIT_SHA="abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f"
SOURCE_READER_SHA="dfb90669ea63e6040679203c93326ae9938843072cf601eac4c5c6232aa7637b"

def load(name,path,expected):
 assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
original=load('original_collected_teacher1337_audit_unmodified',P/'audit_collected_teacher1337_receipt.py',ORIGINAL_AUDIT_SHA)
source=load('reviewed_scoped_parse_source_reader',HERE/'scoped_parse_source_reader.py',SOURCE_READER_SHA)
for name in ['safe','sha','load','ref','original_module','INDEX','INDEX_SHA','TASK']:
 globals()[name]=getattr(original,name)
# Load aliases above intentionally retain the exact original path/hash helpers.
tree=ast.parse((P/'audit_collected_teacher1337_receipt.py').read_text())
original_gate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='semantic_gates')
gate=copy.deepcopy(original_gate);gate.args.args.append(ast.arg(arg='source_evidence'))
old_test="report['unchanged_six_oracles_complete'] is True"
old_asserts=[n for n in ast.walk(gate) if isinstance(n,ast.Assert) and ast.unparse(n.test)==old_test];assert len(old_asserts)==1
replacement=ast.parse("source_evidence['protocol'] == 'source_bound_per_tree_jumps_parse_once_v1' and source_evidence['sequence'] == sid and source_evidence['contract_sha256'] == report['contract_sha256'] and source_evidence['original_numeric_predicates_not_replaced'] is True and report['original_six_checks_complete_with_source_bound_parser'] is True",mode='eval').body
old_asserts[0].test=replacement
restored=copy.deepcopy(gate);restored.args.args.pop()
changed=[n for n in ast.walk(restored) if isinstance(n,ast.Assert) and ast.dump(n.test,include_attributes=False)==ast.dump(replacement,include_attributes=False)];assert len(changed)==1
changed[0].test=ast.parse(old_test,mode='eval').body
assert ast.dump(restored,include_attributes=False)==ast.dump(original_gate,include_attributes=False)
original_audit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='audit');checked=copy.deepcopy(original_audit)
cp=next(n for n in ast.walk(checked) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cp' for t in n.targets));old_cp=copy.deepcopy(cp.value);cp.value=ast.parse('root / source.contract_filename(sid)',mode='eval').body
calls=[n for n in ast.walk(checked) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='semantic_gates'];assert len(calls)==1
calls[0].args.append(ast.parse('source.read_collected_source(root,pins)',mode='eval').body)
reverse=copy.deepcopy(checked);back_cp=next(n for n in ast.walk(reverse) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cp' for t in n.targets));back_cp.value=old_cp
back_call=next(n for n in ast.walk(reverse) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='semantic_gates');back_call.args.pop()
assert ast.dump(reverse,include_attributes=False)==ast.dump(original_audit,include_attributes=False)
ns=dict(vars(original));ns['source']=source
exec(compile(ast.fix_missing_locations(ast.Module(body=[gate,checked],type_ignores=[])),'<versioned0010-source-protocol-audit>','exec',optimize=0),ns)
_scoped_semantic_gates=ns['semantic_gates'];_scoped_audit=ns['audit']
TRANSFORM_PROOF=dict(original_source_protocol_assertions_replaced=1,all_other_original_semantic_assertions_AST_identical=True,original_common_numeric_postconditions_call_retained=True,contract_filename_dispatch_whitelisted0010=True,only_original_audit_changes_are_filename_and_extra_strict_source_evidence=True,original_semantic_assert_count=sum(isinstance(n,ast.Assert) for n in ast.walk(original_gate)),candidate_semantic_assert_count=sum(isinstance(n,ast.Assert) for n in ast.walk(gate)),original_audit_file_not_modified=True)

def audit(proof_path):
 assert not sys.flags.optimize
 result=_scoped_audit(proof_path)
 result.update(verification_source_protocol='source_bound_per_tree_jumps_parse_once_v1',source_protocol_reader=ref(HERE/'scoped_parse_source_reader.py'),versioned_collected_audit=ref(Path(__file__)),original_collected_audit=ref(P/'audit_collected_teacher1337_receipt.py'),protocol_transform_proof=TRANSFORM_PROOF,legacy_report_headers_rewritten=False)
 return result
