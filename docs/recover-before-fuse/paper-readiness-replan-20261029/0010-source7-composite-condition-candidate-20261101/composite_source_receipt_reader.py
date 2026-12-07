"""Versioned source7 receipt predicates for actual failed+repair provenance.

No legacy success state is fabricated. All original source-byte, EOF, identity,
grant-scope and seven-file receipt predicates remain unchanged. This alone does
not qualify0010 or advance a sequence index.
"""
from pathlib import Path
import ast,copy,hashlib,json,types
import composite_condition

P=Path(__file__).resolve().parent
ORIGINAL_READER_SHA='e8d3acf738d02bcde158f0cfd13bcd19f6e62d9f9a7815ce9c7b11fc1a8bbde4'
ENTRY_SHA='9d08c43329bd108be2782fe3d7c9e9d8eb983937b88139479708b52c6be02ee9'

def source_function():
 path=P/'original-source7-reader.py';raw=path.read_bytes()
 assert hashlib.sha256(raw).hexdigest()==ORIGINAL_READER_SHA
 original=types.ModuleType('original_source7_receipt_reader');original.__file__=str(path)
 exec(compile(raw,str(path),'exec'),original.__dict__)
 tree=ast.parse(raw);fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='validate_source_stream_receipts');changed=copy.deepcopy(fn)
 fields=[];exit_checks=[]
 for node in ast.walk(changed):
  if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='started' and isinstance(node.slice,ast.Constant) and node.slice.value=='successful_original_container':
   fields.append(node);node.slice=ast.Constant('source_condition_and_failed_plus_repair_evidence')
  if isinstance(node,ast.Compare) and isinstance(node.left,ast.Subscript) and ast.unparse(node.left)=="state['ExitCode']" and len(node.comparators)==1 and isinstance(node.comparators[0],ast.Constant) and node.comparators[0].value==0:
   exit_checks.append(node);node.comparators[0]=ast.Constant(1)
 assert len(fields)==len(exit_checks)==1
 reverse=copy.deepcopy(changed)
 for node in ast.walk(reverse):
  if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='started' and isinstance(node.slice,ast.Constant) and node.slice.value=='source_condition_and_failed_plus_repair_evidence':node.slice=ast.Constant('successful_original_container')
  if isinstance(node,ast.Compare) and isinstance(node.left,ast.Subscript) and ast.unparse(node.left)=="state['ExitCode']" and len(node.comparators)==1 and isinstance(node.comparators[0],ast.Constant) and node.comparators[0].value==1:node.comparators[0]=ast.Constant(0)
 assert ast.dump(reverse,include_attributes=False)==ast.dump(fn,include_attributes=False)
 ns=dict(original.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[changed],type_ignores=[])),'<explicit0010-cross-attempt-source-protocol>','exec'),ns)
 return ns['validate_source_stream_receipts']

def validate(expected,grant,started,complete,exits,current_stat,inventory):
 entry=P/'stream0010_composite_source_SHA_once.py';raw=entry.read_bytes();assert hashlib.sha256(raw).hexdigest()==ENTRY_SHA
 reviewed=types.ModuleType('approved_amended_source_entry');reviewed.__file__=str(entry)
 exec(compile(raw,str(entry),'exec'),reviewed.__dict__)
 reviewed.validate_grant(grant,expected)
 observed=started['source_condition_and_failed_plus_repair_evidence']
 assert observed['original_attempt_still_failed'] is True
 actual=composite_condition.prove()
 assert observed['six_plus_factor_repair_condition']==actual
 assert actual['original_exit_code']==1 and actual['repair_exit_code']==0
 result=source_function()(expected,grant,started,complete,exits,current_stat,inventory)
 result.update(source_protocol='original_failed_six_checks_plus_completed_factor_repair',
     original_attempt_failed_preserved=True,completed_repair_checked_separately=True,
     original_source_stream_predicates_AST_unchanged_except_truthful_attempt_binding=True,
     full_scoped_acceptance=False,final_source_target_factor_join_still_required=True,
     sequence_index_advanced=False,full_A_K_complete=False)
 return result
