"""Specialize only source metadata gates from the qualified0050 implementation.

No source payload reads, numerical calls, receipt rewriting or task actions.
The final collector/source join and its original four-argument batch call remain
separate requirements; this helper never qualifies a sequence or a cohort.
"""
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path

SOURCE_SHA='bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd'
TASK='da292c8e4a084b689f8b1daedbc42cbd'
RECEIPT='122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'
SEQUENCES=['0022','0035','0050','0068','0082']
OLD_DB='d0428d4bc4911de870d7a943c5c2c19837201c9148c91c8ec9df843a7555eaae'

def specialize(source,contract_raw,contract_sha):
    assert hashlib.sha256(source).hexdigest()==SOURCE_SHA
    assert hashlib.sha256(contract_raw).hexdigest()==contract_sha
    contract=json.loads(contract_raw);sid=contract['sequence_id']
    assert sid in SEQUENCES and contract['seed']==1337 and contract['task_id']==TASK
    assert contract['artifact']=='replay-rank1'
    members=contract['original_files'];database=contract['original_database']
    names={'audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'}
    assert len(members)==7 and {r['archive_member'] for r in members}=={'rank-1/'+sid+'/'+n for n in names}
    assert next(r for r in members if r['archive_member'].endswith('/sequence-0.sqlite'))==database
    assert database['archive_member']=='rank-1/'+sid+'/sequence-0.sqlite'
    digest=database['sha256']
    assert len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
    tree=ast.parse(source)
    batch_calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='admit_batch_source']
    assert len(batch_calls)==1 and len(batch_calls[0].args)==4 and not batch_calls[0].keywords
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='source_gates']
    assert len(functions)==1
    original=functions[0]
    class Rewrite(ast.NodeTransformer):
        def __init__(self,reverse=False):self.reverse=reverse;self.counts={'prefix':0,'database':0,'result_sequence':0}
        def visit_Constant(self,node):
            pairs=[('prefix','rank-1/0050/','rank-1/'+sid+'/'),('database',OLD_DB,digest)]
            for key,old,new in pairs:
                left,right=(new,old) if self.reverse else (old,new)
                if node.value==left:
                    self.counts[key]+=1;return ast.copy_location(ast.Constant(value=right),node)
            return node
        def visit_keyword(self,node):
            if node.arg=='sequence' and isinstance(node.value,ast.Constant):
                left,right=(sid,'0050') if self.reverse else ('0050',sid)
                if node.value.value==left:
                    self.counts['result_sequence']+=1
                    return ast.copy_location(ast.keyword(arg='sequence',value=ast.copy_location(ast.Constant(value=right),node.value)),node)
            return self.generic_visit(node)
    rewrite=Rewrite();specialized=rewrite.visit(copy.deepcopy(original));ast.fix_missing_locations(specialized)
    assert rewrite.counts==dict(prefix=1,database=1,result_sequence=1)
    reverse=Rewrite(True);restored=reverse.visit(copy.deepcopy(specialized))
    assert reverse.counts==rewrite.counts
    assert ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False)
    # In particular, the original entire rank1 list still contains0050.
    groups=[n for n in ast.walk(specialized) if isinstance(n,ast.List) and all(isinstance(v,ast.Constant) for v in n.elts)]
    assert any([v.value for v in group.elts]==SEQUENCES for group in groups)
    namespace=dict(TASK=TASK,SOURCE_RECEIPT=RECEIPT,datetime=datetime,Path=Path)
    exec(compile(ast.Module(body=[specialized],type_ignores=[]),'<explicit_rank1_source_gate>','exec'),namespace)
    return namespace['source_gates'],dict(sequence=sid,contract_SHA256=contract_sha,
        original_database_SHA256=digest,original_group_sequences=SEQUENCES,
        exact_three_metadata_constant_changes=True,reverse_AST_identical=True,
        original_four_argument_batch_call_confirmed=True,
        final_source_numeric_join_executed=False,scientific_acceptance=False)
