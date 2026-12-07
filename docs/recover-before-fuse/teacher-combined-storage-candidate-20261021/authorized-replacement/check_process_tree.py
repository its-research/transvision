"""Test identity selection without importing ClearML or signaling real processes."""
import ast,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
source=(P/'preserve_teacher.py').read_text();tree=ast.parse(source)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='confirmed_process_tree')
ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),'selection-only','exec'),ns);f=ns[node.name]
inventory={1:{'ppid':0},2:{'ppid':1},3:{'ppid':2},4:{'ppid':2},5:{'ppid':2},6:{'ppid':2},20:{'ppid':0},21:{'ppid':20}}
identity={i:('dev','inode','ns') for i in inventory}
passed=[]
for label,matches,identities,helper,expect in [
 ('single teacher parent',[1],identity,99,True),
 ('related launch and compute',[1,2],identity,99,True),
 ('reverse enumeration',[2,1],identity,99,True),
 ('different task tree',[1,20],identity,99,False),
 ('different namespace',[1,2],dict(identity,**{} )|{2:('dev','inode','other')},99,False),
 ('helper descendant',[1,2],identity,3,False),
 ('too few descendants',[20],identity,99,False),
 ('no match',[],identity,99,False),
 ('duplicate PID',[1,1],identity,99,False)]:
 accepted=True
 try:root,selected=f(matches,inventory,identities,helper)
 except AssertionError:accepted=False
 assert accepted==expect,label
 if accepted:assert root==1 and selected=={1,2,3,4,5,6},label
 passed.append(label)
out={'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'passed':passed,'no_real_process_signals':True,'remote_preservation_not_yet_passed':True}
(P/'process-tree-controls.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
