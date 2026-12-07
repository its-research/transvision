"""Adapt a frozen per-sequence entry to the single-task parent upload bridge."""
import ast
import copy
import hashlib

def adapt_entry(source):
    tree=ast.parse(source)
    main=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
    adapted=copy.deepcopy(tree)
    target=next(node for node in adapted.body if isinstance(node,ast.FunctionDef) and node.name=='main')
    initializers=[node for node in target.body if isinstance(node,ast.Assign)
                  and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
                  and node.targets[0].id=='task']
    assert len(initializers)==1
    initializer=initializers[0]
    assert isinstance(initializer.value,ast.Call)
    assert ast.unparse(initializer.value.func)=='Task.init'
    original_initializer=copy.deepcopy(initializer.value)
    initializer.value=ast.Name(id='_sequence_task',ctx=ast.Load())
    # Supplying the task proxy is the only change to the main control flow.
    target.args.args=[ast.arg(arg='_sequence_task')]
    restored=copy.deepcopy(target)
    restored.args=copy.deepcopy(main.args)
    restored_initializer=next(node for node in restored.body if isinstance(node,ast.Assign)
                  and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
                  and node.targets[0].id=='task')
    restored_initializer.value=original_initializer
    assert ast.dump(restored,include_attributes=False)==ast.dump(main,include_attributes=False)
    proof=dict(original_source_SHA256=hashlib.sha256(source.encode()).hexdigest(),
               original_main_AST_restored=True,
               source_validation_numeric_calls_and_postchecks_preserved=True,
               modification='Task.init result replaced by explicit per-sequence upload proxy')
    return ast.fix_missing_locations(adapted),proof

def load_entry(source, filename, proxy):
    tree,proof=adapt_entry(source)
    namespace={'__name__':'frozen_sequence_entry','__file__':str(filename)}
    exec(compile(tree,str(filename),'exec'),namespace)
    return namespace,proof
