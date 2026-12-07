"""Derive one structural-check candidate from SHA-bound independent source.

Only three repeated JSON parsing expressions in IndependentRootTree._verify
are replaced by values decoded once per tree. All checks, traversal and
floating-point operations are retained. Original source files are not edited.
"""
import ast
from contextlib import contextmanager
import copy
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

VARIABLE='_independent_decoded_jumps_once'
OLD_ANCESTOR=ast.parse('json.loads(self.p[expected_jumps[-1]][6])',mode='eval').body
OLD_CURRENT=ast.parse('json.loads(jumps)',mode='eval').body
NEW_ANCESTOR=ast.parse(VARIABLE+'[expected_jumps[-1]]',mode='eval').body
NEW_CURRENT=ast.parse(VARIABLE+'[h]',mode='eval').body


def shape(node):
    return ast.dump(node,include_attributes=False)


class Rewrite(ast.NodeTransformer):
    def __init__(self,reverse=False):
        self.reverse=reverse;self.ancestor=0;self.current=0

    def visit_Call(self,node):
        if not self.reverse:
            if shape(node)==shape(OLD_ANCESTOR):
                self.ancestor+=1;return ast.copy_location(copy.deepcopy(NEW_ANCESTOR),node)
            if shape(node)==shape(OLD_CURRENT):
                self.current+=1;return ast.copy_location(copy.deepcopy(NEW_CURRENT),node)
        return self.generic_visit(node)

    def visit_Subscript(self,node):
        if self.reverse:
            if shape(node)==shape(NEW_ANCESTOR):
                self.ancestor+=1;return ast.copy_location(copy.deepcopy(OLD_ANCESTOR),node)
            if shape(node)==shape(NEW_CURRENT):
                self.current+=1;return ast.copy_location(copy.deepcopy(OLD_CURRENT),node)
        return self.generic_visit(node)


def checked_method(original):
    source=textwrap.dedent(inspect.getsource(original))
    parsed=ast.parse(source)
    assert len(parsed.body)==1 and isinstance(parsed.body[0],ast.FunctionDef)
    assert parsed.body[0].name=='_verify'
    assert VARIABLE not in {n.id for n in ast.walk(parsed) if isinstance(n,ast.Name)}
    rewrite=Rewrite();modified=rewrite.visit(copy.deepcopy(parsed))
    assert (rewrite.ancestor,rewrite.current)==(2,1), 'frozen parse expressions changed'
    added=ast.parse(VARIABLE+' = {key: json.loads(record[6]) for key, record in self.p.items()}').body[0]
    modified.body[0].body.insert(0,added)
    # Invert exactly those edits and prove every original statement remains.
    restored=copy.deepcopy(modified);del restored.body[0].body[0]
    inverse=Rewrite(reverse=True);restored=inverse.visit(restored)
    assert (inverse.ancestor,inverse.current)==(2,1) and shape(restored)==shape(parsed)
    ast.fix_missing_locations(modified)
    namespace={}
    exec(compile(modified,str(Path(__file__).resolve())+':derived-frozen-verify',
                 'exec',dont_inherit=True,optimize=0),original.__globals__,namespace)
    result=namespace['_verify']
    proof=dict(original_method_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
               generated_method_source_sha256=hashlib.sha256(ast.unparse(modified).encode()).hexdigest(),
               repeated_ancestor_parse_sites=2,current_parse_sites=1,added_per_tree_parse_map=1,
               reverse_transform_full_AST_equals_original=True,
               original_assert_count=sum(isinstance(n,ast.Assert) for n in ast.walk(parsed)),
               candidate_assert_count=sum(isinstance(n,ast.Assert) for n in ast.walk(modified)),
               all_numeric_expressions_and_traversal_statements_unchanged=True)
    assert proof['original_assert_count']==proof['candidate_assert_count']
    return result,proof


class Observation:
    def __init__(self,proof):self.proof=proof;self.calls=0;self.rows=0;self.completed=0
    def stats(self):
        return dict(verification_calls=self.calls,prefix_rows_submitted_for_per_tree_parse=self.rows,
                    full_tree_verifications_completed=self.completed,transformation=self.proof,
                    numeric_results_cached=False,tree_validation_cached=False)


@contextmanager
def installed(numeric,binding_helper):
    binding_helper.verify_frozen_numeric(numeric)
    tree_module=numeric.tree_module
    if tree_module.json is not json or tree_module.ATOL!=1e-8 or tree_module.RTOL!=1e-8:
        raise ValueError('original JSON or tolerance binding changed')
    original=numeric.RootTree
    candidate_method,proof=checked_method(original._verify)
    observer=Observation(proof)
    class PrefixJumpsOnceTree(original):
        def _verify(self):
            observer.calls+=1
            observer.rows+=len(self.p)
            candidate_method(self)
            observer.completed+=1
    assert PrefixJumpsOnceTree.__init__ is original.__init__
    for key in ['ancestor','cut','upper']:
        assert getattr(PrefixJumpsOnceTree,key) is getattr(original,key)
    numeric.RootTree=PrefixJumpsOnceTree
    tree_module.IndependentRootTree=PrefixJumpsOnceTree
    try:
        yield observer
    finally:
        changed=numeric.RootTree is not PrefixJumpsOnceTree or tree_module.IndependentRootTree is not PrefixJumpsOnceTree
        numeric.RootTree=original;tree_module.IndependentRootTree=original
        if changed:raise RuntimeError('candidate root-tree binding changed during scoped execution')
