"""Cache JSON decoding only; each returned value is a fresh object.

All per-tree checks and numerical statements remain original. This candidate
is not installed in any live task and requires real full-sequence parity and
timing before deployment. Cache memory belongs in future cost accounting.
"""
import ast
import copy
from functools import lru_cache
import hashlib
import inspect
import json
import textwrap

CAPACITY = 65536
METHOD_SHA = '63c0e5e9dfe899634d9076b2515ecb7587e55e497e6b3c43c1373f453df473f8'

class Decoder:
    def __init__(self, capacity=CAPACITY):
        self.decode = lru_cache(maxsize=capacity)(json.loads)

    def __call__(self, raw):
        # Never expose cached mutable objects to validation code.
        if not isinstance(raw, (str, bytes)):
            return json.loads(raw)
        value = self.decode(raw)
        if type(value) is list and all(type(item) in (int, str) for item in value):
            return list(value)
        # Only the real jump-list representation is optimized; preserve the
        # original parser's semantics for all other inputs, including NaN.
        return json.loads(raw)

    def stats(self):
        return dict(self.decode.cache_info()._asdict(), numeric_results_cached=False,
                    tree_validation_cached=False, lexical_decoding_cached=True)

def checked_method(original, frozen_jumps_module, decoder):
    source = textwrap.dedent(inspect.getsource(original))
    parsed = ast.parse(source)
    def require(ok):
        if not ok:
            raise ValueError('frozen method changed')
    require(hashlib.sha256(source.encode()).hexdigest()==METHOD_SHA)
    require(original.__globals__['json'] is json)
    require(original.__globals__['ATOL']==original.__globals__['RTOL']==1e-8)
    require(len(parsed.body)==1 and parsed.body[0].name=='_verify')
    variable = frozen_jumps_module.VARIABLE
    require('_memoized_jumps_decode' not in original.__globals__)
    require(variable not in {n.id for n in ast.walk(parsed) if isinstance(n,ast.Name)})
    rewrite = frozen_jumps_module.Rewrite()
    modified = rewrite.visit(copy.deepcopy(parsed))
    require((rewrite.ancestor,rewrite.current)==(2,1))
    added = ast.parse(variable+' = {key: _memoized_jumps_decode(record[6]) for key, record in self.p.items()}').body[0]
    modified.body[0].body.insert(0,added)
    restored = copy.deepcopy(modified);del restored.body[0].body[0]
    inverse = frozen_jumps_module.Rewrite(reverse=True);restored=inverse.visit(restored)
    require((inverse.ancestor,inverse.current)==(2,1))
    require(ast.dump(restored,include_attributes=False)==ast.dump(parsed,include_attributes=False))
    ast.fix_missing_locations(modified)
    globals_copy = dict(original.__globals__, _memoized_jumps_decode=decoder)
    namespace = {}
    exec(compile(modified,'<source-bound-jumps-lexical-cache>', 'exec',dont_inherit=True,optimize=0),globals_copy,namespace)
    proof = dict(original_method_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        reverse_transform_full_AST_equals_original=True,
        original_assert_count=sum(isinstance(n,ast.Assert) for n in ast.walk(parsed)),
        candidate_assert_count=sum(isinstance(n,ast.Assert) for n in ast.walk(modified)),
        original_globals_mutated=False,per_tree_checks_skipped=False,numeric_results_cached=False)
    require(proof['original_assert_count']==proof['candidate_assert_count'])
    return namespace['_verify'],proof
