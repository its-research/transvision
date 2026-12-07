"""Linux-only numerical component, not a complete checkpoint admission entry.

Loads exact independent math from a SHA-bound original verifier without its
legacy v1 orchestration. Full provenance, cohort and selection gates remain
mandatory in the future integration entry.
"""
import ast
import hashlib
import json
import math
import sys

ORIGINAL_SHA = '9c3aeae0b06a7c806c20d46fdad360d44479ad3ce1ef732f9b8250bcff0e9c22'
FUNCTIONS = {'require', 'canonical', 'weights', 'scores', 'group_arrays', 'holdout_split', 'verify_selection'}
CONSTANTS = {'RECIPE', 'TARGET', 'FEATURES', 'ATOL', 'RTOL'}


def load_independent_math(source):
    if sys.platform != 'linux':
        raise RuntimeError('Numerical execution requires admitted Linux environment')
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
        raise ValueError('Original independent math source changed')
    tree = ast.parse(raw)
    selected = []
    functions = set()
    constants = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            selected.append(node)
            functions.add(node.name)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names and names <= CONSTANTS:
                selected.append(node)
                constants.update(names)
    if functions != FUNCTIONS or constants != CONSTANTS:
        raise ValueError('Incomplete frozen math definitions')
    import numpy as np
    namespace = {'np': np, 'math': math, 'hashlib': hashlib, 'json': json}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


def score_serialized_groups(source, groups_path, weights_path, *, groups_sha256, weights_sha256):
    numeric = load_independent_math(source)
    def digest(path):
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for b in iter(lambda: stream.read(1048576), b''):
                h.update(b)
        return h.hexdigest()
    if digest(groups_path) != groups_sha256 or digest(weights_path) != weights_sha256:
        raise ValueError('Input bytes changed')
    arrays, signature = numeric['weights'](weights_path)
    count = labels = 0
    # Group-weighted objective matches frozen selection, not row-weighted MSE.
    def losses():
        nonlocal count, labels
        with groups_path.open('rb') as stream:
            for line in stream:
                x, y = numeric['group_arrays'](json.loads(line))
                predicted = numeric['scores'](arrays, x)
                loss = math.fsum(map(float, (predicted - y) ** 2)) / len(y)
                if not math.isfinite(loss):
                    raise ValueError('Nonfinite group loss')
                count += 1
                labels += len(y)
                yield loss
    total = math.fsum(losses())
    if digest(groups_path) != groups_sha256 or digest(weights_path) != weights_sha256:
        raise ValueError('Input mutated during scoring')
    return {'groups': count, 'labels': labels, 'group_loss_sum': total,
            'equal_group_mse': total / count if count else None,
            'policy_signature': signature, 'original_math_sha256': ORIGINAL_SHA,
            'full_cohort_verified': False, 'selected_epoch_verified': False,
            'checkpoint_admitted': False, 'priority_training_admitted': False}
