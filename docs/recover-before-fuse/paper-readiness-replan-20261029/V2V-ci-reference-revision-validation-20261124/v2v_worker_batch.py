"""Check the units and the unit-level executor before enqueuing a V2V task."""
import ast

MANIFESTS = ('PARALLEL_UNITS', 'ROWS', 'REVIEWS', 'SPECS', 'MEMBERS', 'CASES', 'UNITS', 'UNIT')
UNIT_SEQUENCES = {name.lower() for name in MANIFESTS if name != 'UNIT'}


def unit_ids(value):
    if isinstance(value, dict):
        value = list(value)
    if not isinstance(value, (list, tuple)):
        value = [value]
    result = set()
    for item in value:
        if isinstance(item, dict):
            spec = item.get('spec')
            item = item['unit'] if 'unit' in item else spec.get('unit') if isinstance(spec, dict) else None
        elif isinstance(item, (list, tuple)) and item:
            item = item[0]
        if type(item) is int or isinstance(item, str) and item.isdigit():
            result.add(int(item))
    return result


def assignments(body, names):
    values = {}
    for node in body:
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], 'id', None)
            if name in names:
                try:
                    values[name] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    continue
    return values


def unit_sequence(expr):
    return any(isinstance(n, ast.Name) and n.id.lower() in UNIT_SEQUENCES for n in ast.walk(expr))


def parallel_units(tree, mixed):
    for block in ast.walk(tree):
        if not isinstance(block, ast.With):
            continue
        for item in block.items:
            pool = item.context_expr
            if not isinstance(pool, ast.Call) or not isinstance(item.optional_vars, ast.Name):
                continue
            if getattr(pool.func, 'id', getattr(pool.func, 'attr', '')) not in ('ThreadPoolExecutor', 'ProcessPoolExecutor'):
                continue
            size = next((k.value for k in pool.keywords if k.arg == 'max_workers'), next(iter(pool.args), None))
            if isinstance(size, ast.Constant) and type(size.value) is int and size.value < 2:
                continue
            owner = item.optional_vars.id

            def method(node, name):
                return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and getattr(node.func.value, 'id', None) == owner and node.func.attr == name)

            for node in ast.walk(block):
                if method(node, 'map') and any(unit_sequence(arg) for arg in node.args[1:]):
                    return True
                if not isinstance(node, (ast.SetComp, ast.DictComp, ast.ListComp)):
                    continue
                # Eagerly submit a job for each unit before waiting for results.
                target = node.key if isinstance(node, ast.DictComp) else node.elt
                if method(target, 'submit') and any(unit_sequence(g.iter) for g in node.generators):
                    return True
            if mixed:
                submitted = [node.value.args[0] for node in block.body if isinstance(node, ast.Assign)
                             and method(node.value, 'submit') and node.value.args]
                if {ast.unparse(fn) for fn in submitted} >= {'run_resumed', "namespace['main']"}:
                    return True
    return False


def require_batch(task):
    if not task['name'].lower().startswith(('v2v ', 'v2v-', 'v2v_')):
        return
    tree = ast.parse(task['script']['diff'])
    fields = assignments(tree.body, (*MANIFESTS, 'CHARGE_SOURCE'))
    # Some derived jobs retain their parent's UNITS alongside the active ROWS or REVIEWS.
    key = next((key for key in MANIFESTS if key in fields), None)
    name = task['name'].lower()
    if key is None and ('probe' in name or 'admission' in name and 'unit' not in name):
        return
    units = unit_ids(fields.get(key))
    mixed = ('CHARGE_SOURCE' in fields and
             any(isinstance(n, ast.FunctionDef) and n.name == 'run_batch' for n in tree.body))
    if mixed:
        charge = ast.parse(fields['CHARGE_SOURCE'])
        units.update(unit_ids(assignments(charge.body, ('UNITS',)).get('UNITS')))
    if len(units) < 2 or not parallel_units(tree, mixed):
        raise ValueError(f"V2V requires at least two distinct units with a parallel unit-level executor: {task['name']} {sorted(units)}")
