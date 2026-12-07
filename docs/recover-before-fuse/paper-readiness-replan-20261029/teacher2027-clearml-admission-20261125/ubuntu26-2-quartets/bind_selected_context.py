"""Render an opt-in numeric entry without changing the registered 0010 entry."""

import hashlib
from pathlib import Path

CONTEXT_PIN = "b145d2096ac237fe313f4de2e47b9d09fa5b27af35d328d859e6ab80f7431ae9"
CORE_PIN = "288f8892b74324da03492cbda2e655083db61758c147b90c3005df5db7c97a30"
FACTORS_BLOCK = """    factors = defaultdict(list)
    for spec in plan["forward_outputs"]:
        path = checked(args.inputs / (spec["key"] + ".jsonl"), spec)
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                sid = row["sequence_id"]
                require(sid in groups and row["row"] == len(factors[sid]), "factor source row mismatch")
                factors[sid].append(row)
    require(factors.keys() == groups.keys() and sum(map(len, factors.values())) == 225177,
            "original full factor coverage changed")
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_exact(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected frozen source shape")
    return text.replace(old, new, 1)


def patch_context(context):
    if sha(context) != CONTEXT_PIN:
        raise ValueError("frozen context source changed")
    source = replace_exact(context.decode(), "def load_context(args):", "def load_context(args, sequence):")
    return replace_exact(source, FACTORS_BLOCK,
                         '    factors = load_selected_factors(args.inputs, plan["forward_outputs"], groups, sequence)\n')


def render(core, context):
    if sha(core) != CORE_PIN:
        raise ValueError("frozen numeric core source changed")
    selected = Path(__file__).with_name("selected_factors.py").read_text()
    adapted = patch_context(context)
    loader = '''
def load_selected_context(path):
    # Preserve the frozen module identity/path for its existing dependency checks.
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONTEXT_SHA:
        raise ValueError("runtime frozen context source changed")
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("frozen_context", path))
    sys.modules[mod.__name__] = mod
    exec(compile(SELECTED_FACTORS, "<selected-factors>", "exec"), mod.__dict__)
    exec(compile(SELECTED_CONTEXT, str(path), "exec"), mod.__dict__)
    return mod

'''
    constants = f"SELECTED_FACTORS = {selected!r}\nSELECTED_CONTEXT = {adapted!r}\n"
    source = replace_exact(core.decode(), "\ndef run(args):", constants + "\n" + loader + "\ndef run(args):")
    source = replace_exact(source, 'context = load(args.code / "prepared/run_teacher2027_low_disk.py", "frozen_context", CONTEXT_SHA)',
                           'context = load_selected_context(args.code / "prepared/run_teacher2027_low_disk.py")')
    source = replace_exact(source, "    ctx = context.load_context(inputs)\n    sid = args.sequence",
                           "    sid = args.sequence\n    ctx = context.load_context(inputs, sid)")
    compile(adapted, "selected_context.py", "exec")
    compile(source, "numeric_selected_factors.py", "exec")
    return source
