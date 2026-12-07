"""Linux-only source construction. Never loads an oracle or opens a database."""
import hashlib
import json
from pathlib import Path
import sys


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("frozen source shape differs: " + old[:80])
    return source.replace(old, new, 1)


def render(core, context):
    if sys.platform != "linux" or not __debug__:
        raise RuntimeError("build and validate only on Linux")
    from bind_selected_context import render as selected_render
    selected = selected_render(core, context)
    old = '    result = ctx["helper"].run_sequence_checks('
    insert = '''    candidate_manifest = context.read_json(args.candidate_manifest, args.candidate_manifest_sha)
    candidate_code = args.candidate_code.resolve(strict=True)
    readonly(candidate_code)
    for name, expected in candidate_manifest.items():
        assert Path(name).name == name and name.endswith(".py")
        assert context.sha(candidate_code / name) == expected
    sys.path.insert(0, str(candidate_code))
    integration = load(candidate_code / "parallel_sequence.py", "teacher2027_parallel_integration",
                       candidate_manifest["parallel_sequence.py"])
    oracle_context = integration.oracle_context(ctx["acceptor"], ctx["checkpoint"], sid,
        args.output / "parallel-evidence", manifest=candidate_manifest, mode="candidate2")
'''
    output = once(selected, old, insert + old)
    old_call = 'ctx["factors"][sid], ctx["envelope"]["origin_us_by_sequence"][sid], ctx["checkpoint"], output, progress)'
    new_call = old_call[:-1] + ', oracle_context=oracle_context)'
    output = once(output, old_call, new_call)
    old_parser = '    run(parser.parse_args())'
    new_parser = '''    parser.add_argument("--candidate-code", required=True, type=Path)
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--candidate-manifest-sha", required=True)
    run(parser.parse_args())'''
    output = once(output, old_parser, new_parser)
    restored = output.replace(insert, "", 1).replace(new_call, old_call, 1).replace(new_parser, old_parser, 1)
    if restored != selected:
        raise ValueError("candidate overlay did not restore all original entry bytes")
    compile(output, "numeric_parallel2.py", "exec", optimize=0)
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = render(args.core.read_bytes(), args.context.read_bytes()).encode()
    with args.output.open("xb") as stream:
        stream.write(raw)
    print(json.dumps(dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                         numerical_started=False, real_schema_qualified=False)))
