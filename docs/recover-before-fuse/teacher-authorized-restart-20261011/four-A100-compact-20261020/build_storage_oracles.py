"""Version the independent readers for live compact v2 metadata.

Only schema identity, output report identity, and the numeric module binding
change. Numerical and trajectory checks remain identical to their pinned source.
The old oracle, database metadata, and original evidence are never rewritten.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN = Path("/Volumes/Data/test/recover-before-fuse/source-freezes/"
              "rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002")
PINS = {
    "oracle.py": "2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5",
    "trajectory.py": "37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9",
}


def main():
    target = ROOT / "independent-storage-v2"
    target.mkdir(exist_ok=True)
    records = {}
    for name in ("oracle.py", "trajectory.py"):
        original = (FROZEN / name).read_text()
        assert hashlib.sha256(original.encode()).hexdigest() == PINS[name]
        if name == "oracle.py":
            edits = [(
                "TEACHER_SCHEMA = 'persistent_exclusive_completion_teacher_raw_probe_witness_v1'",
                "TEACHER_SCHEMA = 'persistent_exclusive_completion_teacher_shared_probe_witness_v2'",
            )]
        else:
            edits = [
                ("NUMERIC_PATH = ROOT / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/oracle.py'",
                 "NUMERIC_PATH = Path(__file__).resolve().with_name('oracle.py')"),
                ("NUMERIC_SHA = '" + PINS["oracle.py"] + "'",
                 "NUMERIC_SHA = '" + records["oracle.py"]["sha256"] + "'"),
            ]
        # The changed schema version is explicit in every output report kind.
        for node in ast.walk(ast.parse(original)):
            if (isinstance(node, ast.keyword) and node.arg == "kind"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                    and node.value.value.startswith("rbf_independent_")):
                before = repr(node.value.value)
                edits.append((before, repr(node.value.value + "_compact_storage_v2")))
        result = original
        for before, after in edits:
            assert result.count(before) == 1, before
            result = result.replace(before, after)
        restored = result
        for before, after in reversed(edits):
            restored = restored.replace(after, before)
        assert restored == original
        ast.parse(result)
        (target / name).write_text(result)
        records[name] = {
            "parent_sha256": PINS[name],
            "sha256": hashlib.sha256(result.encode()).hexdigest(),
            "exact_reversible_edits": edits,
            "all_other_source_bytes_unchanged": True,
        }
    (ROOT / "independent-storage-oracle-build.json").write_text(
        json.dumps({"modules": records, "scientific_acceptance": False}, indent=2) + "\n")
    print(json.dumps(records))


if __name__ == "__main__":
    main()
