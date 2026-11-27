"""Adapt the frozen structure oracle's schema and capacity checks for unit 14."""
import ast
import hashlib
import json
from pathlib import Path

NS = Path("/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/namespace")
SOURCE = NS / "source-freezes/rbf-independent-exclusive-forest-structure-recovery-v1-20261002/oracle.py"
SHA = "9db8a185698163081b18ac0beb7bf40ec408dfde8b5ac95c1d8786170797e939"
OUT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110/physical-accounting-event272-candidate-20261112")
SCHEMA = "persistent_exclusive_completion_component_identity_physical_prefix_v1"
POLICY = "materialized_prefix_records_v1"

HELPERS = '''
def physical_descriptors(db, members):
    descriptors = {}
    for component, source, payload in db.execute(
            "SELECT component,source,handles FROM inherited_prefix_descriptor"):
        assert type(component) is int and type(source) is int and 0 < source < component
        handles = json.loads(payload)
        assert handles and handles[0] == 0 and len(handles) == len(set(handles))
        live, predecessors = db.execute(
            "SELECT live,predecessors FROM component_catalog WHERE component=?", (component,)
        ).fetchone()
        assert source in json.loads(predecessors)
        assert db.execute("SELECT live FROM component_catalog WHERE component=?", (source,)).fetchone() == (0,)
        depth = len(handles) - 1
        assert members[component][:depth] == members[source][:depth]
        translate = {handle: index for index, handle in enumerate(handles)}
        source_rows = {row[0]: row for row in db.execute(f"SELECT * FROM pc{source}_prefixes")
                       if row[0] in translate}
        previous_handle = None
        inherited_rows = db.execute(
            f"SELECT * FROM pc{component}_prefixes WHERE h<? ORDER BY h", (len(handles),)
        )
        for index, (handle, actual) in enumerate(zip(handles, inherited_rows, strict=True)):
            row = source_rows[handle]
            assert row is not None and row[0] == handle and row[1] == previous_handle and row[2] == index
            _, parent, _, choice, root, previous, jumps, sha = row
            expected = (index, None if parent is None else translate[parent], index, choice, root,
                        None if previous is None else translate[previous],
                        json.dumps([translate[jump] for jump in json.loads(jumps)], separators=(",", ":")).encode(), sha)
            assert actual == expected
            previous_handle = handle
        physical_count, smallest = db.execute(f"SELECT count(*),min(h) FROM pc{component}_physical_prefixes").fetchone()
        assert smallest is None or smallest >= len(handles)
        assert db.execute(f"SELECT count(*) FROM pc{component}_prefixes").fetchone()[0] == physical_count + len(handles)
        descriptors[component] = (len(handles), len(payload.encode()))
    return descriptors


def check_physical_event(audit, ordinal, latest_prefix, descriptors, limits):
    logical = sum(latest_prefix.values())
    if ordinal < 272:
        assert "prefix_storage_accounting" not in audit
        assert audit["total_prefix_nodes"] == logical <= limits["max_total_prefix_nodes"]
        assert not (set(latest_prefix) & descriptors.keys())
        return
    references = descriptor_bytes = 0
    for component, prefix_count in latest_prefix.items():
        inherited, size = descriptors.get(component, (0, 0))
        assert 0 <= inherited <= prefix_count
        references += inherited
        descriptor_bytes += size
    physical = logical - references
    assert 0 <= physical <= limits["max_total_prefix_nodes"]
    assert audit["total_prefix_nodes"] == physical
    assert audit["prefix_storage_accounting"] == dict(
        policy="materialized_prefix_records_v1", physical_prefix_records=physical,
        logical_prefix_records=logical, inherited_prefix_references=references,
        descriptor_payload_bytes=descriptor_bytes, original_numeric_prefix_ceiling=limits["max_total_prefix_nodes"],
    )
'''


def main():
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    original = raw.decode()
    modified = original
    replacements = [
        (next(line for line in original.splitlines() if "assert meta['schema'] in" in line),
         f"  assert meta['schema'] == {SCHEMA!r}"),
        ("  assert prefix_count<=limits['max_total_prefix_nodes'] and sum(map(len,members.values()))<=limits['max_member_rows']",
         "  descriptors=physical_descriptors(db,members)\n"
         "  physical_count=prefix_count-sum(rows for rows,_ in descriptors.values())\n"
         "  assert 0<=physical_count<=limits['max_total_prefix_nodes'] and sum(map(len,members.values()))<=limits['max_member_rows']"),
        ("   assert a['total_prefix_nodes']==sum(latest_prefix.values())<=limits['max_total_prefix_nodes']",
         "   check_physical_event(a,ordinal,latest_prefix,descriptors,limits)"),
    ]
    for old, new in replacements:
        assert modified.count(old) == 1
        modified = modified.replace(old, new, 1)
    reversed_source = modified
    for old, new in reversed(replacements):
        assert reversed_source.count(new) == 1
        reversed_source = reversed_source.replace(new, old, 1)
    assert ast.dump(ast.parse(reversed_source)) == ast.dump(ast.parse(original))
    # Preserve the original command line behavior if the frozen oracle has one.
    boundary = modified.index("\ndef audit_database")
    full = modified[:boundary] + "\n" + HELPERS + modified[boundary:]
    compile(full, "unit14_physical_structure_oracle", "exec")
    path = OUT / "unit14_physical_structure_oracle_v2.py"
    with path.open("x") as stream:
        stream.write(full)
    result = dict(parent_sha256=SHA, candidate_sha256=hashlib.sha256(full.encode()).hexdigest(),
                  changes=["schema identity","physical storage accounting","inherited descriptor verification"],
                  other_oracle_AST_unchanged=True, real_final_database_checked=False)
    with (OUT / "unit14-physical-structure-oracle-preparation-v2.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
