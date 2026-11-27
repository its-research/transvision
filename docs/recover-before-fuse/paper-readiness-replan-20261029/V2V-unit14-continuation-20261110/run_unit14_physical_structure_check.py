"""Run the pinned, adapted structure oracle on the final unit-14 database."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ORACLE_SHA = "a1775e94cca0db17d8ca223d73319423bc93280318d83336c29a9f8745fed9af"
PARENT_SHA = "9db8a185698163081b18ac0beb7bf40ec408dfde8b5ac95c1d8786170797e939"
MANIFEST_SHA = "c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--database-sha256", required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert sha(args.database) == args.database_sha256
    assert sha(args.oracle) == ORACLE_SHA and sha(args.manifest) == MANIFEST_SHA
    frozen = json.loads(args.manifest.read_bytes())
    assert frozen["sources"]["structure"]["sha256"] == PARENT_SHA
    original_root = Path("/Volumes/Data/test/recover-before-fuse")
    original_path = Path(frozen["sources"]["structure"]["path"])
    assert sha(args.source_root / original_path.relative_to(original_root)) == PARENT_SHA
    spec = importlib.util.spec_from_file_location("unit14_materialized_structure_oracle", args.oracle)
    oracle = importlib.util.module_from_spec(spec)
    source = args.oracle.read_bytes()
    root_declaration = b"ROOT=Path('/Volumes/Data/test/recover-before-fuse')"
    assert source.count(root_declaration) == 1
    source = source.replace(root_declaration, b"ROOT=source_root")
    oracle.source_root = args.source_root.resolve(strict=True)
    exec(compile(source, str(args.oracle), "exec"), vars(oracle))
    assert oracle.ATOL == oracle.RTOL == 1e-8

    args.output.mkdir()
    result = oracle.audit_database(
        args.database, args.database_sha256,
        lambda value: print(json.dumps(dict(kind="structure", progress=value)), flush=True),
    )
    assert result["events"] == 310 and result["sequence_id"] == "testoutput_CAV_data_2022-03-17-11-02-23_1"
    assert result["strict_explicit_residual_partition_pass"]
    assert result["declared_fixed_support_coverage_pass"]
    assert result["all_padded_mass_arithmetic_independently_verified"]
    assert sha(args.database) == args.database_sha256 and sha(args.oracle) == ORACLE_SHA
    with (args.output / "result.json").open("x") as stream:
        json.dump(dict(binding=dict(
            kind="structure", entry_sha256=sha(Path(__file__)), oracle_sha256=ORACLE_SHA,
            original_source_sha256=PARENT_SHA, manifest_sha256=MANIFEST_SHA,
            database=str(args.database.resolve()), database_sha256=args.database_sha256,
            automatic_retry=False, accounting_policy="materialized_prefix_records_v1",
        ), result=result), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
