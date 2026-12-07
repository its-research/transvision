"""Reuse exact precollected bytes while retaining the frozen terminal collector.

No task mutations or relaxed collection gates. Cached files are copied, never
linked or removed. The original collector still checks terminal task identity,
all 46 sequence records, every archive member, and the final live registry.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
COLLECTOR_SHA = "09818a7cb8a0408a9b1b27bb3b9b1bff464ee66a6f7aa50137d150a463c363be"


def physical(path):
    path = Path(path).absolute()
    assert not any(p.is_symlink() for p in (path, *path.parents)), path
    return path


def copy_registered(source, target, row):
    """Fail closed on a stale cache; retain both originals and failed partials."""
    source, target = physical(source), physical(target)
    assert source.is_file() and source.stat().st_size == row["content_size"]
    assert not target.exists()
    partial = physical(target.with_name(target.name + ".partial"))
    digest, count = hashlib.sha256(), 0
    with source.open("rb") as src, partial.open("xb") as dst:
        for block in iter(lambda: src.read(1024**2), b""):
            count += len(block)
            assert count <= row["content_size"]
            dst.write(block)
            digest.update(block)
    assert count == row["content_size"] and digest.hexdigest() == row["hash"]
    partial.rename(target)
    return {"source": str(source), "target": str(target), "bytes": count,
            "sha256": digest.hexdigest(), "copied_full_registered_bytes": True}


def load_collector():
    path = ROOT / "collect_sequences.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == COLLECTOR_SHA
    spec = importlib.util.spec_from_file_location("_frozen_teacher_collector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--precollected", required=True, type=Path)
    args = parser.parse_args()
    cache, output = physical(args.precollected), physical(args.output)
    assert cache.is_dir() and cache != output and not output.exists()
    assert cache.is_relative_to(Path("/Volumes/Data/test/recover-before-fuse"))
    collector = load_collector()
    original_download, original_argv = collector.download, sys.argv
    reused = []

    def download(http, row, target):
        source = cache / target.name
        # Incomplete .partial files never qualify as reusable artifacts.
        if source.exists() or source.is_symlink():
            reused.append(copy_registered(source, target, row))
        else:
            original_download(http, row, target)

    collector.download = download
    sys.argv = [str(ROOT / "collect_sequences.py"), str(output)]
    try:
        collector.main()
    finally:
        collector.download, sys.argv = original_download, original_argv
        if output.is_dir():
            (output / "precollection-reuse.json").write_text(json.dumps({
                "frozen_collector_sha256": COLLECTOR_SHA,
                "copied_artifacts": reused,
                "full_collection_acceptance_source": "collection.json",
                "scientific_acceptance": False,
            }, indent=2) + "\n")


if __name__ == "__main__":
    main()
