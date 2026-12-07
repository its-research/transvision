"""Build a self-contained, no-data ClearML entry and print the publication identity."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    pieces = {name: (ROOT / name).read_bytes() for name in
              ("quartet.py", "selected_factors.py", "bind_selected_context.py",
               "software_check.py", "first-quartet.json")}
    pieces.update(frozen_numeric=(ROOT.parent / "a100-process-offline/full-run/numeric.py").read_bytes(),
                  frozen_context=(ROOT.parent / "prepared/run_teacher2027_low_disk.py").read_bytes())
    for name in ("frozen_numeric", "frozen_context"):
        pieces[name + ".py"] = pieces.pop(name)
    template = (ROOT / "preflight.py").read_text()
    assert template.count("FILES = None") == 1
    source = template.replace("FILES = None", "FILES = " + repr(pieces), 1)
    compile(source, "teacher2027_quartet_preflight.py", "exec")
    return source.encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    args = parser.parse_args()
    source = build()
    with args.entry.open("xb") as stream:
        stream.write(source)
    print(len(source), hashlib.sha256(source).hexdigest())
