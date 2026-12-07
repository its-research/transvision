"""Unexecuted one-shot Linux source-byte readback. No model or DB queries."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-original1337-first0040-cache-numeric-20261030')
SOURCE_SHA = '7d1f3e7720b9ade8ffed70350649a7064af57f60033c7d1e75999148fbb91625'
CID = 'e10debded922b03538693e17d849cbe595905282dcb097f06e56ca863d030908'
TOTAL = 13572152775


def read_files(specs, stream, completed):
    rows = []
    for spec in specs:
        assert type(spec['bytes']) is int and spec['bytes'] >= 0
        h, left = hashlib.sha256(), spec['bytes']
        while left:
            block = stream.read(min(left, 4 * 1024**2))
            assert block and len(block) <= left, 'truncated or oversized source'
            left -= len(block)
            h.update(block)
        assert h.hexdigest() == spec['sha256'], 'source SHA mismatch'
        rows.append({k: spec[k] for k in ('path', 'bytes', 'sha256')})
        completed(rows)
    assert stream.read(1) == b'', 'unexpected trailing bytes'
    return rows


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert len(sys.argv) == 2
    out = Path(sys.argv[1]).absolute()
    assert out.parent.is_dir() and not any(x.is_symlink() for x in (out, *out.parents))
    # Exclusive attempt directory is the one-shot lock; failures remain.
    out.mkdir(exist_ok=False)
    def save(name, value):
        with (out / name).open('x') as f:
            json.dump(value, f, indent=2)
    try:
        source_path = ROOT / 'source_preparation.json'
        raw = source_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA
        source = json.loads(raw)
        assert source['sequence'] == '0040' and source['seed'] == 1337
        specs = source['original_files']
        assert len(specs) == 7 and sum(x['bytes'] for x in specs) == TOTAL
        state = json.loads(subprocess.check_output(['docker', 'inspect', CID]))[0]
        assert state['Id'] == CID and state['State']['Status'] == 'exited'
        assert state['State']['ExitCode'] == 0 and not state['State']['OOMKilled']
        terminal = json.loads((ROOT/'output/verification/terminal.json').read_bytes())
        assert terminal['status'] == 'completed' and terminal['sequence_numeric_passed'] is True
        save('start.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
                               sequence='0040', source_preparation_SHA=SOURCE_SHA,
                               successful_numeric_container_id=CID, total_bytes=TOTAL,
                               automatic_retry=False))
        def completed(rows):
            save('file-%02d-complete.json' % len(rows), dict(
                at=datetime.datetime.now().astimezone().isoformat(),
                completed_files=len(rows), file=rows[-1]))
        rows = read_files(specs, sys.stdin.buffer, completed)
        result = dict(at=datetime.datetime.now().astimezone().isoformat(),
                      sequence='0040', source_preparation_SHA=SOURCE_SHA,
                      successful_numeric_container_id=CID, files=rows,
                      all7_full_source_SHA_passed_on112=True, exact_EOF=True,
                      remote_payload_saved=False, Mac_computation=False,
                      automatic_retry=False)
        save('complete-source-seven.json', result)
        print(json.dumps(result))
    except BaseException as error:
        save('failure.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
                                 error_type=type(error).__name__, error=str(error),
                                 automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
