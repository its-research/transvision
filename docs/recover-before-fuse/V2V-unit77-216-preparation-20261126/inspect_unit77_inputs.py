"""One read-only input/capacity inspection on 216; no oracle or model execution."""
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import sys
import tarfile
import traceback

ROOT = Path('/run/media/lbin/data/recover-before-fuse/V2V-unit77')
ARCHIVE = ('unit77-complete-resume.tar.gz', 516760869,
           'cd1f353650b3d2bc767de5000da32b24317673edb1cdc89047629866e679b31d')
MEMBER = 'output/diagnostic-copy.sqlite'
DB_BYTES = 1283219456
DB_SHA = '46522a16769a2f55ecbccfc20dbc2aaea97e7c1ac4064c8b28b948fb9c15489d'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert sys.platform == 'linux' and ROOT.resolve() == ROOT
    out = ROOT / 'input-inspection-once'
    out.mkdir()
    result = dict(started_at=datetime.datetime.now().astimezone().isoformat(),
                  automatic_retry=False, numeric_execution=False,
                  scientific_admission=False)
    try:
        name, size, pin = ARCHIVE
        archive = ROOT / 'inputs' / name
        assert archive.stat().st_size == size and digest(archive) == pin
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                             if x.startswith('MemAvailable:'))) * 1024
        disk = shutil.disk_usage(ROOT).free
        assert disk >= DB_BYTES + 48 * 1024**3
        result['resources'] = dict(affinity_cpu_count=len(os.sched_getaffinity(0)),
                                  available_memory_bytes=available, data_free_bytes=disk,
                                  original_four_process_memory_gate_bytes=36 * 1024**3,
                                  original_memory_gate_passed=available >= 36 * 1024**3)
        group = Path('/proc/self/cgroup').read_text().strip()
        assert group.startswith('0::/')
        cursor = Path('/sys/fs/cgroup') / group[4:]
        cgroups = []
        while True:
            row = {'path': str(cursor)}
            for field in ('cpu.max', 'cpuset.cpus.effective', 'memory.max', 'memory.current'):
                try:
                    row[field] = (cursor / field).read_text().strip()
                except OSError as error:
                    row[field] = {'unknown': type(error).__name__, 'errno': error.errno}
            cgroups.append(row)
            if cursor == Path('/sys/fs/cgroup'):
                break
            cursor = cursor.parent
        result['visible_cgroup_ancestors'] = cgroups
        database = out / 'original.sqlite'
        with tarfile.open(archive, 'r:gz') as tf:
            members = tf.getmembers()
            assert len({m.name for m in members}) == len(members)
            for member in members:
                p = PurePosixPath(member.name)
                assert not p.is_absolute() and '..' not in p.parts
            selected = [m for m in members if m.name == MEMBER]
            assert len(selected) == 1 and selected[0].isfile() and selected[0].size == DB_BYTES
            with tf.extractfile(selected[0]) as src, database.open('xb') as dst:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
        assert database.stat().st_size == DB_BYTES and digest(database) == DB_SHA
        with sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True) as db:
            events = db.execute('SELECT COUNT(*) FROM events').fetchone()[0]
            assert events == 310
            tables = [x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            state_tables = sorted(x for x in tables if re.fullmatch(r'(pc[0-9]+_)?states', x))
            states = {x: db.execute('SELECT COUNT(*) FROM ' + x).fetchone()[0] for x in state_tables}
        assert digest(database) == DB_SHA
        result.update(status='input_and_capacity_inventory_only', events=events,
                      state_counts=states, database_sha256=DB_SHA, archive_sha256=pin,
                      memory_peak_and_216_runtime_not_yet_qualified=True)
    except BaseException as error:
        result.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error))
        (out / 'failure.txt').write_text(traceback.format_exc())
    finally:
        result['finished_at'] = datetime.datetime.now().astimezone().isoformat()
        (out / 'result.json').write_text(json.dumps(result, indent=2))
    return 0 if result['status'] == 'input_and_capacity_inventory_only' else 1


if __name__ == '__main__':
    raise SystemExit(main())
