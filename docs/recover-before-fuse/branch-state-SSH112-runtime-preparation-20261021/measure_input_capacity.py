"""Read-only byte/structure sizing of the authorized historical reference.

No tracker, CUDA, state recomputation or scientific acceptance is performed.
"""
import datetime
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sqlite3
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-branch-state-authorized-20261021')
INPUT_SHA = 'e73b7f3a968f2a3a0bc1db7f17b6a22d0cf11dae9fb8b5655646ceaf53010ac1'
MANIFEST_SHA = 'ce8bf75c2b1c29aba37088aac6f286487097d8026a32ce3a5d718cc1d1313213'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def heap_size(value):
    pending = [value]
    seen = set()
    total = 0
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        total += sys.getsizeof(item)
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return total


def main():
    assert sys.version_info[:2] == (3, 12)
    assert sha(ROOT/'inputs') == INPUT_SHA and sha(ROOT/'manifest') == MANIFEST_SHA
    manifest = json.loads((ROOT/'manifest').read_bytes())
    name = 'reference/sequence-0.sqlite'
    spec = manifest['files'][name]
    assert spec == dict(bytes=770924544, sha256='c6fd79ebe28ba06050c68b2fc1694b55b516e59dfe4926e47468820496f22b80')
    preflight = ROOT/'capacity-readonly'
    preflight.mkdir(exist_ok=True)
    database = preflight/'reference.sqlite'
    if not database.exists():
        assert shutil.disk_usage(preflight).free > spec['bytes']+2*1024**3
        with tarfile.open(ROOT/'inputs', 'r:gz') as archive:
            item = archive.getmember(name)
            assert item.isfile() and item.size == spec['bytes']
            with archive.extractfile(item) as src, database.open('xb') as dst:
                shutil.copyfileobj(src, dst, 8*1024**2)
    assert database.stat().st_size == spec['bytes'] and sha(database) == spec['sha256']
    db = sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)
    try:
        config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        state = json.loads(db.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
        count = 0
        text_bytes = heap_bytes = 0
        maximum_event_text = maximum_event_heap = 0
        active_handles = branch_handles = root_upper_bound = 0
        for prediction, audit in db.execute('SELECT prediction,audit FROM events ORDER BY ordinal'):
            p, a = json.loads(prediction), json.loads(audit)
            size = len(prediction.encode() if isinstance(prediction, str) else prediction)+len(audit.encode() if isinstance(audit, str) else audit)
            heap = heap_size(p)+heap_size(a)
            text_bytes += size
            heap_bytes += heap
            maximum_event_text = max(maximum_event_text, size)
            maximum_event_heap = max(maximum_event_heap, heap)
            for component in a['components']:
                active_handles += len(component['active'])
                branch_handles += len(component['branches'])
                # A complete component branch cannot predict more roots than
                # its nodes. Retain the bound separately from an actual count.
                nodes = component.get('nodes', a['observation_count'])
                assert type(nodes) is int and 0 <= nodes <= a['observation_count']
                root_upper_bound += len(component['branches'])*nodes
            count += 1
        assert count == 195
        observations, raw_bytes = db.execute('SELECT count(*),sum(length(raw)) FROM observations').fetchone()
        result = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            source_sha256=sha(Path(__file__)), input_sha256=INPUT_SHA, database_sha256=spec['sha256'],
            events=count, observations=observations, observation_JSON_bytes=raw_bytes,
            total_prediction_audit_bytes=text_bytes, sum_decoded_event_heap_bytes=heap_bytes,
            maximum_event_text_bytes=maximum_event_text, maximum_event_heap_bytes=maximum_event_heap,
            stored_config=config, stored_state=state, active_branch_handle_count=active_handles,
            committed_branch_handle_count=branch_handles,
            branch_prediction_upper_bound=root_upper_bound,
            input_bundle_uncompressed_bytes=sum(row['bytes'] for row in manifest['files'].values()),
            capacity_database_copy_bytes=database.stat().st_size,
            inspector_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            disk_free_bytes=shutil.disk_usage(ROOT).free,
            workload_resource_admitted=False, independent_numeric_acceptance=False,
            limitations=['JSON heap sum covers retained decoded inputs only, not total replay peak',
                        'Candidate database, journals, projection witness and output archive need separate bounds',
                        'No model execution, CUDA allocation or full replay was performed'])
    finally:
        db.close()
    assert sha(database) == spec['sha256']
    with (preflight/'input-capacity.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
