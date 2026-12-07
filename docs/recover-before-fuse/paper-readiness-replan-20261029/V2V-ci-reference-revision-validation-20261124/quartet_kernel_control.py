"""Compare the frozen and optimized kernels on registered production archive samples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sqlite3
import time


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False,
                      default=lambda item: item.tolist()).encode()


def sample(db, sequence):
    # A long active component provides adjacent states and different event outputs.
    components = db.execute('SELECT component FROM component_catalog ORDER BY component').fetchall()
    counts = [(db.execute(f'SELECT count(*) FROM pc{c}_observations').fetchone()[0], c) for c, in components]
    for count, c in sorted(counts, reverse=True):
        if not count:
            continue
        rows = [h for h, in db.execute(f'SELECT s.h FROM pc{c}_states s JOIN pc{c}_prefixes p ON p.h=s.h WHERE s.h%16=0 AND p.depth>=? ORDER BY s.h LIMIT 64', (min(count//2, 2048),))]
        if rows:
            break
    assert rows
    for raw, audit in db.execute('SELECT prediction,audit FROM events ORDER BY ordinal DESC'):
        prediction = json.loads(raw)
        for comp in json.loads(audit)['components']:
            if comp['component']==c and comp['output_handle'] and not comp['expired_output_only']:
                return c, rows, (comp['output_handle'], prediction['box_reference_timestamp_us'],
                                 sequence, prediction['decision_timestamp_us'])
    raise ValueError('No active event for control component')


def main():
    import revised_oracle as oracle
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('baseline','optimized'))
    parser.add_argument('database',type=Path)
    parser.add_argument('result',type=Path)
    args=parser.parse_args()
    if args.mode=='optimized':
        from quartet_prefix_kernel import install
        install(oracle)
    with sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        meta={k: json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')}
        config=meta['config']['state']
        c, handles, event=sample(db,meta['sequence_id'])
        started=time.monotonic()
        cpu=time.process_time()
        kernel=oracle.Kernel(db,c)
        states=sha256()
        for h in handles:
            groups,labels=kernel.groups(h)
            states.update(encoded(oracle.fresh_history(groups[labels[-1]],config)))
        group_hash=sha256()
        for h in (handles[-1],handles[0],event[0],handles[len(handles)//2]):
            groups,labels=kernel.groups(h)
            group_hash.update(encoded([labels,[(k,[r['node']['node_id'] for r in v]) for k,v in sorted(groups.items())]]))
        h,ref,sequence,decision=event
        outputs=kernel.outputs(h,ref,config,sequence,decision)
        result=dict(component=c,state_count=len(handles),event_handle=h,output_count=len(outputs),
                    handles_sha256=sha256(encoded(handles)).hexdigest(),states_sha256=states.hexdigest(),
                    groups_sha256=group_hash.hexdigest(),outputs_sha256=sha256(encoded(outputs)).hexdigest())
        measured=dict(wall_seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        measured['peak_virtual_kib']=int(next(r.split()[1] for r in Path('/proc/self/status').read_text().splitlines() if r.startswith('VmPeak:')))
        args.result.write_text(json.dumps(dict(result=result,measured=measured)))


if __name__=='__main__':
    main()
