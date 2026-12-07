"""Count frozen-oracle logical SQL requests from an accepted sealed control.

Only reads metadata/audit JSON. Does not load a witness, calculate a target,
reconstruct a state, run an oracle or measure verifier performance.
"""
from collections import Counter, OrderedDict
from pathlib import Path
import datetime
import hashlib
import json
import sqlite3

P = Path(__file__).resolve().parent
B = Path('/Volumes/Data/test/recover-before-fuse')
database = B / 'teacher-hotpath-candidate-v2-20261022/readback/results/candidate/sequence-0.sqlite'
DB_SHA = '673c6e7d287728d05a80fdcca9a19b9a1924dbff64f41442ec1b0c1b272f667f'
proof_path = B / 'teacher-cache-control-3090-full-readback-20261027T1034/complete-control-readback.json'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):
            h.update(b)
    return h.hexdigest()

assert sha(proof_path) == '574831631f21fdf982548d4103053d9ea18e5e6474770142ec480af77507aea3'
proof = json.loads(proof_path.read_bytes())
assert proof['control_qualified'] and proof['all_registered_artifact_SHA_read_back']
for row in proof['artifacts'].values():
    assert sha(Path(row['path'])) == row['sha256']
assert database.stat().st_size == 57012224 and sha(database) == DB_SHA
assert not any(p.is_symlink() for p in (database,*database.parents))
assert not any(Path(str(database)+s).exists() for s in ('-wal','-journal','-shm'))
oracle = P.parent / 'control-inputs/source/independent-storage-v2/oracle.py'
assert sha(oracle) == '686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'
requests = Counter()
history = []
def request(key):
    requests[key] += 1
    history.append(key)
event_counts = []
with sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
    for ordinal,raw in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
        assert ordinal == len(event_counts)
        audit = json.loads(raw)
        before = sum(requests.values())
        labels = 0
        selections = 0
        for selection in audit['allocation_trace']:
            training = selection['allocation_training']
            context = training['causal_search_context']
            for key in context['components']:
                request(('members',int(key),None))
            for record in training['candidates']:
                component = record['component']
                n = context['components'][str(component)]['nodes']
                assert type(n) is int and n >= 0
                request(('observations',component,n))
                request(('potentials',component,n))
                labels += 1
            selections += 1
        event_counts.append({'event':ordinal,'labels':labels,'selections':selections,
                             'logical_requests':sum(requests.values())-before})
assert len(event_counts) == 8 and sum(r['labels'] for r in event_counts) == 26049
assert sha(database) == DB_SHA
families = {}
for family in ('members','observations','potentials'):
    counts = [count for (kind,_,_),count in requests.items() if kind == family]
    total = sum(counts)
    families[family] = dict(logical_requests=total,distinct_query_parameter_keys=len(counts),
                            repeated_logical_requests=total-len(counts),
                            repeated_fraction=(total-len(counts))/total if total else None)
total = sum(requests.values())
lru = []
for capacity in (64,128,256,512):
    cache = OrderedDict(); hits = misses = 0
    for key in history:
        if key in cache:
            hits += 1; cache.move_to_end(key)
        else:
            misses += 1; cache[key] = None
            if len(cache)>capacity:cache.popitem(last=False)
    lru.append({'entry_capacity':capacity,'key_only_hits':hits,'key_only_misses':misses,'key_only_hit_fraction':hits/total})
result = {'at':datetime.datetime.now().astimezone().isoformat(),
          'accepted_control_task':'47a9824bebf44f5bb23223af188a4764',
          'control_receipt':{'path':str(proof_path),'sha256':sha(proof_path)},
          'database':{'path':str(database),'bytes':database.stat().st_size,'SHA_before_and_after':DB_SHA},
          'frozen_oracle':{'path':str(oracle),'sha256':sha(oracle),'query_lines':[347,359,361]},
          'derivation':'Follow only the frozen oracle loop request keys. nodes uses the stored causal context field whose equality to the before-witness nodes was checked by the previously accepted original control.',
          'events':event_counts,'families':families,'total_logical_requests':total,
          'distinct_keys':len(requests),'key_only_LRU_scenarios_ignoring_byte_evictions':lru,'repeated_logical_requests':total-len(requests),
          'most_repeated_keys':[{'family':k[0],'component':k[1],'prefix_nodes':k[2],'requests':n} for k,n in requests.most_common(10)],
          'interpretation':'Repeated request opportunity, not measured cache hits, cost share or speedup. Bounded LRU and byte capacity may cause additional misses.',
          'actual_verifier_SQL_executions_observed':False,'witnesses_loaded':False,
          'numerical_oracle_executed':False,'targets_or_states_recomputed':False,
          'end_to_end_speedup_measured':False,'teacher_changed':False,'full46_qualified':False}
out=P/'accepted-eight-event-logical-query-repetition-with-LRU.json'
with out.open('x') as f:
    json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({'output':str(out),'families':families,'total_logical_requests':total,'distinct_keys':len(requests),'key_only_LRU':lru,'metadata_only':True}))
