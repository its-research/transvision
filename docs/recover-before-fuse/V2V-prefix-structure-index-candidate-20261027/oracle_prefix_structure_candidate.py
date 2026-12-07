"""Read-only, fresh-history continuous-state oracle; no production imports.

This checks conditional state arithmetic and chosen outputs, not identity search
optimality, residual mass bounds, equal resources, or paper performance.
"""
import hashlib
import json
import math
import sqlite3
from collections import OrderedDict
from pathlib import Path

import numpy as np

ATOL = RTOL = 1e-8


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def wrap(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


def predict(mean, cov, dt, noise):
    transition = np.eye(9)
    transition[0, 7] = transition[1, 8] = dt
    return transition @ mean, transition @ cov @ transition.T + np.eye(9) * noise * abs(dt)


def fresh_history(rows, config):
    """Always begin at original observations, with no cached branch state."""
    assert rows
    rows = sorted(rows, key=lambda r: (r['state_us'], r['node']['source_id'], r['node']['node_id']))
    mean = np.array(rows[0]['mean'], dtype=np.float64, copy=True)
    cov = np.array(rows[0]['covariance'], dtype=np.float64, copy=True)
    previous = rows[0]['state_us']
    for row in rows[1:]:
        mean, cov = predict(mean, cov, (row['state_us'] - previous) / 1e6, config['process_noise'])
        observation = np.array(row['mean'], dtype=np.float64, copy=True)
        observation[6] = mean[6] + wrap(observation[6] - mean[6])
        # Solve information equations independently of production CI helpers.
        left = np.linalg.solve(cov, np.eye(9))
        right = np.linalg.solve(np.array(row['covariance'], dtype=np.float64), np.eye(9))
        weight = config['ci_weight']
        info = weight * left + (1 - weight) * right
        vector = weight * left @ mean + (1 - weight) * right @ observation
        mean = np.linalg.solve(info, vector)
        cov = np.linalg.solve(info, np.eye(9))
        cov = (cov + cov.T) / 2
        mean[6] = wrap(mean[6])
        previous = row['state_us']
    assert np.isfinite(mean).all() and np.isfinite(cov).all()
    np.linalg.cholesky(cov)
    return dict(mean=mean, covariance=cov, first_us=rows[0]['state_us'], last_us=previous,
                last_order=[previous, rows[-1]['node']['source_id'], rows[-1]['node']['node_id']],
                max_score=max(r['score'] for r in rows))


def close(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    assert np.allclose(actual, expected, atol=ATOL, rtol=RTOL), 'conditional state numerical mismatch'
    return float(np.max(np.abs(actual - expected))) if actual.size else 0.


class Kernel:
    def __init__(self, db, component):
        assert component is None or (type(component) is int and component >= 0)
        self.db, self.prefix = db, ('' if component is None else f'pc{component}_')
        self._prefix_records = OrderedDict()
        self._potential_membership = OrderedDict()
        self.rows = {i: json.loads(raw) for i, raw in db.execute(f'SELECT i,raw FROM {self.prefix}observations')}

    def _prefix_record(self, handle):
        cache = self._prefix_records
        if handle in cache:
            cache.move_to_end(handle)
            return cache[handle]
        record = self.db.execute(f'SELECT h,parent,depth,choice,root,previous_root FROM {self.prefix}prefixes WHERE h=?', (handle,)).fetchone()
        cache[handle] = record
        if len(cache) > 65536:
            cache.popitem(last=False)
        return record

    def _has_potential(self, i, choice):
        cache = self._potential_membership
        key = (i, choice)
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        present = self.db.execute(f'SELECT 1 FROM {self.prefix}potentials WHERE i=? AND p=?', (i, choice)).fetchone() is not None
        cache[key] = present
        if len(cache) > 65536:
            cache.popitem(last=False)
        return present

    def groups(self, handle):
        path, seen = [], set()
        while handle:
            assert handle not in seen
            seen.add(handle)
            record = self._prefix_record(handle)
            assert record is not None
            path.append(record)
            handle = record[1]
        labels, groups, latest = [], {}, {}
        for h, parent, depth, choice, stored_root, stored_previous in reversed(path):
            i = len(labels)
            assert depth == i + 1 and -1 <= choice < i
            root = i if choice == -1 else labels[choice]
            assert stored_root == root and stored_previous == latest.get(root)
            assert self._has_potential(i, choice)
            row = self.rows[i]
            # Each identity can contain at most one detection per source frame.
            slot = (row['node']['source_id'], row['node']['frame_id'])
            assert all((x['node']['source_id'], x['node']['frame_id']) != slot for x in groups.get(root, []))
            labels.append(root)
            groups.setdefault(root, []).append(row)
            latest[root] = h
        return groups, labels

    def outputs(self, handle, reference, config, sequence, decision):
        groups, _ = self.groups(handle)
        result = []
        for root, rows in sorted(groups.items()):
            assert all(r['node']['information_us'] <= r['node']['arrival_us'] <= decision for r in rows)
            state = fresh_history(rows, config)
            score = max(r['score'] * config['survival_per_second'] ** (max(0, reference-r['state_us'])/1e6) for r in rows)
            if state['max_score'] < config['birth_score'] or score < config['prune_score'] or max(0, reference-state['last_us']) > config['max_age_us']:
                continue
            mean, cov = predict(state['mean'], state['covariance'], (reference-state['last_us'])/1e6, config['process_noise'])
            origin = self.rows[root]
            result.append(dict(track_id=sequence + ':' + digest(['forest-birth', origin['node']['node_id']])[:24],
                               class_label=('car', 'bicycle', 'pedestrian')[int(np.argmax(origin['features'][138:141]))], mean=mean, covariance=cov, score=score))
        return result


"""Independent prefix metadata validation only. Never reads Gaussian state payloads."""
from array import array

class PersistentIntMap:
    def __init__(self, size):
        self.bits = max(1, (max(1, size)-1).bit_length())
        self.left, self.right, self.value = array('q',[0]), array('q',[0]), array('q',[0])
    def get(self, version, key):
        assert 0 <= key < (1 << self.bits)
        for shift in range(self.bits-1,-1,-1):
            version = (self.right if (key >> shift)&1 else self.left)[version]
            if not version: return 0
        return self.value[version]
    def put(self, version, key, value):
        assert 0 <= key < (1 << self.bits) and value > 0
        path=[]
        for shift in range(self.bits-1,-1,-1):
            bit=(key >> shift)&1;path.append((version,bit))
            version=(self.right if bit else self.left)[version]
        self.left.append(0);self.right.append(0);self.value.append(value);node=len(self.value)-1
        for old,bit in reversed(path):
            self.left.append(self.left[old] if bit else node)
            self.right.append(node if bit else self.right[old]);self.value.append(0);node=len(self.value)-1
        return node

class PrefixValidationIndex:
    def __init__(self, kernel):
        self.kernel=kernel
        self.depth={0:0};self.root={};self.previous={};self.up={0:()}
        self.versions={0:0};self.slots={}
        slot_ids={}
        for row in kernel.rows.values():
            slot=(row['node']['source_id'],row['node']['frame_id'])
            if slot not in slot_ids:slot_ids[slot]=len(slot_ids)
        self.root_map=PersistentIntMap(len(kernel.rows));self.slot_map=PersistentIntMap(len(slot_ids))
        records=kernel.db.execute(f'SELECT h,parent,depth,choice,root,previous_root FROM {kernel.prefix}prefixes ORDER BY depth,h')
        for h,parent,depth,choice,stored_root,stored_previous in records:
            if h==0:
                # Original groups treats handle0 as empty without dereferencing it.
                continue
            assert type(h) is int and h>0 and h not in self.depth
            assert type(parent) is int and parent in self.depth
            assert type(depth) is int and depth==self.depth[parent]+1
            i=depth-1;assert type(choice) is int and -1<=choice<i and i in kernel.rows
            root=i if choice==-1 else self.root[self.ancestor(parent,choice+1)]
            previous=self.root_map.get(self.versions[parent],root) or None
            assert stored_root==root and stored_previous==previous
            assert kernel._has_potential(i,choice)
            row=kernel.rows[i];slot=slot_ids[(row['node']['source_id'],row['node']['frame_id'])]
            slot_version=self.slots[previous] if previous is not None else 0
            assert not self.slot_map.get(slot_version,slot),'duplicate source frame in identity'
            self.slots[h]=self.slot_map.put(slot_version,slot,1)
            self.depth[h]=depth;self.root[h]=root;self.previous[h]=previous
            self.versions[h]=self.root_map.put(self.versions[parent],root,h)
            jumps=[parent];level=1
            while jumps[-1] and len(self.up[jumps[-1]])>=level:
                jumps.append(self.up[jumps[-1]][level-1]);level+=1
            self.up[h]=tuple(jumps)
    def ancestor(self,handle,target_depth):
        assert handle in self.depth and 0<target_depth<=self.depth[handle]
        distance=self.depth[handle]-target_depth;level=0
        while distance:
            if distance&1:handle=self.up[handle][level]
            distance>>=1;level+=1
        return handle
    def history(self,handle):
        assert handle in self.previous
        root=self.root[handle];rows=[]
        while handle is not None:
            assert self.root[handle]==root
            rows.append(self.kernel.rows[self.depth[handle]-1]);handle=self.previous[handle]
        rows.reverse();return rows
    def packed_bytes(self):
        return sum(len(a)*a.itemsize for m in (self.root_map,self.slot_map) for a in (m.left,m.right,m.value))


def verify_database(path, expected_sha256, progress=lambda x: None):
    path = Path(path)
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            sha.update(block)
    assert sha.hexdigest() == expected_sha256
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        config, sequence = meta['config']['state'], meta['sequence_id']
        kernels = OrderedDict()
        def kernel(c):
            if c not in kernels:
                kernels[c] = Kernel(db, c)
                if len(kernels) > 4:
                    kernels.popitem(last=False)
            kernels.move_to_end(c)
            return kernels[c]
        counts = dict(states=0, events=0, predictions=0, max_abs_error=0.)
        catalog = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='component_catalog'").fetchone()
        component_ids = [c for c, in db.execute('SELECT component FROM component_catalog ORDER BY component')] if catalog else [None]
        for component in component_ids:
            k = kernel(component)
            structure = PrefixValidationIndex(k)
            for handle, payload in db.execute(f'SELECT h,payload FROM {k.prefix}states ORDER BY h'):
                expected = fresh_history(structure.history(handle), config)
                stored = json.loads(payload)
                for key in ('mean', 'covariance'):
                    counts['max_abs_error'] = max(counts['max_abs_error'], close(stored[key], expected[key]))
                for key in ('first_us', 'last_us', 'last_order', 'max_score'):
                    assert stored[key] == expected[key]
                counts['states'] += 1
            del structure
            progress(dict(sequence=sequence, component=component, **counts))
        for raw_prediction, raw_audit in db.execute('SELECT prediction,audit FROM events ORDER BY ordinal'):
            prediction, audit = json.loads(raw_prediction), json.loads(raw_audit)
            reference, decision = prediction['box_reference_timestamp_us'], prediction['decision_timestamp_us']
            expected = []
            summaries = audit['components'] if catalog else [dict(component=None, nodes=audit['observation_count'], output_handle=audit['output_handle'], expired_output_only=False)]
            for component in summaries:
                k = kernel(component['component'])
                _, labels = k.groups(component['output_handle'])
                assert len(labels) == component['nodes']
                last_time = max((k.rows[i]['state_us'] for i in range(component['nodes'])), default=None)
                expired = bool(catalog) and last_time is not None and reference-last_time > config['max_age_us']
                assert expired == component['expired_output_only']
                if not expired:
                    expected.extend(k.outputs(component['output_handle'], reference, config, sequence, decision))
            expected.sort(key=lambda p: p['track_id'])
            actual = sorted(prediction['predictions'], key=lambda p:p['track_id'])
            assert len({p['track_id'] for p in actual})==len(actual)
            assert len(actual) == len(expected)
            for got, want in zip(actual, expected):
                assert got['track_id'] == want['track_id'] and got['class_label'] == want['class_label']
                for key in ('mean', 'covariance', 'score'):
                    counts['max_abs_error'] = max(counts['max_abs_error'], close(got[key], want[key]))
                counts['predictions'] += 1
            counts['events'] += 1
        assert counts['events'] and counts['states']
        return dict(sequence=sequence, database_sha256=expected_sha256, **counts,
                    atol=ATOL, rtol=RTOL, stored_states_and_chosen_outputs_checked=True,
                    identity_search_and_partition_bound_acceptance=False, paper_performance_complete=False)
    finally:
        db.close()
