#!/bin/bash
set -eu
umask 077
test "$(uname -s)" = Linux
scratch=$(mktemp -d)
cd "$scratch"
export TMPDIR="$scratch"
export PYTHONDONTWRITEBYTECODE=1
cat > 'ordered_teacher_candidate_pool.py' <<'RBF_EOF_SOURCE'
"""Unqualified candidate-verification pool; never dispatches an experiment.

The original trajectory parent must retain every assertion and serial state
transition. This module alone is neither a trajectory oracle nor admission.
"""
import atexit
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sqlite3

NUMERIC_SHA='2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
_WORKER=None

def require(ok,message):
    if not ok:raise ValueError(message)

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def identity(path):
    s=Path(path).stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def pinned_module(name,path,expected):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and fingerprint(path)==expected,'pinned worker source')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def initialize_worker(numeric_path,reader_path,reader_sha,database,db_identity,sequence):
    global _WORKER
    database=Path(database)
    require(database.is_file() and not database.is_symlink() and identity(database)==tuple(db_identity),'worker database identity')
    numeric=pinned_module('unmodified_worker_teacher_numeric',numeric_path,NUMERIC_SHA)
    reader=pinned_module('pinned_worker_compact_reader',reader_path,reader_sha)
    db=sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
    atexit.register(db.close)
    _WORKER=(numeric,reader,db,database,tuple(db_identity),sequence)

def verify_one(job):
    require(_WORKER is not None,'initialized worker')
    numeric,reader,db,database,db_identity,sequence=_WORKER
    require(identity(database)==db_identity,'database stable before candidate')
    index,record,context,config,job_sha=job
    require(hashlib.sha256(canonical([index,record,context,config])).hexdigest()==job_sha,'candidate input identity')
    refs=set()
    def witness(key):
        row=db.execute('SELECT raw_bytes FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()
        require(row is not None,'worker raw witness exists')
        raw=reader.decode(db,key)
        require(len(raw)==row[0] and hashlib.sha256(raw).hexdigest()==key,'worker full raw witness SHA')
        value=json.loads(raw)
        require(numeric.canonical(value)==raw and value['sequence_id']==sequence,'worker canonical same-sequence witness')
        refs.add(key);return value
    result=numeric.verify_candidate(record,context,config,witness)
    expected={record['probe_witness']['before_sha256'],record['probe_witness']['after_sha256']}
    require(refs==expected,'unchanged numeric witness reference coverage')
    require(identity(database)==db_identity,'database stable after candidate')
    return dict(index=index,input_sha256=job_sha,numeric_source_sha256=NUMERIC_SHA,
                witness_refs=sorted(refs),result=result)

class OrderedSelection:
    """Speculate candidate work; expose results only in original record order."""
    def __init__(self,owner,records,context,config):
        require(records and not owner.poisoned and owner.active is None,'one nonempty current selection')
        self.owner=owner;self.records=deepcopy(records);self.jobs={};self.next=0
        self.context,self.config=deepcopy(context),deepcopy(config)
        self.submitted=0
        self.window=max(1,getattr(owner,'submission_window',len(self.records)))
        owner.active=self
        try:
            self.fill_window()
        except BaseException:
            owner.poisoned=True;raise

    def fill_window(self):
        # Each process receives a separately unpickled copy; parent snapshots
        # remain unchanged for the entire selection. No numeric result is reused.
        while self.submitted<len(self.records) and len(self.jobs)<self.window:
            index=self.submitted;record=self.records[index]
            ctx,cfg=self.context,self.config
            digest=hashlib.sha256(canonical([index,record,ctx,cfg])).hexdigest()
            self.jobs[index]=(digest,self.owner.executor.submit(verify_one,(index,record,ctx,cfg,digest)))
            self.submitted+=1

    def __enter__(self):return self

    def result(self,record):
        try:
            index=self.next
            require(self.owner.active is self and not self.owner.poisoned,'active unfailed selection')
            require(index<len(self.records) and canonical(record)==canonical(self.records[index]),'original candidate result order')
            digest,future=self.jobs[index];row=future.result()
            require(set(row)=={'index','input_sha256','numeric_source_sha256','witness_refs','result'},'complete worker result schema')
            require(type(row['index']) is int and row['index']==index and row['input_sha256']==digest,'returned candidate identity')
            require(row['numeric_source_sha256']==NUMERIC_SHA,'original numerical source retained')
            expected=sorted({record['probe_witness']['before_sha256'],record['probe_witness']['after_sha256']})
            require(row['witness_refs']==expected,'complete worker reference coverage')
            self.owner.worker_refs.update(expected);self.next+=1
            del self.jobs[index]
            self.fill_window()
            return row['result']
        except BaseException:
            self.owner.poisoned=True;raise

    def __exit__(self,kind,value,traceback):
        incomplete=self.next!=len(self.records)
        self.owner.active=None
        if kind is not None or incomplete:
            self.owner.poisoned=True
            for _,future in self.jobs.values():
                cancel=getattr(future,'cancel',None)
                if cancel is not None:cancel()
            if kind is None:raise ValueError('unconsumed original candidates')
        return False

class CandidateVerifierPool:
    def __init__(self,numeric_path,reader_path,reader_sha,database,database_sha,sequence,workers):
        require(type(workers) is int and workers in (2,4,8),'explicit qualified pool size candidate')
        require(type(sequence) is str and sequence.isdigit() and len(sequence)==4,'explicit original sequence')
        require(fingerprint(numeric_path)==NUMERIC_SHA and fingerprint(reader_path)==reader_sha,'original worker source identities')
        self.database=Path(database)
        require(self.database.is_file() and not self.database.is_symlink(),'regular admitted database')
        self.database_identity=identity(database)
        require(fingerprint(database)==database_sha,'full independently admitted database SHA')
        require(identity(database)==self.database_identity,'database stable across full admission SHA')
        self.poisoned=False;self.active=None;self.worker_refs=set()
        self.submission_window=2*workers
        self.executor=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize_worker,initargs=(str(numeric_path),str(reader_path),reader_sha,str(database),self.database_identity,sequence))

    def __enter__(self):return self

    def selection(self,records,context,config):
        return OrderedSelection(self,records,context,config)

    def assert_complete_parent_refs(self,parent_refs):
        require(not self.poisoned and self.active is None,'all candidate selections complete')
        require(self.worker_refs<=set(parent_refs),'original parent must retain complete witness reference union')
        require(identity(self.database)==self.database_identity,'database stable after all selections')

    def __exit__(self,kind,value,traceback):
        if kind is not None:self.poisoned=True
        self.executor.shutdown(wait=True)
        return False

RBF_EOF_SOURCE
cat > 'ordered_teacher_trajectory_adapter.py' <<'RBF_EOF_SOURCE'
"""Unqualified, Linux-only candidate-call overlay for the frozen trajectory.

No dispatch, input download, numerical implementation, or task mutation here.
Real worker and full original/candidate comparisons remain separate gates.
"""
import ast
import copy
import hashlib
import inspect
import platform
from pathlib import Path
import sys

TRAJECTORY_SHA = '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
NUMERIC_SHA = '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
ORPHAN_MESSAGE = 'orphan or unverified witness rows'
OWNER = '_ordered_teacher_pool'
SELECTION = '_ordered_teacher_selection'


def require(value, message):
    if not value:
        raise ValueError(message)


def shape(node):
    return ast.dump(node, include_attributes=False)


def linux_only():
    require(platform.system() == 'Linux' and not sys.flags.optimize,
            'Linux with assertions enabled required; never compute on Mac')


def rewrite_lists(node, change):
    """Replace statements within their original block, including try bodies."""
    for field, value in ast.iter_fields(node):
        if isinstance(value, list):
            result = []
            for child in value:
                if isinstance(child, ast.stmt):
                    replacement = change(child)
                    result.extend(replacement)
                    for item in replacement:
                        rewrite_lists(item, change)
                else:
                    result.append(child)
                    if isinstance(child, ast.AST):
                        rewrite_lists(child, change)
            setattr(node, field, result)
        elif isinstance(value, ast.AST):
            rewrite_lists(value, change)


def overlay_function(function):
    """Pure AST preparation; contains no database access or oracle execution."""
    linux_only()
    require(isinstance(function, ast.FunctionDef) and function.name == 'verify_database',
            'original verify_database function required')
    require([a.arg for a in function.args.args] == ['path', 'expected_sha256', 'progress'],
            'original function signature required')
    require(not any(isinstance(n, ast.Name) and n.id in (OWNER, SELECTION)
                    for n in ast.walk(function)), 'reserved overlay names already used')
    original = copy.deepcopy(function)
    candidate = copy.deepcopy(function)
    loops = [n for n in ast.walk(candidate) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'record'
             and isinstance(n.iter, ast.Name) and n.iter.id == 'records']
    require(len(loops) == 1 and not loops[0].orelse, 'one original candidate loop required')
    calls = [n for n in ast.walk(candidate) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == 'numeric'
             and n.func.attr == 'verify_candidate']
    require(len(calls) == 1 and calls[0] in list(ast.walk(loops[0])),
            'one original numerical call inside candidate loop required')
    expected = ast.parse('numeric.verify_candidate(record, context, config, witness)', mode='eval').body
    require(shape(calls[0]) == shape(expected), 'original numerical arguments required')
    guards = [n for n in ast.walk(candidate) if isinstance(n, ast.Assert)
              and isinstance(n.msg, ast.Constant) and n.msg.value == ORPHAN_MESSAGE]
    require(len(guards) == 1, 'original complete orphan-witness assertion required')
    require(isinstance(guards[0].test, ast.Compare)
            and len(guards[0].test.comparators) == 1
            and isinstance(guards[0].test.comparators[0], ast.Name)
            and guards[0].test.comparators[0].id == 'refs', 'original parent reference set required')
    calls[0].func = ast.Attribute(value=ast.Name(id=SELECTION, ctx=ast.Load()),
                                  attr='result', ctx=ast.Load())
    calls[0].args = [ast.Name(id='record', ctx=ast.Load())]
    wrapped_loop = loops[0]
    marker = ast.parse(OWNER + '.assert_complete_parent_refs(refs)').body[0]
    changed = [0, 0]

    def insert(node):
        if node is wrapped_loop:
            changed[0] += 1
            # Deep-copy prevents recursively finding and wrapping this loop again.
            return [ast.With(items=[ast.withitem(
                context_expr=ast.parse(OWNER + '.selection(records, context, config)', mode='eval').body,
                optional_vars=ast.Name(id=SELECTION, ctx=ast.Store()))],
                body=[copy.deepcopy(node)], type_comment=None)]
        if node is guards[0]:
            changed[1] += 1
            return [copy.deepcopy(node), copy.deepcopy(marker)]
        return [node]

    rewrite_lists(candidate, insert)
    require(changed == [1, 1], 'exactly one loop wrapper and one extra reference gate required')
    restored = restore_function(candidate)
    require(shape(restored) == shape(original), 'all original statements and assertions must round-trip exactly')
    return ast.fix_missing_locations(candidate)


def restore_function(function):
    """Remove only this overlay, for independently inspectable AST comparison."""
    linux_only()
    restored = copy.deepcopy(function)
    found = [0, 0, 0]
    selection_call = ast.parse(OWNER + '.selection(records, context, config)', mode='eval').body
    marker = ast.parse(OWNER + '.assert_complete_parent_refs(refs)').body[0]

    def remove(node):
        if isinstance(node, ast.With) and len(node.items) == 1:
            item = node.items[0]
            if shape(item.context_expr) == shape(selection_call):
                require(isinstance(item.optional_vars, ast.Name) and item.optional_vars.id == SELECTION,
                        'original selection binding required')
                require(len(node.body) == 1 and isinstance(node.body[0], ast.For),
                        'only original record loop may be wrapped')
                found[0] += 1
                return [copy.deepcopy(node.body[0])]
        if shape(node) == shape(marker):
            found[1] += 1
            return []
        return [node]

    rewrite_lists(restored, remove)
    for node in ast.walk(restored):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == SELECTION:
                require(shape(node) == shape(ast.parse(SELECTION + '.result(record)', mode='eval').body),
                        'exact ordered result call required')
                original = ast.parse('numeric.verify_candidate(record, context, config, witness)', mode='eval').body
                node.func, node.args, node.keywords = original.func, original.args, original.keywords
                found[2] += 1
    require(found == [1, 1, 1], 'exact overlay must be present once')
    return ast.fix_missing_locations(restored)


def bind_original(module, source_path, pool):
    """Return an overlay callable; caller owns admitted input and pool lifetime."""
    linux_only()
    path = Path(source_path)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TRAJECTORY_SHA, 'frozen trajectory source required')
    require(Path(module.__file__).resolve() == path.resolve(), 'loaded original module path required')
    tree = ast.parse(raw)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_database']
    require(len(functions) == 1, 'one frozen original function required')
    require(shape(ast.parse(inspect.getsource(module.verify_database)).body[0]) == shape(functions[0]),
            'loaded parent function must still match frozen source')
    numeric = Path(module.numeric.__file__)
    require(hashlib.sha256(numeric.read_bytes()).hexdigest() == NUMERIC_SHA,
            'loaded original numeric source required')
    candidate = overlay_function(functions[0])
    namespace = dict(vars(module))
    namespace[OWNER] = pool
    exec(compile(ast.Module(body=[candidate], type_ignores=[]),
                 '<unqualified-ordered-candidate-overlay>', 'exec', optimize=0), namespace)
    return namespace['verify_database']

RBF_EOF_SOURCE
cat > 'event_candidate_timing.py' <<'RBF_EOF_SOURCE'
"""Linux diagnostic sidecar. One exclusive output file per sequence and event."""

import json
import os
import sys
import time


def clock():
    return time.perf_counter_ns(), time.thread_time_ns()


def elapsed(start):
    wall, cpu = clock()
    return wall - start[0], cpu - start[1]


class Calls:
    def __init__(self):
        self.calls = self.wall = self.cpu = 0

    def call(self, function, *args):
        start = clock()
        try:
            return function(*args)
        finally:
            wall, cpu = elapsed(start)
            self.calls += 1
            self.wall += wall
            self.cpu += cpu

    def row(self):
        return dict(calls=self.calls, wall_ns=self.wall, thread_cpu_ns=self.cpu)


def measure_candidate(function, record, context, config, witness):
    reads = Calls()

    def read(key):
        return reads.call(witness, key)

    start = clock()
    result = function(record, context, config, read)
    wall, cpu = elapsed(start)
    return result, dict(worker_pid=os.getpid(), verify_wall_ns=wall,
                        verify_thread_cpu_ns=cpu, witness=reads.row(),
                        recompute_wall_ns=wall - reads.wall,
                        recompute_thread_cpu_ns=cpu - reads.cpu)


class EventTiming:
    def __init__(self, sequence, ordinal, path):
        if sys.platform != "linux" or type(ordinal) is not int or ordinal < 0:
            raise ValueError("Linux and a nonnegative database event ordinal required")
        self.sequence = sequence
        self.ordinal = ordinal
        self.selections = 0
        self.stream = open(path, "x", encoding="utf-8", buffering=1)

    def emit(self, kind, **fields):
        self.stream.write(json.dumps(dict(kind=kind, sequence=self.sequence,
                                          ordinal=self.ordinal, **fields),
                                     allow_nan=False) + "\n")

    def begin(self, count):
        number = self.selections
        self.selections += 1
        self.emit("selection_start", selection=number, expected_candidates=count)
        return number

    def __enter__(self):
        self.emit("diagnostic_start")
        return self

    def __exit__(self, exc_type, value, tb):
        try:
            self.emit("diagnostic_end", selections=self.selections,
                      driver_returned=exc_type is None)
        finally:
            self.stream.close()

RBF_EOF_SOURCE
cat > 'prepare_event_candidate_timing.py' <<'RBF_EOF_SOURCE'
"""Build a separate two-worker diagnostic from independently pinned pool and adapter sources."""

import argparse
import hashlib
from pathlib import Path
import sys


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError("Unexpected source at " + old)
    return source.replace(old, new)


def pool_source(source):
    source = replace(source, "import atexit", "import atexit\nfrom event_candidate_timing import Calls, measure_candidate")
    source = replace(source, "index,record,context,config,job_sha=job",
                     "index,record,context,config,job_sha,timed=job")
    source = replace(source, "    result=numeric.verify_candidate(record,context,config,witness)",
                     """    measurement = None
    if timed:
        result, measurement = measure_candidate(numeric.verify_candidate, record, context, config, witness)
    else:
        result=numeric.verify_candidate(record,context,config,witness)""")
    source = replace(source, "    return dict(index=index", "    row = dict(index=index")
    source = replace(source, "witness_refs=sorted(refs),result=result)",
                     "witness_refs=sorted(refs),result=result)\n    return row, measurement")
    source = replace(source, "def __init__(self,owner,records,context,config):",
                     """def __init__(self,owner,records,context,config,ordinal):
        self.timer = owner.event_timer if ordinal == owner.event_timer.ordinal else None
        if self.timer is not None:
            self.number = self.timer.begin(len(records))
            self.parent_reads = Calls()""")
    source = replace(source, "verify_one,(index,record,ctx,cfg,digest)",
                     "verify_one,(index,record,ctx,cfg,digest,self.timer is not None)")
    source = replace(source, "    def result(self,record):",
                     """    def parent_witness(self, witness, key):
        if self.timer is None:
            return witness(key)
        return self.parent_reads.call(witness, key)

    def result(self,record):""")
    source = replace(source, "digest,future=self.jobs[index];row=future.result()",
                     """digest,future=self.jobs[index]
            if self.timer is None:
                row, measurement = future.result()
            else:
                wait = Calls()
                row, measurement = wait.call(future.result)""")
    source = replace(source, "            self.owner.worker_refs.update",
                     """            if self.timer is not None:
                self.timer.emit("candidate", selection=self.number, index=index, component=record['component'],
                                input_sha256=digest, worker=measurement, parent_ordered_wait=wait.row())
            self.owner.worker_refs.update""")
    source = replace(source, "        return False\n\nclass CandidateVerifierPool",
                     """        if self.timer is not None and not incomplete and kind is None:
            self.timer.emit("selection_end", selection=self.number, received=self.next,
                            parent_witness=self.parent_reads.row())
        return False

class CandidateVerifierPool""")
    source = replace(source, "sequence,workers):", "sequence,workers,*,event_timer):")
    source = replace(source, "workers in (2,4,8)", "workers == 2")
    source = replace(source, "        self.submission_window=2*workers",
                     """        require(event_timer.sequence == sequence, 'diagnostic sequence identity')
        self.event_timer = event_timer
        self.submission_window=2*workers""")
    source = replace(source, "def selection(self,records,context,config):",
                     "def selection(self,records,context,config,ordinal):")
    return replace(source, "return OrderedSelection(self,records,context,config)",
                   "return OrderedSelection(self,records,context,config,ordinal)")


def adapter_source(source):
    # Keep forward and reverse transforms synchronized; the adapter still enforces
    # exact restoration to the frozen parent before the additional read timer.
    source = replace(source, ".selection(records, context, config)'",
                     ".selection(records, context, config, ordinal)'", 2)
    return replace(source, "    namespace = dict(vars(module))", """    loops = [n for n in ast.walk(candidate) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'record'
             and isinstance(n.iter, ast.Name) and n.iter.id == 'records']
    require(len(loops) == 1, 'one candidate loop for parent witness measurement')
    reads = [n for n in ast.walk(loops[0]) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'witness']
    expected_reads = [ast.parse("witness(record['probe_witness'][%r])" % key, mode='eval').body
                      for key in ('before_sha256', 'after_sha256')]
    require(sorted(map(shape, reads)) == sorted(map(shape, expected_reads)), 'two exact parent witness calls')
    for call in reads:
        call.args.insert(0, call.func)
        call.func = ast.parse(SELECTION + '.parent_witness', mode='eval').body
    ast.fix_missing_locations(candidate)
    namespace = dict(vars(module))""")


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Source SHA mismatch for " + str(path))
    return data.decode("utf-8")


def main():
    if sys.platform != "linux":
        raise SystemExit("Build on the admitted Linux node")
    args = argparse.ArgumentParser()
    for name in ("pool", "adapter", "timer"):
        args.add_argument("--" + name, type=Path, required=True)
        args.add_argument("--" + name + "-sha", required=True)
    args.add_argument("--output", type=Path, required=True)
    cfg = args.parse_args()
    files = {"ordered_teacher_candidate_pool.py": pool_source(pinned(cfg.pool, cfg.pool_sha)),
             "ordered_teacher_trajectory_adapter.py": adapter_source(pinned(cfg.adapter, cfg.adapter_sha)),
             "event_candidate_timing.py": pinned(cfg.timer, cfg.timer_sha)}
    for name, text in files.items():
        compile(text, name, "exec")
    cfg.output.mkdir(exist_ok=False)
    for name, text in files.items():
        with (cfg.output / name).open("x", encoding="utf-8") as stream:
            stream.write(text)


if __name__ == "__main__":
    main()

RBF_EOF_SOURCE
cat > 'check_event_candidate_timing.py' <<'RBF_EOF_SOURCE'
"""Linux synthetic protocol check. Run with the generated directory first on sys.path."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

from event_candidate_timing import EventTiming, measure_candidate
from ordered_teacher_candidate_pool import NUMERIC_SHA, OrderedSelection


class TimingChecks(unittest.TestCase):
    def test_result_and_witness_accounting(self):
        def verify(record, context, config, witness):
            return [witness(key) for key in record]

        result, row = measure_candidate(verify, ["a", "b"], {}, {}, str.upper)
        self.assertEqual(result, ["A", "B"])
        self.assertEqual(row["witness"]["calls"], 2)
        for unit in ("wall_ns", "thread_cpu_ns"):
            self.assertEqual(row["verify_" + unit], row["recompute_" + unit] + row["witness"][unit])
            self.assertGreaterEqual(row["recompute_" + unit], 0)
        with self.assertRaises(KeyError):
            measure_candidate(verify, ["a"], {}, {}, {}.__getitem__)

    def test_event_filter_ordered_wait_and_parent_reads(self):
        class Immediate:
            def submit(self, function, job):
                idx, record, ctx, cfg, digest, timed = job
                row = dict(index=idx, input_sha256=digest, numeric_source_sha256=NUMERIC_SHA,
                           witness_refs=["a", "b"], result=idx)
                return SimpleNamespace(result=lambda: (row, {"worker_pid": 123} if timed else None))

        records = [dict(component=i, probe_witness=dict(before_sha256="a", after_sha256="b"))
                   for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timing.jsonl"
            with EventTiming("0016", 8, path) as timer:
                owner = SimpleNamespace(event_timer=timer, active=None, poisoned=False, worker_refs=set(),
                                        executor=Immediate(), submission_window=2)
                for ordinal in (7, 8, 9):
                    with OrderedSelection(owner, records, {}, {}, ordinal) as selection:
                        for i, record in enumerate(records):
                            self.assertEqual(selection.parent_witness(str.upper, "a"), "A")
                            self.assertEqual(selection.result(record), i)
                            self.assertEqual(selection.parent_witness(str.upper, "b"), "B")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            candidates = [r for r in rows if r["kind"] == "candidate"]
            self.assertEqual([r["index"] for r in candidates], [0, 1, 2])
            self.assertEqual([r["parent_ordered_wait"]["calls"] for r in candidates], [1, 1, 1])
            self.assertEqual(rows[-2]["parent_witness"]["calls"], 6)
            self.assertEqual(rows[-1]["selections"], 1)


if __name__ == "__main__":
    if sys.platform != "linux":
        raise SystemExit("Linux test only")
    unittest.main()

RBF_EOF_SOURCE
python3 -I - <<'PY'
from pathlib import Path
import hashlib
# The shell transport adds exactly one terminal LF after each source.
for p in Path(".").glob("*.py"):
    raw = p.read_bytes()
    assert raw.endswith(b"\n")
    p.write_bytes(raw[:-1])
pool = Path("ordered_teacher_candidate_pool.py").read_bytes()
assert hashlib.sha256(pool).hexdigest() == "31617282a9439c93d955ca36c29cebdb186b3e7c52665a97809c6a1e6ab1c867"
adapter = Path("ordered_teacher_trajectory_adapter.py").read_bytes()
assert hashlib.sha1(b"blob " + str(len(adapter)).encode() + b"\0" + adapter).hexdigest() == "832b163c519b03f8315817a7e43a74b64bca7cf0"
PY
sha256sum *.py
digest() { sha256sum "$1" | cut -c1-64; }
python3 -IB prepare_event_candidate_timing.py --pool ordered_teacher_candidate_pool.py --pool-sha "$(digest ordered_teacher_candidate_pool.py)" --adapter ordered_teacher_trajectory_adapter.py --adapter-sha "$(digest ordered_teacher_trajectory_adapter.py)" --timer event_candidate_timing.py --timer-sha "$(digest event_candidate_timing.py)" --output generated
cp check_event_candidate_timing.py generated/
cd generated
python3 -IB - <<'PY'
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import check_event_candidate_timing as checks
suite = unittest.defaultTestLoader.loadTestsFromTestCase(checks.TimingChecks)
if suite.countTestCases() != 2:
    raise RuntimeError("Unexpected synthetic test inventory")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or result.skipped:
    raise SystemExit(1)
PY
sha256sum *.py
echo RBF_SYNTHETIC_CHECK_COMPLETE
