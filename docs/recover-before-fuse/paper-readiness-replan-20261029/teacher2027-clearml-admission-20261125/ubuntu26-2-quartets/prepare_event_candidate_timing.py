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
