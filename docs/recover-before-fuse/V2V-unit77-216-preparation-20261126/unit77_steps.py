"""Step receipts for the four-process unit 77 oracle, without modifying its code."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import types

ORACLE = '323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
STATES, EVENTS = 83753, 310


def observe_function(code, counters, on_entry, on_step, on_return):
    monitor = sys.monitoring
    tool = next(i for i in range(6) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, 'unit77_steps')
    pending = None
    entered = False

    def line(current, number):
        nonlocal pending, entered
        frame = sys._getframe(1)
        if current is not code or frame.f_code is not code:
            raise RuntimeError('Unexpected monitoring frame')
        if not entered:
            on_entry(frame)
            entered = True
        if pending is not None:
            on_step(pending, frame)
            pending = None
        pending = counters.get(number)

    def finish(current, offset, result):
        if pending is not None:
            raise RuntimeError('Unobserved final counter')
        on_return(result)

    monitor.register_callback(tool, monitor.events.LINE, line)
    monitor.register_callback(tool, monitor.events.PY_RETURN, finish)
    monitor.set_local_events(tool, code, monitor.events.LINE | monitor.events.PY_RETURN)


class Writer:
    def __init__(self, directory, attempt):
        self.directory, self.attempt = directory, attempt
        self.states = self.events = self.predictions = 0
        self.fd = None

    def start(self, frame):
        parent = frame.f_back
        if (parent.f_code.co_name != '_verify_worker' or parent.f_locals['workers'] != 4 or
                type(parent.f_locals['rank']) is not int or parent.f_locals['rank'] not in range(4)):
            raise RuntimeError('Step source is not a bound numerical worker')
        self.rank = parent.f_locals['rank']
        self.fd = os.open(self.directory / f'rank-{self.rank}.jsonl',
                          os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.record('start')

    def record(self, kind, **extra):
        row = dict(attempt=self.attempt, rank=self.rank, pid=os.getpid(), kind=kind,
                   unix_ns=time.time_ns(), step=self.states+self.events,
                   states=self.states, events=self.events, predictions=self.predictions, **extra)
        blob = (json.dumps(row, separators=(',', ':'))+'\n').encode()
        if os.write(self.fd, blob) != len(blob):
            raise OSError('Short step record write')
        if kind in ('start','event','end') or self.states % 1024 == 0:
            os.fdatasync(self.fd)

    def complete(self, kind, frame):
        local = frame.f_locals
        counts = local['counts']
        if (counts['states'] != self.states + (kind=='state') or
                counts['events'] != self.events + (kind=='event') or
                counts['predictions'] < self.predictions):
            raise RuntimeError('Noncontiguous numerical step')
        self.states, self.events, self.predictions = (counts[k] for k in ('states','events','predictions'))
        if kind == 'state':
            self.record(kind, component=local['component'], handle=local['handle'])
        else:
            self.record(kind)

    def end(self, result):
        if (self.states,self.events,self.predictions) != tuple(result[k] for k in ('states','events','predictions')):
            raise ValueError('Final numerical counters differ from steps')
        self.record('end')
        os.close(self.fd)


def install():
    path = Path(os.environ['RBF_STEP_ORACLE'])
    attempt = os.environ['RBF_STEP_ATTEMPT']
    if not re.fullmatch('[0-9a-f]{32}', attempt):
        raise ValueError('Invalid invocation identity')
    armed = set()

    def audit(event, args):
        if event!='exec':
            return
        module = args[0]
        if module.co_filename!=str(path) or module.co_name!='<module>':
            return
        functions = [x for x in module.co_consts if isinstance(x,types.CodeType) and x.co_name=='verify_database']
        if len(functions)!=1 or functions[0] in armed:
            return
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest()!=ORACLE:
            raise ValueError('Oracle source differs')
        lines = source.decode().splitlines()
        positions = {}
        for name, field in [('state','states'),('event','events')]:
            target = f"counts['{field}'] += 1"
            matches = [n for n,s in enumerate(lines,1) if s.strip()==target]
            if len(matches)!=1:
                raise ValueError('Ambiguous completion point: '+field)
            positions[matches[0]] = name
        code = functions[0]
        writer = Writer(Path('/result/steps'), attempt)
        observe_function(code, positions, writer.start, writer.complete, writer.end)
        armed.add(code)
    sys.addaudithook(audit)


def summary(directory, report=None):
    ranks = {}
    attempt = None
    for rank in range(4):
        path = directory / f'rank-{rank}.jsonl'
        if not path.exists() and report is None:
            continue
        previous = None
        with path.open('rb') as stream:
            for raw in stream:
                if not raw.endswith(b'\n') and report is None:
                    break
                row = json.loads(raw)
                if attempt is None:
                    attempt = row['attempt']
                assert row['attempt']==attempt and row['rank']==rank
                assert row['step']==row['states']+row['events']
                if previous is None:
                    assert row['kind']=='start' and row['step']==row['predictions']==0
                else:
                    kind = row['kind']
                    assert previous['kind']!='end' and kind in ('state','event','end')
                    assert row['pid']==previous['pid'] and row['predictions']>=previous['predictions']
                    assert row['states']==previous['states']+(kind=='state')
                    assert row['events']==previous['events']+(kind=='event')
                previous = row
        if previous is not None:
            ranks[rank] = previous
    total = {k:sum(v[k] for v in ranks.values()) for k in ('states','events','predictions')}
    if report is not None:
        assert len(ranks)==4
        for shard in report['parallel_execution']['shards']:
            last = ranks[shard['rank']]
            assert last['pid']==shard['pid'] and last['kind']=='end'
            assert all(last[k]==shard['result'][k] for k in total)
        assert all(total[k]==report['result'][k] for k in total)
        assert total['states']==STATES and total['events']==EVENTS
    return dict(attempt=attempt, observed_at=datetime.datetime.now().astimezone().isoformat(),
                completed=total, total_states=STATES, total_events=EVENTS, by_rank=ranks)


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        writer=Writer(directory,'a'*32)
        def sample_states():
            counts=dict(states=0,events=0,predictions=0)
            component=17
            for handle in (1,2,3):
                counts['states'] += 1
            for _ in range(2):
                counts['predictions'] += 5
                counts['events'] += 1
            return counts
        import inspect
        lines,start=inspect.getsourcelines(sample_states)
        points={start+i:kind for i,s in enumerate(lines) for field,kind in [('states','state'),('events','event')]
                if s.strip()==f"counts['{field}'] += 1"}
        assert len(points)==2
        def _verify_worker(rank,workers):
            return sample_states()
        observe_function(sample_states.__code__, points, writer.start, writer.complete, writer.end)
        assert _verify_worker(1,4)==dict(states=3,events=2,predictions=10)
        log=directory/'rank-1.jsonl'
        data=log.read_bytes().splitlines(keepends=True)
        assert [json.loads(x)['kind'] for x in data]==['start','state','state','state','event','event','end']
        assert summary(directory)['completed']==dict(states=3,events=2,predictions=10)
        log.write_bytes(b''.join(data[:2]+data[3:]))
        try:
            summary(directory)
        except AssertionError:
            pass
        else:
            raise AssertionError('Missing step accepted')
    print('Synthetic state, event, prediction, end, and gap checks passed')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    else:
        print(json.dumps(summary(Path(sys.argv[1])),indent=2))
