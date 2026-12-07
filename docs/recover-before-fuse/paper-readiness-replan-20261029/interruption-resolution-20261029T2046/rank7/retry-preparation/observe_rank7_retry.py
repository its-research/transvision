"""Observe the exact approved source retry; never start, stop, or retry it."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

P = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--read-terminal', action='store_true')
    args = ap.parse_args()
    launch = json.loads((P / 'launch.json').read_bytes())
    root = Path(launch['output'])
    observed = dt.datetime.now().astimezone()
    process = subprocess.run(['ps', '-p', str(launch['local_receiver_PID']),
        '-o', 'pid=,etime=,time=,stat=,command='], capture_output=True, text=True)
    result = {'at': observed.isoformat(), 'local_receiver_PID': launch['local_receiver_PID'],
        'receiver_command_matches_entry': 'read_rank7_observed_retry_once.py' in process.stdout,
        'receiver_process': process.stdout.strip(), 'records': {}, 'read_only': True,
        'source_or_numeric_execution_started_by_observer': False}
    for name in ('resource-admission.json', 'actual-start.json', 'actual-exit.json',
                 'failure-preserved.json', 'complete-source-readback.json'):
        path = root / name
        if path.is_file():
            result['records'][name] = json.loads(path.read_bytes())
    start = result['records'].get('actual-start.json', {}).get('at')
    end = result['records'].get('actual-exit.json', {}).get('at')
    if start:
        result['source_attempt_wall_seconds'] = ((dt.datetime.fromisoformat(end) if end else observed)
            - dt.datetime.fromisoformat(start)).total_seconds()
        result['source_attempt_wall_includes_SSH_transport_startup'] = True
    log = root / 'progress-and-SSH-stderr.log'
    rows = []
    latest_structured_phase = None
    if log.is_file():
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 32000))
            lines = stream.read().decode(errors='replace').splitlines()
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get('phase'):
                latest_structured_phase = row
            if row.get('phase') == 'original_archive_stream':
                rows.append(row)
    result['last_archive_samples'] = rows[-2:]
    result['latest_structured_phase'] = latest_structured_phase
    result['archive_sample_is_final'] = False
    result['local_complete_source_readback_present'] = 'complete-source-readback.json' in result['records']
    if (latest_structured_phase or {}).get('phase') == 'single_XZ_finalized':
        result['current_phase'] = ('complete_source_readback_present'
            if result['local_complete_source_readback_present'] else 'receiver_local_readback_or_registration_pending')
    if len(rows) >= 2:
        before, after = rows[-2:]
        wall = after['wall_seconds'] - before['wall_seconds']
        count = after['compressed_bytes'] - before['compressed_bytes']
        result['latest_archive_delta'] = {'wall_seconds': wall, 'bytes': count,
            'bytes_per_second': count / wall if wall > 0 and count >= 0 else None,
            'whole_archive_SHA_proven_by_delta': False}
    if args.read_terminal:
        remote = '/home/lbin/rbf-teacher1337-remaining23-rank7-source-observed-retry-once-20261029/source-terminal.json'
        code = ('from pathlib import Path;import json,hashlib;p=Path(' + repr(remote) + ');'
            "assert not p.is_symlink();exists=p.is_file();"
            "assert not exists or p.stat().st_size<=2*1024**2;"
            "b=p.read_bytes() if exists else b'';"
            "print(json.dumps({'exists':exists,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'hex':b.hex()}))")
        reply = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
            'lbin@10.100.35.112', 'python3 -c ' + shlex.quote(code)],
            capture_output=True, text=True, timeout=30)
        assert reply.returncode == 0, 'Terminal observation failed; do not infer process failure or retry'
        remote_result = json.loads(reply.stdout)
        raw = bytes.fromhex(remote_result.pop('hex'))
        assert len(raw) == remote_result['bytes']
        assert hashlib.sha256(raw).hexdigest() == remote_result['sha256']
        remote_result['value'] = json.loads(raw) if remote_result['exists'] else None
        result['remote_terminal_full_SHA_readback'] = remote_result
    destination = P / ('retry-observation-' + observed.strftime('%Y%m%dT%H%M%S%f') + '.json')
    with destination.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'observation': str(destination), **result}, ensure_ascii=False))


if __name__ == '__main__':
    main()
