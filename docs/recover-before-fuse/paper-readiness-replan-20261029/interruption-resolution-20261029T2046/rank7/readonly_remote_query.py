"""Read only already-written rank7 source records and bounded service journals."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import time

ROOT = Path('/home/lbin/rbf-teacher1337-remaining23-rank7-source-once-20261028')
CODE_SHA = '4d042ba32b19083403036321ab1a3d39bba7a242b71a1db24832b28e7de23807'
result = dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              root=str(ROOT), matched_processes=[], root_entries=[], journals={},
              read_only=True, source_attempt_restarted=False, resource_limits_changed=False)
for path in sorted(ROOT.iterdir()):
    st = path.lstat()
    item = dict(name=path.name, bytes=st.st_size,
                mtime_utc=datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).isoformat(),
                is_file=path.is_file(), is_symlink=path.is_symlink())
    if path.is_file() and not path.is_symlink() and st.st_size <= 1024*1024:
        raw = path.read_bytes(); item['sha256'] = hashlib.sha256(raw).hexdigest()
        if path.name in ('source-terminal.json', 'resource-admission.json'):
            item['value'] = json.loads(raw)
        elif path.suffix in ('.log', '.stderr', '.stdout') or any(x in path.name for x in ('error', 'traceback', 'failure')):
            item['text'] = raw.decode('utf8', errors='replace')
    result['root_entries'].append(item)
errors = {}
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:
        args = (proc/'cmdline').read_bytes().split(b'\0')
        if len(args) >= 3 and args[1] == b'-c' and hashlib.sha256(args[2]).hexdigest() == CODE_SHA:
            result['matched_processes'].append(dict(pid=int(proc.name), command_exact_REMOTE_sha256=CODE_SHA))
    except (OSError, ProcessLookupError) as e:
        errors[type(e).__name__] = errors.get(type(e).__name__, 0)+1
result['process_read_errors'] = errors
common = ['journalctl', '--since', '2026-10-29 12:06:30 UTC', '--until', '2026-10-29 12:09:00 UTC',
          '--no-pager', '-n', '150', '-o', 'json']
for label, extra in [('ssh_service', ['-u','ssh.service']), ('kernel', ['-k'])]:
    try:
        p = subprocess.run(common+extra, capture_output=True, text=True, timeout=20)
        records=[]
        for line in p.stdout.splitlines():
            try:
                obj=json.loads(line)
                records.append({k:obj[k] for k in ('__REALTIME_TIMESTAMP','_SYSTEMD_UNIT','_PID','SYSLOG_IDENTIFIER','MESSAGE') if k in obj})
            except ValueError:
                records.append({'non_json':line})
        result['journals'][label]=dict(returncode=p.returncode, records=records, stderr=p.stderr,
                                      exact_window_UTC=['2026-10-29T12:06:30Z','2026-10-29T12:09:00Z'])
    except Exception as e:
        result['journals'][label]=dict(read_error=type(e).__name__)
print(json.dumps(result, ensure_ascii=False))
