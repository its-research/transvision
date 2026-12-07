"""Single Linux read-only FD metadata check for two fixed source identities.

No command lines, environment, process memory, GPU, signals or source reads.
Real host-PID execution requires the pending specific user grant.
"""
import datetime
import errno
import json
from pathlib import Path
import platform
import sys

EXPECTED = {(66306,27042338), (66306,27308847)}


def inspect(proc_root):
    matched = []
    denied = 0
    inspected = 0
    for proc in proc_root.iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            fds = list((proc/'fd').iterdir())
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                continue
            denied += 1
            continue
        for fd in fds:
            try:
                info = fd.stat()
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ESRCH):
                    continue
                denied += 1
                continue
            inspected += 1
            if (info.st_dev,info.st_ino) in EXPECTED:
                matched.append(dict(pid=int(proc.name),fd=fd.name,
                                    device=info.st_dev,inode=info.st_ino))
    return dict(matching_open_files=matched,inaccessible_entries=denied,
                fd_metadata_entries_checked=inspected,
                complete_visibility=denied==0,
                no_matching_open_files_proved=denied==0 and not matched)


def main():
    if platform.system() != 'Linux' or sys.flags.optimize:
        raise ValueError('Linux unoptimized only')
    if sys.argv[1:] != ['--approved-readonly-host-fd-metadata-once']:
        raise ValueError('specific approved one-time host view required')
    result=inspect(Path('/proc'))
    result.update(at=datetime.datetime.now().astimezone().isoformat(),
                  exact_source_ids=sorted(EXPECTED),source_bytes_read=False,
                  commands_environment_memory_read=False,signals_sent=False,
                  source_or_process_modified=False,automatic_retry=False,
                  live_process_view_not_a_future_lock=True)
    print(json.dumps(result),flush=True)
    if not result['no_matching_open_files_proved']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
