"""Read only declared process memory; missing evidence is unknown, never zero.

No command lines, environment, model/data access, signals, affinity, resource
limits or GPU operations. The caller supplies its own/descendant PID only.
"""
from pathlib import Path
import os
import time


def _identity(raw, pid):
    left, right = raw.find('('), raw.rfind(')')
    fields = raw[right + 2:].split()
    if left < 1 or right <= left or int(raw[:left].strip()) != pid or len(fields) < 20:
        raise ValueError('invalid process identity')
    return {'pid': pid, 'parent_pid': int(fields[1]), 'start_ticks': int(fields[19])}


def parse_rollup(raw):
    wanted = {'Rss', 'Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem',
              'Private_Clean', 'Private_Dirty', 'Private_Hugetlb', 'Swap', 'SwapPss'}
    found = {}
    for line in raw.splitlines():
        fields = line.split()
        if fields and fields[0].rstrip(':') in wanted:
            if len(fields) != 3 or fields[2] != 'kB':
                raise ValueError('unexpected smaps unit')
            value = int(fields[1])
            if value < 0:
                raise ValueError('negative memory sample')
            found[fields[0][:-1]] = value * 1024
    result = {'values_bytes': found, 'PSS_bytes': found.get('Pss'), 'USS_bytes': None,
              'RSS_sum_is_unique_memory': False}
    if all(k in found for k in ('Private_Clean', 'Private_Dirty', 'Private_Hugetlb')):
        result['USS_bytes'] = sum(found[k] for k in ('Private_Clean', 'Private_Dirty', 'Private_Hugetlb'))
    return result


def process_snapshot(pid, proc=Path('/proc')):
    if type(pid) is not int or pid <= 0:
        raise ValueError('positive PID required')
    before = time.monotonic()
    root = Path(proc) / str(pid)
    result = {'pid': pid, 'available': False, 'PSS_bytes': None, 'USS_bytes': None,
              'simultaneous_family_memory_total': False}
    try:
        first = _identity((root / 'stat').read_text(), pid)
        values = parse_rollup((root / 'smaps_rollup').read_text())
        second = _identity((root / 'stat').read_text(), pid)
        if first != second:
            raise ValueError('PID identity changed during memory read')
        result.update(values, identity=first, available=values['PSS_bytes'] is not None)
    except (OSError, ValueError, IndexError) as exc:
        result.update(unavailable_type=type(exc).__name__, unavailable=str(exc))
    result['sample_wall_seconds'] = time.monotonic() - before
    return result


def self_snapshot():
    return process_snapshot(os.getpid())
