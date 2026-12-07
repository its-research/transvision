"""Attempt-bound append-only ETA evidence. No scheduling or container actions.

A reader retains its last verified head outside the producer log to detect
rollback. A valid prefix removed before the first observation is not detectable
without an independently retained head; freshness still must be checked.
"""
import hashlib
import json
import os
from pathlib import Path
import threading

ZERO = '0'*64

def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


class DurableETALog:
    def __init__(self, path, *, attempt_id, max_bytes):
        if not isinstance(attempt_id,str) or not attempt_id or type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('attempt identity and explicit byte cap required')
        self.path = Path(path).absolute()
        if any(p.is_symlink() for p in (self.path,*self.path.parents)):
            raise ValueError('ordinary exclusive log path required')
        self.stream = self.path.open('xb')
        self.attempt_id, self.max_bytes = attempt_id,max_bytes
        self.sequence, self.head, self.bytes = 0,ZERO,0
        self.lock = threading.Lock()
        self.failed = False
        fd = os.open(self.path.parent,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)

    def emit(self, record):
        with self.lock:
            if self.failed or self.stream.closed:
                raise RuntimeError('durable ETA log unavailable')
            try:
                body = {'attempt_id':self.attempt_id,'sequence':self.sequence+1,
                        'previous_sha256':self.head,'record':record}
                head = digest(body)
                line = encoded(dict(body,sha256=head))+b'\n'
                if self.bytes+len(line)>self.max_bytes:
                    raise ValueError('ETA log byte cap exceeded')
                written = self.stream.write(line)
                if written != len(line): raise OSError('short ETA log write')
                self.stream.flush();os.fsync(self.stream.fileno())
                self.sequence += 1;self.head = head;self.bytes += len(line)
            except BaseException:
                self.failed = True
                raise

    def close(self):
        with self.lock: self.stream.close()


def read_verified(path, *, attempt_id, max_bytes, previous_head=None):
    path = Path(path)
    if path.is_symlink(): raise ValueError('symlink log refused')
    with path.open('rb') as stream:
        raw=stream.read(max_bytes+1)
    if len(raw)>max_bytes: raise ValueError('ETA log byte cap exceeded')
    if raw and not raw.endswith(b'\n'): raise ValueError('partial log record; retry observation')
    rows=[];head=ZERO;sequence=0;heads={0:ZERO}
    for line in raw.splitlines():
        item=json.loads(line)
        claimed=item.pop('sha256')
        if (set(item)!={'attempt_id','sequence','previous_sha256','record'} or
            item['attempt_id']!=attempt_id or type(item['sequence']) is not int or
            item['sequence']!=sequence+1 or item['previous_sha256']!=head or digest(item)!=claimed):
            raise ValueError('ETA chain or attempt identity differs')
        sequence+=1;head=claimed;heads[sequence]=head;rows.append(item['record'])
    if previous_head is not None:
        if (previous_head['attempt_id']!=attempt_id or
            heads.get(previous_head['sequence'])!=previous_head['sha256']):
            raise ValueError('ETA log rolled back or changed since observation')
    return rows,{'attempt_id':attempt_id,'sequence':sequence,'sha256':head}
