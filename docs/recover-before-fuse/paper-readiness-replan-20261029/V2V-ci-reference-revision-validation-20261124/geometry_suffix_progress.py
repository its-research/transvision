"""Per-process ClearML console progress and single-pass checkpoint extraction."""
import hashlib
import json
import os
import sys
import tarfile
import threading
import time


class ReplayProgress:
    def __init__(self, group):
        self.group = group
        self.thread = threading.get_ident()
        self.state = ('starting', None)
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.monitor, daemon=True)
        self.worker.start()

    def emit(self, kind):
        phase, event = self.state
        frame = sys._current_frames()[self.thread]
        while frame and frame.f_code.co_filename == __file__:
            frame = frame.f_back
        location = None if frame is None else f'{frame.f_code.co_name}:{frame.f_lineno}'
        record = dict(group=self.group, pid=os.getpid(), phase=phase, event=event,
                      cpu_seconds=round(time.process_time(), 2), location=location)
        os.write(1, (kind + ' ' + json.dumps(record) + '\n').encode())

    def step(self, phase, event=None):
        self.state = phase, event
        self.emit('SUFFIX_PHASE_STEP')

    def monitor(self):
        while not self.done.wait(60):
            self.emit('SUFFIX_HEARTBEAT')

    def close(self):
        self.done.set()
        self.worker.join()


def extract_checkpoint(archive, path):
    receipt = None
    digest = hashlib.sha256()
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if member.name == 'output/sequence-0.sqlite' and member.isfile():
                with path.open('xb') as dst, tar.extractfile(member) as src:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
                        digest.update(chunk)
            if member.name == 'output/suffix-receipt.json' and member.isfile():
                if receipt is not None:
                    raise ValueError('duplicate checkpoint receipt')
                receipt = json.load(tar.extractfile(member))
    if not path.is_file() or receipt is None or digest.hexdigest() != receipt['database_sha256']:
        raise ValueError('checkpoint integrity check failed')
    return receipt
