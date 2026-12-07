"""Persist guard-owned ETA heads outside the container's writable output mount."""
import hashlib
import json
import os
from pathlib import Path
from durable_eta_log_candidate import read_verified, encoded, digest
from conditional_eta_extension_candidate import assess


class GuardObserver:
    def __init__(self, directory, *, attempt_id, max_log_bytes, max_log_age_seconds, allow_unknown_eta=False):
        self.directory=Path(directory).absolute()
        if any(p.is_symlink() for p in (self.directory,*self.directory.parents)):
            raise ValueError('ordinary guard directory required')
        self.directory.mkdir(exist_ok=True)
        self.attempt_id=attempt_id
        self.max_log_bytes=max_log_bytes
        self.max_log_age_seconds=max_log_age_seconds
        self.allow_unknown_eta=allow_unknown_eta
        self.number=0;self.head=None;self.chain='0'*64
        for path in sorted(self.directory.iterdir()):
            if path.name!=f'{self.number+1:08d}.json' or path.is_symlink():
                raise ValueError('unexpected guard checkpoint or gap')
            if path.stat().st_size>65536:raise ValueError('oversize guard checkpoint')
            value=json.loads(path.read_bytes());claimed=value.pop('sha256')
            if digest(value)!=claimed or value['previous_sha256']!=self.chain or value['attempt_id']!=attempt_id:
                raise ValueError('guard checkpoint identity or digest differs')
            self.number+=1;self.chain=claimed;self.head=value['verified_head']

    def observe(self, path, *, now):
        # Missing/partial producer data is evidence failure, not process death.
        try:
            rows,head=read_verified(path,attempt_id=self.attempt_id,
                max_bytes=self.max_log_bytes,previous_head=self.head)
            assessment=assess(rows,now=now,max_log_age_seconds=self.max_log_age_seconds,allow_unknown_eta=self.allow_unknown_eta)
        except (OSError,ValueError,KeyError,TypeError) as error:
            head=self.head
            assessment={'extension_evidence_satisfied':False,
                'reason':'log_readback_failed','error_type':type(error).__name__,
                'scientific_acceptance':False,'runtime_action_taken':False}
        value={'attempt_id':self.attempt_id,'observed_at':now,'verified_head':head,
               'assessment':assessment,'previous_sha256':self.chain}
        sha=digest(value);raw=encoded(dict(value,sha256=sha))
        path=self.directory/f'{self.number+1:08d}.json'
        with path.open('xb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        fd=os.open(self.directory,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
        self.number+=1;self.head=head;self.chain=sha
        return assessment
