
from pathlib import Path
import sys,json,hashlib,types,shutil,subprocess,time,os
assert not sys.flags.optimize
p=json.load(sys.stdin);c=p['contract'];root=Path(p['root'])
assert str(root)=='/home/lbin/rbf-teacher1337-remaining23-rank%d-source-once-20261028'%c['rank']
assert c['rank'] in (2,3,4,5,7) and sys.version_info[:2]==(3,12)
assert not root.exists() and not any(q.is_symlink() for q in (root,*root.parents))
active=set(subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines())
assert active <= {'rbf-teacher1337-seq0060-original-numeric-20261028'}, 'preserve active jobs; reassess resource admission'
mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()}
free=shutil.disk_usage(root.parent).free
assert mem['MemAvailable']>8*1024**3 and free>8*1024**3+2*1024**2
assert p['inventory']['archive_bytes']==c['registered_archive_bytes']
assert p['inventory']['archive_sha256']==c['registered_archive_sha256']
for name in p['order']:
 entry=p['sources'][name]
 assert hashlib.sha256(entry['text'].encode()).hexdigest()==entry['sha256']
 m=types.ModuleType(name);sys.modules[name]=m;exec(compile(entry['text'],name+'.py','exec'),m.__dict__)
engine=sys.modules['stream_original_archive_selected_batch_wire']
_,_,selected=engine.inventory_contract(p['inventory'],c['sequences'])
assert selected==c['selected_members']
admission={'at':time.time(),'MemAvailable':mem['MemAvailable'],'disk_free_bytes':free,
 'active_containers':sorted(active),'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),
 'no_new_resource_caps':True,'sender_payload_files_created':False,'numeric_execution':False}
if p['preflight_only']:
 print(json.dumps(admission));raise SystemExit(0)
root.mkdir()
(root/'resource-admission.json').write_text(json.dumps(admission,indent=2)+'\n')
for name,entry in p['sources'].items():(root/(name+'.py')).write_text(entry['text'])
(root/'source-contract.json').write_text(json.dumps(c,indent=2)+'\n')

"""Diagnostic wrapper only: never alter transport, compression, or SHA functions."""
import json
import time
import traceback


class TerminalObservation:
    def __init__(self, stderr, secret_values=()):
        self.stderr = stderr
        self.secret_values = tuple(str(v) for v in secret_values if v)
        self.started = time.monotonic()
        self.primary_failure = None
        self.stderr_failure = None
        self.stderr_failure_count = 0
        self.latest_progress = None
        self.latest_archive_bytes = None
        self.latest_verified_members = None

    def _redact(self, text):
        for value in self.secret_values:
            text = text.replace(value, '[REDACTED]')
            if value.startswith('Bearer '):
                text = text.replace(value[7:], '[REDACTED]')
        return text

    def exception_record(self, error):
        return dict(error_type=type(error).__name__, message=self._redact(str(error)),
                    traceback=self._redact(''.join(traceback.format_exception(type(error), error, error.__traceback__))))

    def capture_primary(self, error):
        if self.primary_failure is None:
            self.primary_failure = self.exception_record(error)

    def progress(self, value):
        record = dict(value, observed_at=time.time())
        self.latest_progress = record
        for key in ('compressed_bytes', 'compressed_bytes_read'):
            if key in record:
                self.latest_archive_bytes = dict(bytes=record[key], field=key,
                                                observed_at=record['observed_at'], final_complete_SHA=False)
        if 'verified_file_members' in record:
            self.latest_verified_members = record['verified_file_members']
        try:
            print(json.dumps(record), file=self.stderr, flush=True)
        except (BrokenPipeError, ConnectionResetError, OSError) as error:
            self.stderr_failure_count += 1
            if self.stderr_failure is None:
                self.stderr_failure = self.exception_record(error)

    def terminal(self, code, encoder=None, result=None):
        encoded = decoded = finished = None
        if encoder is not None:
            encoded, decoded, finished = encoder.encoded, encoder.decoded, encoder.finished
        return dict(at=time.time(), exit_code=code, wrapper_wall_seconds=time.monotonic()-self.started,
                    primary_failure=self.primary_failure, stderr_failure=self.stderr_failure,
                    stderr_failure_count=self.stderr_failure_count,
                    archive_bytes_latest_observed=self.latest_archive_bytes,
                    verified_file_members_latest_observed=self.latest_verified_members,
                    output_encoded_bytes_fully_committed_to_writer=encoded,
                    output_decoded_bytes_fully_returned_from_write=decoded,
                    output_encoder_finished=finished,
                    counters_may_exclude_incomplete_write_or_unreported_final_read=True,
                    latest_progress=self.latest_progress,
                    full_archive_SHA_passed=bool(code == 0 and result is not None),
                    credentials_persisted=False, sender_payload_files_created=False,
                    numeric_execution=False, automatic_retry=False)

observation=TerminalObservation(sys.stderr,p['headers_in_memory'].values())
code=1
encoder=None
result=None
try:
 progress=observation.progress
 encoder=sys.modules['single_xz_original_wire_stream'].SingleXZWriter(sys.stdout.buffer)
 result=engine.read_original_http_archive_batch_to_wire(p['url'],p['headers_in_memory'],p['inventory'],c['sequences'],encoder,progress)
 progress({'phase':'single_XZ_finalized','proof':encoder.proof()})
 for name,entry in p['sources'].items():
  assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==entry['sha256']
 code=0
except BaseException as e:
 observation.capture_primary(e)
 observation.progress({'phase':'failure_preserved','error_type':type(e).__name__,'automatic_retry':False})
finally:
 terminal=observation.terminal(code,encoder,result)
 with (root/'source-terminal.json').open('x') as f:
  json.dump(terminal,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
raise SystemExit(code)
