"""Candidate: one authorized rank source read; never execute teacher numerics.

Default --check-local is offline. Execution requires a separately recorded human
grant bound to this exact entry and contracts. One rank per invocation; failures
consume that rank's attempt, keep partial outputs, and never retry automatically.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.parse
P = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916')
R = P.parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
INDEX = P / 'source-contracts-and-current-registered-bindings.json'
INDEX_SHA = 'd80b7cef3b4a70472888b4e093602d355e30e8485dd8459a31813a5db091c9ec'
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
ORDER = ('original_source_member_wire', 'stream_original_archive_selected_sequence_wire', 'original_source_batch_member_wire', 'stream_original_archive_selected_batch_wire', 'single_xz_original_wire_stream')
RESERVE = 120 * 1024 ** 3
REMOTE = '\nfrom pathlib import Path\nimport sys,json,hashlib,types,shutil,subprocess,time,os\nassert not sys.flags.optimize\np=json.load(sys.stdin);c=p[\'contract\'];root=Path(p[\'root\'])\nassert str(root)==\'/home/lbin/rbf-teacher1337-remaining23-rank%d-source-observed-retry-once-20261029\'%c[\'rank\']\nassert c[\'rank\'] == 7 and sys.version_info[:2]==(3,12)\nassert not root.exists() and not any(q.is_symlink() for q in (root,*root.parents))\nactive=set(subprocess.check_output([\'docker\',\'ps\',\'--format\',\'{{.Names}}\'],text=True).splitlines())\nassert active <= {\'rbf-teacher1337-seq0060-original-numeric-20261028\'}, \'preserve active jobs; reassess resource admission\'\nmem={r.split(\':\')[0]:int(r.split()[1])*1024 for r in Path(\'/proc/meminfo\').read_text().splitlines()}\nfree=shutil.disk_usage(root.parent).free\nassert mem[\'MemAvailable\']>8*1024**3 and free>8*1024**3+2*1024**2\nassert p[\'inventory\'][\'archive_bytes\']==c[\'registered_archive_bytes\']\nassert p[\'inventory\'][\'archive_sha256\']==c[\'registered_archive_sha256\']\nfor name in p[\'order\']:\n entry=p[\'sources\'][name]\n assert hashlib.sha256(entry[\'text\'].encode()).hexdigest()==entry[\'sha256\']\n m=types.ModuleType(name);sys.modules[name]=m;exec(compile(entry[\'text\'],name+\'.py\',\'exec\'),m.__dict__)\nengine=sys.modules[\'stream_original_archive_selected_batch_wire\']\n_,_,selected=engine.inventory_contract(p[\'inventory\'],c[\'sequences\'])\nassert selected==c[\'selected_members\']\nadmission={\'at\':time.time(),\'MemAvailable\':mem[\'MemAvailable\'],\'disk_free_bytes\':free,\n \'active_containers\':sorted(active),\'CPU_affinity_observed\':sorted(os.sched_getaffinity(0)),\n \'no_new_resource_caps\':True,\'sender_payload_files_created\':False,\'numeric_execution\':False}\nif p[\'preflight_only\']:\n print(json.dumps(admission));raise SystemExit(0)\nroot.mkdir()\n(root/\'resource-admission.json\').write_text(json.dumps(admission,indent=2)+\'\\n\')\nfor name,entry in p[\'sources\'].items():(root/(name+\'.py\')).write_text(entry[\'text\'])\n(root/\'source-contract.json\').write_text(json.dumps(c,indent=2)+\'\\n\')\n\n"""Diagnostic wrapper only: never alter transport, compression, or SHA functions."""\nimport json\nimport time\nimport traceback\n\n\nclass TerminalObservation:\n    def __init__(self, stderr, secret_values=()):\n        self.stderr = stderr\n        self.secret_values = tuple(str(v) for v in secret_values if v)\n        self.started = time.monotonic()\n        self.primary_failure = None\n        self.stderr_failure = None\n        self.stderr_failure_count = 0\n        self.latest_progress = None\n        self.latest_archive_bytes = None\n        self.latest_verified_members = None\n\n    def _redact(self, text):\n        for value in self.secret_values:\n            text = text.replace(value, \'[REDACTED]\')\n            if value.startswith(\'Bearer \'):\n                text = text.replace(value[7:], \'[REDACTED]\')\n        return text\n\n    def exception_record(self, error):\n        return dict(error_type=type(error).__name__, message=self._redact(str(error)),\n                    traceback=self._redact(\'\'.join(traceback.format_exception(type(error), error, error.__traceback__))))\n\n    def capture_primary(self, error):\n        if self.primary_failure is None:\n            self.primary_failure = self.exception_record(error)\n\n    def progress(self, value):\n        record = dict(value, observed_at=time.time())\n        self.latest_progress = record\n        for key in (\'compressed_bytes\', \'compressed_bytes_read\'):\n            if key in record:\n                self.latest_archive_bytes = dict(bytes=record[key], field=key,\n                                                observed_at=record[\'observed_at\'], final_complete_SHA=False)\n        if \'verified_file_members\' in record:\n            self.latest_verified_members = record[\'verified_file_members\']\n        try:\n            print(json.dumps(record), file=self.stderr, flush=True)\n        except (BrokenPipeError, ConnectionResetError, OSError) as error:\n            self.stderr_failure_count += 1\n            if self.stderr_failure is None:\n                self.stderr_failure = self.exception_record(error)\n\n    def terminal(self, code, encoder=None, result=None):\n        encoded = decoded = finished = None\n        if encoder is not None:\n            encoded, decoded, finished = encoder.encoded, encoder.decoded, encoder.finished\n        return dict(at=time.time(), exit_code=code, wrapper_wall_seconds=time.monotonic()-self.started,\n                    primary_failure=self.primary_failure, stderr_failure=self.stderr_failure,\n                    stderr_failure_count=self.stderr_failure_count,\n                    archive_bytes_latest_observed=self.latest_archive_bytes,\n                    verified_file_members_latest_observed=self.latest_verified_members,\n                    output_encoded_bytes_fully_committed_to_writer=encoded,\n                    output_decoded_bytes_fully_returned_from_write=decoded,\n                    output_encoder_finished=finished,\n                    counters_may_exclude_incomplete_write_or_unreported_final_read=True,\n                    latest_progress=self.latest_progress,\n                    full_archive_SHA_passed=bool(code == 0 and result is not None),\n                    credentials_persisted=False, sender_payload_files_created=False,\n                    numeric_execution=False, automatic_retry=False)\n\nobservation=TerminalObservation(sys.stderr,p[\'headers_in_memory\'].values())\ncode=1\nencoder=None\nresult=None\ntry:\n progress=observation.progress\n encoder=sys.modules[\'single_xz_original_wire_stream\'].SingleXZWriter(sys.stdout.buffer)\n result=engine.read_original_http_archive_batch_to_wire(p[\'url\'],p[\'headers_in_memory\'],p[\'inventory\'],c[\'sequences\'],encoder,progress)\n progress({\'phase\':\'single_XZ_finalized\',\'proof\':encoder.proof()})\n for name,entry in p[\'sources\'].items():\n  assert hashlib.sha256((root/(name+\'.py\')).read_bytes()).hexdigest()==entry[\'sha256\']\n code=0\nexcept BaseException as e:\n observation.capture_primary(e)\n observation.progress({\'phase\':\'failure_preserved\',\'error_type\':type(e).__name__,\'automatic_retry\':False})\nfinally:\n terminal=observation.terminal(code,encoder,result)\n with (root/\'source-terminal.json\').open(\'x\') as f:\n  json.dump(terminal,f,indent=2);f.write(\'\\n\');f.flush();os.fsync(f.fileno())\nraise SystemExit(code)\n'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def now():
    return datetime.datetime.now().astimezone().isoformat()

def bindings(rank):
    assert not sys.flags.optimize, 'assertion-based frozen contracts require normal Python'
    assert sha(INDEX) == INDEX_SHA
    idx = json.loads(INDEX.read_bytes())
    assert sha(idx['source_matrix']) == idx['source_matrix_sha256']
    assert sha(idx['existing_batch_component_qualification']) == idx['existing_batch_component_qualification_sha256']
    for path, expected in idx['source_code_pins'].items():
        assert sha(path) == expected
    row = next((b for b in idx['batches'] if b['rank'] == rank))
    assert sha(row['path']) == row['sha256']
    c = json.loads(Path(row['path']).read_bytes())
    assert c['rank'] == rank and c['source_task'] == TASK
    assert c['artifact_key'] == 'replay-rank%d' % rank
    assert c['sequences'] == row['sequences']
    assert sha(c['source_inventory']) == c['source_inventory_sha256']
    inv = json.loads(Path(c['source_inventory']).read_bytes())
    assert inv['archive_bytes'] == c['registered_archive_bytes'] == row['registered_archive_bytes']
    assert inv['archive_sha256'] == c['registered_archive_sha256']
    sys.path.insert(0, str(R))
    engine = importlib.import_module('stream_original_archive_selected_batch_wire')
    members, dirs, selected = engine.inventory_contract(inv, c['sequences'])
    assert selected == c['selected_members']
    assert len(members) == c['all_original_file_members_to_verify']
    assert len(dirs) == c['all_original_directory_members_to_verify']
    assert len(selected) == c['selected_member_count'] == 7 * len(c['sequences'])
    assert sum((r['bytes'] for r in selected.values())) == c['selected_original_bytes'] == row['selected_original_bytes']
    sources = {n: {'text': (R / (n + '.py')).read_text(), 'sha256': idx['source_code_pins'][str(R / (n + '.py'))]} for n in ORDER}
    return (c, inv, sources)

def authorization(path, expected, rank, contract):
    assert path and expected and (sha(path) == expected), 'explicit grant required'
    a = json.loads(Path(path).read_bytes())
    assert a['direct_human_reply_received'] is True
    assert a['human_approved'] is True and a['scope'] == 'rank7_original_source_terminal_observed_retry_once'
    assert a['entry_sha256'] == sha(__file__) and a['contracts_index_sha256'] == INDEX_SHA
    assert a['source_task'] == TASK and a['ssh_host'] == 'lbin@10.100.35.112'
    assert a['destination_root'] == str(BASE) and a['maximum_attempts_per_rank'] == 1
    assert a['numeric_execution_authorized'] is False
    assert a['ranks'][str(rank)]['sequences'] == contract['sequences']
    assert a['ranks'][str(rank)]['selected_original_bytes'] == contract['selected_original_bytes']
    assert a['ranks'][str(rank)]['contract_sha256'] == sha(P / ('rank%d-source-contract.json' % rank))
    return a

def validated_url(url):
    u = urllib.parse.urlsplit(url)
    assert u.scheme == 'http' and u.netloc in ('10.100.34.118:8081', '10.100.35.118:8081')
    assert not u.username and (not u.password) and (not u.query) and (not u.fragment)
    return urllib.parse.urlunsplit((u.scheme, '10.100.34.118:8081', u.path, '', ''))

def run_locked(args):
    assert args.execute, 'Explicit --execute and a new direct human grant required'
    c, inv, sources = bindings(args.rank)
    authorization(args.authorization, args.authorization_sha256, args.rank, c)
    with (P / 'batch-transfer.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, c, inv, sources)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, required=True, choices=(7,))
    ap.add_argument('--check-local', action='store_true')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--authorization')
    ap.add_argument('--authorization-sha256')
    args = ap.parse_args()
    c, inv, sources = bindings(args.rank)
    if args.check_local:
        print(json.dumps({'rank': args.rank, 'sequences': c['sequences'], 'selected_bytes': c['selected_original_bytes'], 'local_bindings_passed': True, 'network_or_transfer_started': False}))
        return
    run_locked(args)

def execute(args, c, inv, sources):
    out = BASE / ('teacher1337-remaining23-rank%d-source-observed-retry-once-20261029' % args.rank)
    assert not out.exists() and (not any((q.is_symlink() for q in (out, *out.parents))))
    assert shutil.disk_usage(out.parent).free > 2 * c['selected_original_bytes'] + RESERVE
    root = '/home/lbin/rbf-teacher1337-remaining23-rank%d-source-observed-retry-once-20261029' % args.rank
    payload = {'root': root, 'contract': c, 'inventory': inv, 'sources': sources, 'order': ORDER, 'preflight_only': True}
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'lbin@10.100.35.112', 'python3 -c ' + shlex.quote(REMOTE)]
    admission = subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True)
    assert admission.returncode == 0, 'remote admission failed; no transfer started'
    from clearml import Task
    from clearml.backend_api.session import Session
    task = Task.get_task(task_id=TASK)
    task.reload()
    artifact = task.artifacts[c['artifact_key']]
    assert str(task.status) == 'completed'
    assert artifact.size == c['registered_archive_bytes'] and artifact.hash == c['registered_archive_sha256']
    original_url = artifact.url
    url = validated_url(original_url)
    headers = Session().add_auth_headers({})
    assert headers and {k.lower() for k in headers} == {'authorization'}
    save(Path(__file__).resolve().parent / 'attempt-consumed.json', {'at': now(), 'rank': args.rank, 'authorization_sha256': args.authorization_sha256, 'entry_sha256': sha(__file__), 'automatic_retry': False})
    out.mkdir()
    save(out / 'resource-admission.json', json.loads(admission.stdout))
    payload.update(preflight_only=False, url=url, headers_in_memory=headers)
    child = None
    try:
        wire = importlib.import_module('original_source_batch_member_wire')
        engine = importlib.import_module('stream_original_archive_selected_batch_wire')
        xz = importlib.import_module('single_xz_original_wire_stream')
        with (out / 'progress-and-SSH-stderr.log').open('x') as log:
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
            save(out / 'actual-start.json', {'at': now(), 'PID': child.pid, 'rank': args.rank, 'numeric_execution': False})
            child.stdin.write(json.dumps(payload).encode())
            child.stdin.close()
            bound = c['selected_original_bytes'] + (c['selected_member_count'] + 2) * 16 * 1024
            decoder = xz.BoundedSingleXZReader(child.stdout, bound)
            result = wire.receive_original_batch_members(decoder, inv, c['sequences'], out / 'original', RESERVE, engine.inventory_contract)
            outer = decoder.proof()
            code = child.wait()
        save(out / 'actual-exit.json', {'at': now(), 'actual_SSH_exit_code': code})
        assert code == 0, 'source failed; preserve, do not retry'
        task.reload()
        current = task.artifacts[c['artifact_key']]
        assert str(task.status) == 'completed' and current.url == original_url
        assert current.size == c['registered_archive_bytes'] and current.hash == c['registered_archive_sha256']
        assert result['whole_archive_proof']['complete_archive_sha256'] == c['registered_archive_sha256']
        save(out / 'complete-source-readback.json', {'at': now(), 'contract': c, 'result': result, 'outer_XZ': outer, 'actual_SSH_exit_code': code, 'registered_identity_before_and_after_passed': True, 'numeric_execution': False, 'teacher_target_accepted': False, 'automatic_retry': False})
        print(json.dumps({'source_readback_complete': True, 'rank': args.rank, 'output': str(out), 'numeric_execution': False}))
    except BaseException as error:
        if child is not None:
            child.stdout.close()
            if child.stdin and (not child.stdin.closed):
                child.stdin.close()
            code = child.wait()
        else:
            code = None
        save(out / 'failure-preserved.json', {'at': now(), 'error_type': type(error).__name__, 'actual_SSH_exit_code': code, 'automatic_retry': False, 'original_data_deleted': False})
        raise SystemExit('Source attempt failed and preserved; new authorization required')
if __name__ == '__main__':
    main()
