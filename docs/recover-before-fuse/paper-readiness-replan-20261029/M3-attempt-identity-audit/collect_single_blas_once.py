"""Collect a terminal M3 attempt without modifying the remote experiment."""
from pathlib import Path, PurePosixPath
import argparse
import datetime
import hashlib
import json
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
       'lbin@10.100.35.112']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_inventory(rows, supervisor, output):
    allowed = [PurePosixPath(supervisor), PurePosixPath(output)]
    siblings = {output + suffix for suffix in
                ('-attempt.json', '-runtime.json', '-runtime-after.json')}
    seen = set()
    for row in rows:
        p = PurePosixPath(row['remote'])
        target = PurePosixPath(row['relative'])
        if '..' in p.parts or '..' in target.parts or target.is_absolute():
            raise ValueError('unsafe path')
        if not (any(p.is_relative_to(a) for a in allowed) or str(p) in siblings):
            raise ValueError('outside authorized attempt')
        if p.is_relative_to(allowed[0]):
            expected = 'supervisor/' + str(p.relative_to(allowed[0]))
        elif p.is_relative_to(allowed[1]):
            expected = 'replay/' + str(p.relative_to(allowed[1]))
        else:
            expected = 'replay' + str(p)[len(output):]
        if str(target) != expected:
            raise ValueError('source/destination identity changed')
        if str(target) in seen:
            raise ValueError('duplicate target')
        seen.add(str(target))
        if type(row['bytes']) is not int or row['bytes'] < 0:
            raise ValueError('invalid size')
        digest = row['sha256']
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('invalid hash')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((HERE / 'prepared-single-BLAS-launch.json').read_bytes())
    if not args.output.resolve().is_relative_to('/Volumes/Data/test/recover-before-fuse'):
        raise ValueError('external preservation required')
    args.output.mkdir(parents=True, exist_ok=False)
    # Exit receipts are created only after the exact producer/verifier exits.
    remote = 'SUPERVISOR=' + repr(plan['supervisor_directory']) + '\nOUTPUT=' + repr(plan['output']) + '\n' + r'''
from pathlib import Path
import json,hashlib,datetime
s=Path(SUPERVISOR);o=Path(OUTPUT)
producer=json.loads((s/'producer-exit.json').read_bytes())
if producer['exit_code']==0 and not (s/'verification-exit.json').is_file():
    raise ValueError('producer succeeded but verifier has not terminated')
rows=[]
for root,label in [(s,'supervisor'),(o,'replay')]:
    if not root.exists():continue
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('symlink in attempt: '+str(p))
        if not p.is_file():continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        rows.append({'remote':str(p),'relative':label+'/'+str(p.relative_to(root)),
                     'bytes':p.stat().st_size,'sha256':h.hexdigest()})
for suffix in ['-attempt.json','-runtime.json','-runtime-after.json']:
    p=Path(OUTPUT+suffix)
    if p.exists():
        if p.is_symlink():raise ValueError('symlink record')
        b=p.read_bytes();rows.append({'remote':str(p),'relative':'replay'+suffix,
            'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
print(json.dumps({'observed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'producer_exit':producer,'files':rows}))
'''
    response = subprocess.run(SSH + ['python3 -'], input=remote, text=True,
                              capture_output=True, timeout=180)
    (args.output / 'inventory-command-stderr.txt').write_text(response.stderr)
    response.check_returncode()
    inventory = json.loads(response.stdout)
    rows = validate_inventory(inventory['files'], plan['supervisor_directory'], plan['output'])
    (args.output / 'source-inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    checked = []
    for row in rows:
        destination = args.output / row['relative']
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            process = subprocess.run(SSH + ['cat -- ' + shlex.quote(row['remote'])],
                                     stdout=stream, stderr=subprocess.PIPE, timeout=180)
        process.check_returncode()
        if destination.stat().st_size != row['bytes'] or sha(destination) != row['sha256']:
            raise ValueError('full-byte readback mismatch: ' + row['relative'])
        checked.append(row)
    report = dict(at=datetime.datetime.now().astimezone().isoformat(),
                  all_observed_terminal_files_full_SHA_readback=True,
                  files=checked, remote_mutated=False, strict_numeric_acceptance=False,
                  strict_verifier_reexecution='pending; run the unchanged copied verifier against replay')
    # Local verification uses only the preserved original checker; model code is not run.
    verifier = args.output / 'supervisor/verify_M3_2027_preserved_plan_candidate.py'
    producer = args.output / 'supervisor/run_M3_2027_preserved_plan_candidate.py'
    for p in [verifier, producer]:
        if sha(p) != plan['candidate_source_sha256'][p.name]:
            raise ValueError('reviewed checker/entry mismatch')
    if inventory['producer_exit']['exit_code'] == 0:
        result = subprocess.run(['python3', '-B', str(verifier), '--root', str(args.output/'replay'),
                                 '--report', str(args.output/'local-strict-byte-verification.json')],
                                capture_output=True, text=True, timeout=180)
        (args.output/'local-strict-byte-verification.log').write_text(result.stdout + result.stderr)
        report['strict_verifier_exit_code'] = result.returncode
        report['strict_numeric_acceptance'] = result.returncode == 0
        report['strict_verifier_reexecution'] = 'completed'
    (args.output/'complete-attempt-readback.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'files'}))


if __name__ == '__main__':
    main()
