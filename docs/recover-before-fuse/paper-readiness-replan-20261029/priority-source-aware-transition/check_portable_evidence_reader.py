"""Local real-evidence relocation and rejection checks; no numerical run."""
from pathlib import Path
from unittest.mock import patch
import argparse
import ast
import builtins
import copy
import datetime
import hashlib
import importlib.util
import io
import json
import os
import time

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--catalog-sha256', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location('portable_reader', HERE/'portable_evidence_reader.py')
    r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
    output = r.ordinary(args.output)
    r.require(not output.exists() and output.parent.is_dir(), 'new controls directory')
    output.mkdir()
    begun, cpu = time.monotonic(), time.process_time()
    observed = r.verify(args.bundle, args.catalog_sha256)
    catalog = json.loads((args.bundle/'catalog.json').read_bytes())
    relocated = output/'unrelated-destination'; relocated.mkdir()
    (relocated/'files').mkdir()
    # Hard links are used only for immutable reads. Test mutations below create
    # separate catalog files or new payloads; no linked source is ever written.
    os.link(args.bundle/'catalog.json', relocated/'catalog.json')
    for record in catalog['files']:
        os.link(args.bundle/record['relative_path'], relocated/record['relative_path'])
    opens = []
    real_open, real_io_open = builtins.open, io.open

    def guard(original):
        def checked(path, *a, **kw):
            if not isinstance(path, int):
                p = Path(path).absolute()
                r.require(p.is_relative_to(relocated.absolute()), 'attempted host/source path access')
                opens.append(str(p.relative_to(relocated.absolute())))
            return original(path, *a, **kw)
        return checked

    with patch('builtins.open', guard(real_open)), patch('io.open', guard(real_io_open)):
        portable = r.verify(relocated, args.catalog_sha256)
    r.require(observed == portable, 'relocation changed evidence result')
    failures = []

    def rejected(name, fn):
        try:
            fn()
        except (ValueError, AssertionError, KeyError, FileNotFoundError) as error:
            failures.append(dict(name=name, rejected=True, error_type=type(error).__name__, message=str(error)[:500]))
        else:
            raise AssertionError('accepted invalid evidence: '+name)

    evidence = r.Evidence(relocated, args.catalog_sha256)
    first = evidence.ref(catalog['files'][0]['source_path'])
    rejected('wrong catalog SHA', lambda:r.Evidence(relocated, '0'*64))
    rejected('unmapped existing source path cannot fall back to host', lambda:evidence.raw(dict(path=str(HERE/'portable_evidence_reader.py'), sha256='0'*64)))
    rejected('reference wrong SHA', lambda:evidence.raw(dict(first, sha256='0'*64)))
    rejected('reference wrong byte count', lambda:evidence.raw(dict(first, bytes=first['bytes']+1)))
    rejected('reference boolean byte count', lambda:evidence.raw(dict(first, bytes=True)))
    rejected('real0087 cannot satisfy complete46', lambda:r.verify(relocated, args.catalog_sha256, True))
    rejected('duplicate JSON keys', lambda:r.decode(b'{"k":1,"k":1}'))
    rejected('NaN JSON', lambda:r.decode(b'{"k":NaN}'))

    def bad_catalog(name, mutate, payload=None):
        dest = output/('invalid-'+str(len(failures)).zfill(2)); dest.mkdir()
        candidate = copy.deepcopy(catalog); mutate(candidate)
        raw = json.dumps(candidate, allow_nan=False).encode()
        (dest/'catalog.json').write_bytes(raw)
        if payload:
            payload(dest, candidate)
        rejected(name, lambda:r.Evidence(dest, r.sha(raw)))

    bad_catalog('duplicate source identity', lambda c:c['files'].append(copy.deepcopy(c['files'][0])))
    bad_catalog('duplicate destination', lambda c:c['files'][1].update(relative_path=c['files'][0]['relative_path']))
    for value in ('../escape', '/absolute', 'files/../escape', '.', 'files//double', 'files\\escape'):
        bad_catalog('unsafe relative '+value, lambda c, value=value:c['files'][0].update(relative_path=value))
    bad_catalog('negative size', lambda c:c['files'][0].update(bytes=-1))
    bad_catalog('boolean size', lambda c:c['files'][0].update(bytes=True))
    bad_catalog('nonhex SHA', lambda c:c['files'][0].update(sha256='g'*64))
    bad_catalog('relative source identity', lambda c:c['files'][0].update(source_path='elsewhere'))

    def broken_payload(name, symlink=False):
        dest = output/('payload-'+str(len(failures))); dest.mkdir(); (dest/'files').mkdir()
        (dest/'catalog.json').write_bytes((args.bundle/'catalog.json').read_bytes())
        payload = dest/catalog['files'][0]['relative_path']
        if symlink:
            payload.symlink_to((args.bundle/catalog['files'][0]['relative_path']).absolute())
        else:
            raw = (args.bundle/catalog['files'][0]['relative_path']).read_bytes()
            payload.write_bytes(bytes([raw[0]^1])+raw[1:])
        rejected(name, lambda:r.Evidence(dest, args.catalog_sha256).raw(first))
    broken_payload('corrupted same-size mapped bytes')
    broken_payload('mapped symlink', True)
    # These metadata controls exercise unchanged predicates on real values.
    mixed, _ = r.predicates(evidence.named('mixed_predicates', False), ['require_coverage'],
                           ('PINS',), dict(require=r.require))
    prerequisite = evidence.named('input_evidence')
    proof = evidence.json(prerequisite['six_scope_evidence'])
    pins = evidence.named('source_pins'); manifest = evidence.json(pins['inputs']['manifest'])
    for name, mutate in [
        ('changed semantic tolerance', lambda p:p.update(semantic_ATOL_RTOL=[1e-7,1e-8])),
        ('missing six-scope completion', lambda p:p.update(all_six_scopes_complete_for_reported_sequences=False)),
        ('forged training acceptance', lambda p:p.update(priority_training_admitted=True)),
        ('report header rewrite', lambda p:p.update(original_report_headers_rewritten=True)),
        ('duplicate sequence', lambda p:p['sequences'].append(copy.deepcopy(p['sequences'][0]))),
        ('changed label total', lambda p:p['totals'].update(labels=p['totals']['labels']+1)),
    ]:
        candidate = copy.deepcopy(proof); mutate(candidate)
        rejected(name, lambda c=candidate:mixed.require_coverage(c, manifest, False))
    for path in (HERE/'portable_evidence_reader.py', HERE/'prepare_portable_evidence_reader.py', Path(__file__)):
        ast.parse(path.read_bytes())
    report = dict(kind='teacher3407_portable_evidence_local_controls_v1', at=datetime.datetime.now().astimezone().isoformat(),
        original_catalog_sha256=args.catalog_sha256, actual0087=observed,
        same_report_result_after_relocation=True, all_consumption_file_opens_below_relocated_root=True,
        guarded_file_open_count=len(opens), source_paths_opened=0,
        negative_controls=failures, negative_control_count=len(failures), all_negative_controls_rejected=True,
        numerical_oracle_or_model_execution=False, complete46_accepted=False, priority_training_admitted=False,
        source_files=[dict(path=str(p), bytes=p.stat().st_size, sha256=r.sha(p.read_bytes())) for p in
            (HERE/'portable_evidence_reader.py', HERE/'prepare_portable_evidence_reader.py', Path(__file__))],
        wall_seconds=time.monotonic()-begun, CPU_seconds=time.process_time()-cpu)
    with (output/'controls-and-real0087-readback.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(report=str(output/'controls-and-real0087-readback.json'),
        totals=observed['totals'], negative_controls=len(failures), source_paths_opened=0, priority_training_admitted=False)))


if __name__ == '__main__':
    main()
