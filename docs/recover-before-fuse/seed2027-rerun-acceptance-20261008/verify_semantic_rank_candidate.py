"""Join byte-qualified rank rows to all five original semantic oracles.

Undeployed: caller must bind frozen source, input admission and archive bytes.
No transport, deletion, retry, machine resource limit or cohort acceptance here.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath

from semantic_sequence_adapter_candidate import verify_sequence, sha


def consume_semantic_rank(source, destination, *, transport_options,
                          factor_verifier_path, factor_verifier_sha256,
                          factor_inputs, admission, oracles, observer, report_path):
    """Release only new scratch after factor AND semantic verification return.

    Original frozen modules and gate receipts must be admitted by the caller.
    Transport failure or any oracle exception leaves all extracted files intact.
    """
    from bounded_rank_transport_candidate import (
        exclusive_workspace, transport, release_verified_rank)
    plan = factor_inputs['plan']
    model_sha = factor_inputs['checkpoint']['model_sha256']
    if (plan['world_size'] != factor_inputs['world']
            or plan['final_refit_model_sha256'] != model_sha):
        raise ValueError('rank world or final model differs from frozen plan')
    identity = dict(
        plan_sha256=hashlib.sha256(json.dumps(plan, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        final_model_sha256=model_sha,
        verifier_sha256=factor_verifier_sha256,
        semantic_rank_verifier_sha256=sha(Path(__file__)),
        semantic_sequence_adapter_sha256=sha(
            Path(__file__).with_name('semantic_sequence_adapter_candidate.py')))
    raw = Path(factor_verifier_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != factor_verifier_sha256:
        raise ValueError('factor verifier source differs')
    namespace = {'__name__': 'bound_semantic_rank_factor_verifier',
                 '__file__': str(factor_verifier_path)}
    exec(compile(raw, str(factor_verifier_path), 'exec'), namespace)
    with exclusive_workspace(Path(destination).absolute().parent):
        storage = transport(source, destination, **transport_options)
        members = {m['name'] for m in storage['files']}
        for sid in sorted(admission.events)[factor_inputs['rank']::factor_inputs['world']]:
            prefix = f"rank-{factor_inputs['rank']}/{sid}"
            receipt_name = prefix + '/receipt.json'
            if receipt_name not in members:
                raise ValueError('missing sequence receipt')
            receipt = json.loads((Path(destination) / receipt_name).read_bytes())
            for name in list(receipt['files']) + [receipt['databases'][sid]['path']]:
                relative = PurePosixPath(name)
                if (not name or relative.is_absolute() or '..' in relative.parts
                        or '\\' in name or prefix + '/' + name not in members):
                    raise ValueError('receipt reference outside verified archive')
        rows = namespace['verify_rank'](destination, **factor_inputs)
        verification = verify_rank_semantics(
            destination, rank=factor_inputs['rank'], world=factor_inputs['world'],
            factor_rows=rows, storage=storage, admission=admission,
            oracles=oracles, observer=observer)
        verification.update(bytes_events_factors_accepted=True,
                            factor_verifier_sha256=factor_verifier_sha256,
                            scope='One rank factor and five-oracle semantic checks; not full cohort')
        verification.update(identity)
        return release_verified_rank(
            destination, storage, verification,
            expected_sequences=sorted(admission.events)[factor_inputs['rank']::factor_inputs['world']],
            report_path=report_path)


def verify_rank_semantics(rank_directory, *, rank, world, factor_rows, storage,
                          admission, oracles, observer):
    if type(rank) is not int or type(world) is not int or not 0 <= rank < world:
        raise ValueError('invalid rank/world')
    root = Path(rank_directory).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError('regular extracted rank directory required')
    if (storage.get('stored_member_byte_readback') is not True
            or storage.get('destination') != str(root)
            or storage.get('destination_device') != root.stat().st_dev
            or storage.get('destination_inode') != root.stat().st_ino):
        raise ValueError('storage proof belongs to another extraction')
    members = {m['name']: m for m in storage['files']}
    if len(members) != len(storage['files']):
        raise ValueError('duplicate storage member')
    expected = sorted(admission.events)[rank::world]
    if ([r['sequence_id'] for r in factor_rows] != expected or not expected):
        raise ValueError('factor rows do not cover exact admitted rank')
    # Bind every path before invoking an oracle, including nested receipt paths.
    prepared = []
    for row in factor_rows:
        sid = row['sequence_id']
        prefix = f'rank-{rank}/{sid}'
        receipt_name = prefix + '/receipt.json'
        receipt_path = root / receipt_name
        if receipt_name not in members or sha(receipt_path) != members[receipt_name]['sha256']:
            raise ValueError('sequence receipt byte binding differs')
        receipt = json.loads(receipt_path.read_bytes())
        db = receipt['databases'][sid]
        relative = PurePosixPath(db['path'])
        if relative.is_absolute() or '..' in relative.parts or '\\' in db['path']:
            raise ValueError('unsafe database reference')
        member_name = prefix + '/' + relative.as_posix()
        if member_name not in members or db['sha256'] != row['database_sha256']:
            raise ValueError('database absent or differs from factor verification')
        path = root / member_name
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError('symlink in database path')
        if (sha(path) != db['sha256'] or members[member_name]['sha256'] != db['sha256']
                or path.stat().st_size != members[member_name]['bytes']):
            raise ValueError('database differs from archive byte proof')
        if row['events'] != len(admission.events[sid]):
            raise ValueError('event coverage differs')
        prepared.append((path, row))
    results = []
    for path, row in prepared:
        result = verify_sequence(path, row, admission=admission,
                                 oracles=oracles, observer=observer)
        results.append(dict(row, semantic_checks=result))
    return dict(rank=rank, world_size=world, archive_sha256=storage['archive_sha256'],
                sequences=results, all_rank_sequences_five_oracles_returned=True,
                factor_rows_sha256=hashlib.sha256(json.dumps(
                    factor_rows, sort_keys=True, separators=(',', ':'), allow_nan=False
                ).encode()).hexdigest(),
                full_forest_accepted=False, paper_performance_complete=False)
