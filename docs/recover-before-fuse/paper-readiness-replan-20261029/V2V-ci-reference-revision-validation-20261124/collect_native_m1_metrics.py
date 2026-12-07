"""Independently read official ClearML M1 metrics and bind them to conversion evidence."""
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from audit_native_identity_baselines import CONFIGS
from prepare_native_rbf_ablation_inputs import (
    AUDIT as ABLATION_AUDIT, NATIVE_METHODS as ABLATIONS, PRIORITY_METHOD, replay_configuration,
)
from collect_native_clearml import CoverageReader, OUT, metadata_for
from native_operating_counts import SUMMARY, operating_point
from read_native_metric_receipt import check, digest
from collect_native_m1 import ROOT, download_verified

IDENTITY_METHODS = (*CONFIGS,*ABLATIONS)


def read(client, task, key):
    metadata = metadata_for(task, key)
    raw = client.read_artifact(metadata)
    assert len(raw) == metadata['content_size'] and hashlib.sha256(raw).hexdigest() == metadata['hash']
    return raw, metadata['hash']


def ensure_conversion(client, folder, group, method='M1'):
    prefix = method.lower()
    ready = folder / 'independent-conversion.json'
    if ready.exists():
        return
    dispatch = ROOT / f'{prefix}-conversion-dispatch.json'
    if not dispatch.exists():
        raise FileNotFoundError('conversion dispatch evidence missing')
    rows = json.loads(dispatch.read_bytes())
    for row in rows:
        if group not in row['groups']:
            continue
        task = client._api('tasks.get_by_id', {'task': row['task']})['task']
        key = f'{prefix}-converted-{group}'
        if key not in {a['key'] for a in task.get('execution', {}).get('artifacts', [])}:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as work:
            work = Path(work)
            archive = work / 'conversion.tar.gz'
            metadata = metadata_for(task, key)
            download_verified(client, metadata, archive)
            with tarfile.open(archive) as tar:
                tar.extractall(work, filter='data')
            proof = json.loads((work/'independent-conversion.json').read_bytes())
            replay = json.loads((work/'independent-replay.json').read_bytes())
            assert proof['group'] == replay['cohort'] == group and proof['frames'] == replay['events'] == 1993
            assert proof['replay_archive_sha256'] == replay['artifact_sha256']
            if method == 'geometry':
                assert replay['method']==method
                assert replay['geometry_input_audit_sha256']==digest(ROOT/'native-baseline-input-audit.json')
                assert replay['reference_sha256']==digest(ROOT/'project-acceptance-reference.json')
            elif method in IDENTITY_METHODS:
                audit = ROOT/(ABLATION_AUDIT if method in ABLATIONS
                              else 'native-identity-baseline-input-readback.json')
                inputs = json.loads(audit.read_bytes())['groups']
                row = inputs[f"{proof['seed']}/{(0,100000,200000)[group%3]}"]
                assert replay['method']==method and replay['checkpoint_sha256']==row['checkpoint_sha256']
                assert replay['identity_input_audit_sha256']==digest(audit)
                if method in ABLATIONS:
                    config = replay_configuration(row, method)
                    assert replay['history_features'] is config['history_features']
                    assert len(replay['scorer_signature'])==64
                if method == PRIORITY_METHOD:
                    from dispatch_native_restricted_priority import OUTPUT as PRIORITY_READBACK

                    fit_path = PRIORITY_READBACK/f'cohort{group}-priority-fit-readback.json'
                    fit = json.loads(fit_path.read_bytes())
                    assert replay['priority_ledger_commit_streams_verified'] is True
                    trajectories = replay['priority_search_trajectories']
                    assert len(trajectories) == 9 and sum(r['events'] for r in trajectories.values()) == 1993
                    assert sum(r['candidate_feature_rows'] for r in trajectories.values()) == replay['priority_score_rows_recomputed']
                    assert replay['priority_fit_readback_sha256'] == digest(fit_path)
                    assert replay['priority_checkpoint_sha256'] == fit['checkpoint_sha256']
                    assert replay['priority_policy_signature'] == fit['policy_signature']
                    assert replay['priority_training_manifest_sha256'] == fit['input_sha256']
                if method.startswith('mht-'):
                    ledger = replay['mht_ledger']
                    assert ledger['events']==1993 and len(ledger['sequences'])==9 and ledger['fixture'] is False
                    assert all(ledger[key] for key in ('raw_factor_ledger_reconstructed',
                        'retained_alias_weights_reconstructed','published_ID_lifecycle_reconstructed'))
            elif method != 'M1':
                bound = json.loads((ROOT/'pair-binding-independent-readback.json').read_bytes())
                checkpoint, = [r['checkpoint_sha256'] for r in bound if r['seed'] == proof['seed']]
                assert replay['method'] == method and replay['checkpoint_sha256'] == checkpoint
            replay_task = client._api('tasks.get_by_id', {'task': replay['task']})['task']
            assert metadata_for(replay_task, f'{prefix}-{group}')['hash'] == replay['artifact_sha256']
            if method.startswith('mht-'):
                assert metadata_for(replay_task,'mht-linux-runtime')['hash']==replay['mht_runtime_receipt_sha256']
            birth = work/'independent-birth-score.json'
            if method == 'M4':
                from dispatch_native_m1_readback import worker_inputs

                sources = worker_inputs(task, 'INPUTS').get('birth_audit_sources')
                if sources:
                    receipt = json.loads(birth.read_bytes())
                    assert (receipt['group'], receipt['task']) == (group, replay['task'])
                    assert receipt['archive_sha256'] == replay['artifact_sha256']
                    assert receipt['replay_receipt_sha256'] == digest(work/'independent-replay.json')
                    assert receipt['frames'] == 1993
                    assert proof['birth_score_receipt_sha256'] == digest(birth)
                    assert receipt['single_source_starts'] == replay['single_source_starts']
                    assert receipt['source_sha256'] == {
                        name: hashlib.sha256(text.encode()).hexdigest() for name, text in sources.items()
                    }
            for name, identity in (('manifest', 'converted_manifest'), ('predictions', 'predictions'), ('ground_truth', 'ground_truth')):
                suffix = '.json' if name == 'manifest' else '.jsonl'
                assert digest(work/'converted'/(name+suffix)) == proof[identity+'_sha256']
            if method == 'M4' and sources:
                birth.rename(folder/birth.name)
            (work/'converted').rename(folder/'converted')
            (work/'independent-replay.json').rename(folder/'independent-replay.json')
            (work/'independent-conversion.json').rename(ready)
        return
    raise FileNotFoundError(f'converted artifact for cohort {group} missing')


def collect(client, task, group, method='M1'):
    folder = OUT / method.lower() / f'cohort{group}'
    output = folder / 'independent-metrics.json'
    counts_output = folder / 'independent-operating-counts.json'
    metadata = metadata_for(task, f'cohort{group}-native-files')
    receipt_metadata = metadata_for(task, f'cohort{group}-native-receipt')
    previous = None
    if output.exists():
        previous = json.loads(output.read_bytes())
        if (previous['task'] == task['id'] and previous['group'] == group
                and previous['archive_sha256'] == metadata['hash'] and previous['receipt_sha256'] == receipt_metadata['hash']
                and previous['conversion_sha256'] == digest(folder/'independent-conversion.json')
                and counts_output.exists()):
            counts = json.loads(counts_output.read_bytes())
            if counts['formal_receipt_sha256'] == digest(output):
                return
    ensure_conversion(client, folder, group, method)
    conversion = folder / 'independent-conversion.json'
    raw, receipt_sha = read(client, task, f'cohort{group}-native-receipt')
    receipt = json.loads(raw)
    assert receipt['group'] == group and receipt['task'] == task['id']
    assert receipt['converted_manifest_sha256'] == digest(folder / 'converted/manifest.json')
    with TemporaryDirectory(dir=folder) as work:
        work = Path(work)
        archive = work / 'metrics.tar.gz'
        download_verified(client, metadata, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(work, filter='data')
        assert digest(work / 'formal/report.json') == receipt['report_sha256']
        (work / 'converted').symlink_to(folder / 'converted', target_is_directory=True)
        (work / 'independent-conversion.json').symlink_to(conversion)
        (work / 'stage-clearml.json').write_bytes(raw)
        sweep = []
        check(work, sweep)
        verified = json.loads((work / 'independent-metrics.json').read_bytes())
        source = work / 'formal' / SUMMARY
        threshold_summary = source.read_text()
        point = operating_point(threshold_summary, sweep)
        counts = dict(group=group, source_sha256=digest(source), operating_point=point, sweep=sweep)
    assert verified['metrics'] == receipt['metrics']
    verified.update(group=group, task=task['id'], archive_sha256=metadata['hash'], receipt_sha256=receipt_sha)
    if verified != previous:
        temporary = output.with_suffix('.partial')
        temporary.write_text(json.dumps(verified, indent=2))
        temporary.replace(output)
    counts['formal_receipt_sha256'] = digest(output)
    temporary = counts_output.with_suffix('.partial')
    temporary.write_text(json.dumps(counts, indent=2))
    temporary.replace(counts_output)
    print(f'{method.upper()}_METRICS_INDEPENDENT_READBACK {group}', verified['metrics'], flush=True)


def main(method='M1'):
    prefix = method.lower()
    root = OUT / prefix
    jobs = sorted(root.glob(f'{prefix}-metric-dispatch-*.json'))
    if not jobs:
        print(f'no {method} formal metrics task registered')
        return
    client = CoverageReader()
    for job in jobs:
        batch = json.loads(job.read_bytes())
        task = client._api('tasks.get_by_id', {'task': batch['task']})['task']
        keys = {r['key'] for r in task.get('execution', {}).get('artifacts', [])}
        for group in batch['groups']:
            if {f'cohort{group}-native-receipt', f'cohort{group}-native-files'} <= keys:
                collect(client, task, group, method)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('M0','M1','M2','M3','M4','learned-ci','geometry',*IDENTITY_METHODS), default='M1')
    main(parser.parse_args().method)
