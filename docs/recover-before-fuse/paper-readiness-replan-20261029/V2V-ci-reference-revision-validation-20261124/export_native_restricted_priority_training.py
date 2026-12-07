"""Export priority shards only from an independently replayed native teacher cohort."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from dispatch_native_restricted_teacher import ROOT, canonical
from read_native_metric_receipt import digest


def validate_readback(proof, row):
    required = ('trace_and_target_arithmetic_verified', 'independent_historical_support_and_mass_verified',
                'independent_observed_counterfactuals_recomputed', 'independent_causal_search_trajectory_reconstructed')
    if any(proof.get(key) is not True for key in required):
        raise ValueError('complete independent teacher readback is required before export')
    counts = proof['sequences']
    if (row['events'] != 7105 or len(row['sequences']) != 32
            or set(counts) != set(proof['databases']) or sorted(counts) != row['sequences']
            or sum(r['events'] for r in counts.values()) != row['events']):
        raise ValueError('complete native 32-sequence teacher coverage required')
    for name, count in counts.items():
        evidence = proof['databases'][name]
        if (evidence['causal_search_trajectory_reconstructed'] is not True
                or evidence['counterfactual_candidates_recomputed'] != count['rows']):
            raise ValueError('teacher labels lack independent trajectory evidence')


def native_partition(scenes):
    path = ROOT/'pair-training-source-plan.json'
    source = json.loads(path.read_bytes())
    fit, holdout = set(source['fit_sequences']), set(source['holdout_sequences'])
    recordings = source['original_sequence_to_name_group']
    if (fit & holdout or fit | holdout != set(scenes) or set(recordings) != set(scenes)
            or {recordings[s] for s in fit} & {recordings[s] for s in holdout}
            or (len(fit), len(holdout)) != (28, 4)):
        raise ValueError('V2V train fit and holdout must be disjoint in the original recordings')
    return fit, holdout, recordings, digest(path)


def check_shards(data, manifest, counts, fit, holdout):
    by_sequence = {r['sequence_id']: r for r in manifest['shards']}
    names = [r['path'] for r in manifest['shards']]
    if set(by_sequence) != counts.keys() or len(set(names)) != len(names) or len(names) != len(counts):
        raise ValueError('priority export does not cover every verified sequence')
    statistics = {}
    for part, sequences in (('fit', fit), ('holdout', holdout)):
        n_groups = n_rows = n_signal = 0
        for seq in sorted(sequences):
            shard = by_sequence[seq]
            path = data / shard['path']
            if path.parent != data or not path.is_file() or digest(path) != shard['sha256']:
                raise ValueError('priority export shard digest differs')
            groups = rows = 0
            with path.open('rb') as stream:
                for line in stream:
                    targets = json.loads(line)['targets']
                    groups += 1
                    rows += len(targets)
                    n_signal += any(abs(v) > 1e-12 for v in targets)
            if (groups, rows) != (counts[seq]['groups'], counts[seq]['rows']) or (groups, rows) != (shard['groups'], shard['rows']):
                raise ValueError('priority export rows differ from independent readback')
            n_groups += groups
            n_rows += rows
        if not n_groups or part == 'fit' and not n_signal:
            raise ValueError('priority export lacks groups or informative fitting signal')
        statistics[part] = dict(sequences=sorted(sequences), groups=n_groups, rows=n_rows, informative_groups=n_signal)
    return statistics


def stage_exporter(destination, package, worker_source, source_pins):
    path = Path(package['archive'])
    if digest(path) != package['archive_sha256']:
        raise ValueError('frozen teacher code archive digest differs')
    with tarfile.open(path) as bundle:
        bundle.extractall(destination, filter='data')
    module = ast.parse(worker_source)
    overrides, = (ast.literal_eval(node.value) for node in module.body if isinstance(node, ast.Assign)
                  and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'OVERRIDES')
    if {p: hashlib.sha256(text.encode()).hexdigest() for p, text in overrides.items()} != source_pins:
        raise ValueError('teacher source overlays differ from the registered worker')
    for name, text in overrides.items():
        path = (destination / name).resolve()
        if not path.is_relative_to(destination):
            raise ValueError('teacher overlay escapes its code package')
        path.write_bytes(text.encode())


def export_verified(replay, output, proof, row, *, package, worker_source, source_pins, py):
    validate_readback(proof, row)
    fit, holdout, recordings, partition_sha = native_partition(row['sequences'])
    if output.exists():
        raise FileExistsError(output)
    original_receipt = digest(replay/'receipt.json')
    if original_receipt != proof['replay_receipt_sha256']:
        raise ValueError('verified replay receipt differs before priority export')
    replay_plan = json.loads((replay/'plan.json').read_bytes())
    with TemporaryDirectory(dir=output.parent, prefix='.native-priority-') as folder:
        staging = Path(folder).resolve()
        code = staging/'code'
        code.mkdir()
        stage_exporter(code, package, worker_source, source_pins)
        exporter = Path(__file__).resolve().parents[4]/'tools/event_track_v2x/train_paper_priority.py'
        tool = code/'tools/event_track_v2x/train_paper_priority.py'
        tool.write_bytes(exporter.read_bytes())
        exporter_pin = digest(tool)
        data = staging/'data'
        subprocess.run([py, str(tool), 'export', '--replay', str(replay), '--receipt-sha256',
                        original_receipt, '--output', str(data)], cwd=code, check=True, stdout=subprocess.DEVNULL)
        path = data/'manifest.json'
        manifest = json.loads(path.read_bytes())
        if (manifest['fixture'] is not False or manifest['split'] != 'train'
                or manifest['full_official_train_trace'] is not False or manifest['replay_receipt_sha256'] != original_receipt):
            raise ValueError('unqualified manifest at native priority export')
        statistics = check_shards(data, manifest, proof['sequences'], fit, holdout)
        manifest['native_restricted_teacher'] = dict(
            seed=row['seed'], delay_us=row['delay_us'], events=row['events'], sequence_count=len(row['sequences']),
            teacher_readback_sha256=hashlib.sha256(canonical(proof)).hexdigest(),
            input_plan_sha256=proof['input_plan_sha256'], teacher_task=proof['task'],
            evidence_sha256=proof['evidence_sha256'], teacher_script_sha256=proof['teacher_script_sha256'],
            ci_source_sha256=replay_plan['model_binding']['v2v_ci_reference_sha256'],
            schedule_sha256=row['schedule']['sha256'], exporter_sha256=exporter_pin,
            train_partition_sha256=partition_sha, original_sequence_to_name_group=recordings,
            fit_and_holdout=statistics)
        manifest['full_official_train_trace'] = True
        path.write_bytes(canonical(manifest))
        data.rename(output)
    return dict(training_manifest_sha256=digest(output/'manifest.json'), split_statistics=statistics)
