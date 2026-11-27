"""Verify unit 80's registered evidence and restore its original DB on 216."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile

PIN = 'cfcaa564cf147a1015cc41c6e42d8a03037cc37e69ad4a9c764a44ea1db4e950'
ARCHIVE = '60ee7917884205077647f306eb37ec5e259d8e048dba8b7900faba668fe144c3'
REV = 'ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
FLAGS = {
    'raw': ('complete_original_sequence', 'all_203_features_and_world_state_values_bound_to_raw_cache'),
    'factors': ('independent_logits_and_factors_recomputed',),
    'structure': ('strict_explicit_residual_partition_pass', 'declared_fixed_support_coverage_pass',
                  'all_padded_mass_arithmetic_independently_verified'),
    'causal': ('all_cumulative_raw_factor_commit_digests_verified',
               'all_admitted_information_and_arrivals_before_decision', 'no_old_factor_rescore'),
    'conditional_action_search': ('all_selected_actions_raw_support_legal',
                                  'bounded_search_gap_and_shared_budget_verified',
                                  'own_selected_state_export_verified'),
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(folder):
    assert sys.platform == 'linux' and __debug__
    source = folder / 'inputs'
    get = lambda name: json.loads((source / name).read_bytes())
    plan = get('source-plan.json')
    assert (plan['unit'], plan['events'], plan['factor_rows'], plan['expected_states']) == (80, 375, 47936, 80567)
    assert plan['database']['sha256'] == PIN and plan['revision'] == REV
    refs = plan['registered']
    assert refs['archive.tar.gz']['sha256'] == ARCHIVE
    for name, ref in refs.items():
        path = source / name
        assert Path(name).name == name and path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256']
    arc = get('archive-readback.json')
    assert arc['unit'] == 80 and arc['producer'] == refs['archive.tar.gz']['task']
    assert arc['archive'] == refs['archive.tar.gz'] and arc['database'] == plan['database']
    assert arc['registered_members'] == plan['archive_members']
    assert arc['all_event_ids_and_serialized_outputs_verified'] is True
    assert (arc['events'], arc['factor_rows']) == (375, 47936)
    for key, flags in FLAGS.items():
        doc = get(key + '.json')
        result = doc.get('result', doc)
        binding = doc.get('binding', result)
        assert all(result[f] is True for f in flags)
        assert binding['database_sha256'] == PIN
        assert result.get('database_sha256', PIN) == PIN
        if key != 'factors':
            assert result['events'] == 375
        if key in ('raw', 'factors'):
            assert result['rows'] == 47936
            assert (result['seed'], result['delay_us'], result['sequence_id']) == (
                3407, 200000, 'testoutput_CAV_data_2022-03-21-09-35-07_7')
        if key == 'factors':
            assert result['raw_report_sha256'] == refs['raw.json']['sha256']
            assert result['atol'] == result['rtol'] == 1e-4
    prior = get('historical-ci-review.json')
    roundoff = get('roundoff-review.json')
    charges = get('activation-charges.json')
    assert all(d['unit'] == 80 and d['database_sha256'] == PIN and d['archive'] == arc['archive']
               for d in (prior, roundoff, charges))
    assert prior['charge_receipt_sha256'] == refs['activation-charges.json']['sha256']
    assert prior['committed_state_charges'] == charges['state_charges'] == 6710059
    assert prior['retained_states'] == charges['retained_states'] == 80567
    assert roundoff['prior_sha'] == refs['historical-ci-review.json']['sha256']
    assert roundoff['reference_sha'] == REV and roundoff['tolerance'] == {'atol': 1e-8, 'rtol': 1e-8}
    assert roundoff['within_registered_tolerance'] is True and roundoff['prior_nonbitwise_count_reproduced'] is True
    ranks = []
    for rank in range(8):
        name = f'roundoff-rank-{rank}.json'
        assert refs[name]['sha256'] == roundoff['rank_receipts'][str(rank)]
        record = get(name)
        assert record['rank'] == rank
        ranks.append(record)
    counts = roundoff['counts']
    assert len({row['pid'] for row in ranks}) == 8
    assert counts == {k: sum(r['counts'][k] for r in ranks) for k in counts}
    assert counts['histories'] == prior['late_histories'] == 26037
    assert counts['ci_steps'] == prior['logical_late_ci_steps'] == 7357882
    assert counts['frozen_archive_nonbitwise'] == prior['non_bitwise_final_states'] == 22476
    assert all(counts[k] == 0 for k in ('archive_outside_tolerance', 'intermediate_outside_tolerance',
                                        'nonpositive_or_branch_disagreement'))

    db = folder / 'original.sqlite'
    partial = folder / 'original.sqlite.partial'
    assert not db.exists() and not partial.exists()
    assert shutil.disk_usage(folder).free >= plan['database']['bytes'] + 48 * 1024**3
    pins = {row['member']: row for row in plan['archive_members'].values()}
    assert len(pins) == 5
    seen = set()
    verified = set()
    with tarfile.open(source / 'archive.tar.gz', 'r|gz') as archive:
        for item in archive:
            p = PurePosixPath(item.name)
            assert not p.is_absolute() and '..' not in p.parts and item.name not in seen
            assert item.isdir() or item.isfile()
            seen.add(item.name)
            if item.name not in pins:
                continue
            ref = pins[item.name]
            assert item.isfile() and item.size == ref['bytes']
            with archive.extractfile(item) as stream:
                if item.name == plan['database']['member']:
                    with partial.open('xb') as out:
                        shutil.copyfileobj(stream, out, 4 * 1024**2)
                        out.flush()
                        os.fsync(out.fileno())
                    actual = sha(partial)
                else:
                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual == ref['sha256']
            verified.add(item.name)
    assert verified == set(pins) and partial.stat().st_size == plan['database']['bytes']
    os.link(partial, db)
    partial.unlink()
    receipt = dict(unit=80, database=plan['database'], archive=arc['archive'], members=sorted(verified),
                   revision=REV, events=375, factor_rows=47936, references=refs,
                   ready_for_fresh_state_preflight=True)
    with (folder / 'source-verified.json').open('x') as out:
        json.dump(receipt, out, indent=2, sort_keys=True)
    print(json.dumps(receipt))


if __name__ == '__main__':
    verify(Path(sys.argv[1]).resolve(strict=True))
