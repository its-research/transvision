"""Synthetic refusal controls; these are not real numerical teacher reports."""
from pathlib import Path
import copy
import datetime
import hashlib
import importlib.util
import json

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'prepare_source_bound_priority_index.py'
spec = importlib.util.spec_from_file_location('transition', ENTRY)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main():
    pins = json.loads((HERE / 'source-pins.json').read_bytes())
    expected = pins['expected']
    reference = dict(all46_complete_reports_numerically_joined=True,
                     all_original_per_report_gates_preserved=True, report_headers_rewritten=False,
                     report_index_sha256='synthetic-index-identity', sequences=46, events=7445,
                     factor_rows=223355, targets=5560061,
                     production_source_counts=copy.deepcopy(expected['production_source_counts']),
                     actual_verifier_source_counts={'original_a100': 0, 'restored112_payload_cache': 1, 'a100_payload_cache': 45},
                     semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
                     priority_training_admitted=False)
    module.require_complete_join(reference, expected, 'synthetic-index-identity')
    mutations = {
        'only_the_previously_qualified_sequence': {'sequences': 1, 'events': 20, 'targets': 17307, 'factor_rows': 442},
        'one_missing_sequence_same_aggregate_counts': {'sequences': 45},
        'counts_present_but_full_join_not_passed': {'all46_complete_reports_numerically_joined': False},
        'source_checks_not_preserved': {'all_original_per_report_gates_preserved': False},
        'normalized_report_headers': {'report_headers_rewritten': True},
        'another_input_report_index': {'report_index_sha256': 'another-index'},
        'wrong_seed_factor_total': {'factor_rows': 225177},
        'missing_event_with_unchanged_sequences': {'events': 7444},
        'missing_label_with_unchanged_events': {'targets': 5560060},
        'production_source_swapped': {'production_source_counts': dict(zip(expected['production_source_counts'], [35, 11]))},
        'reused_report_under_wrong_verifier': {'actual_verifier_source_counts': {'original_a100': 1, 'restored112_payload_cache': 0, 'a100_payload_cache': 45}},
        'relaxed_semantic_relative_tolerance': {'semantic_ATOL_RTOL': [1e-8, 1e-7]},
        'relaxed_factor_absolute_tolerance': {'factor_ATOL_RTOL': [1e-3, 1e-4]},
        'index_claims_training_admission': {'priority_training_admitted': True},
    }
    rejected = []
    for name, changes in mutations.items():
        candidate = copy.deepcopy(reference)
        candidate.update(changes)
        try:
            module.require_complete_join(candidate, expected, 'synthetic-index-identity')
        except (AssertionError, KeyError):
            rejected.append(name)
        else:
            raise AssertionError('Invalid admission accepted: ' + name)
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), synthetic_complete_shape_accepted=True,
                  refused_inputs=rejected, synthetic_cases=1 + len(rejected),
                  entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
                  source_pins_sha256=hashlib.sha256((HERE / 'source-pins.json').read_bytes()).hexdigest(),
                  real_full46_join_executed=False, oracle_executed=False, training_started=False,
                  scientific_acceptance=False)
    with (HERE / 'boundary-controls.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
