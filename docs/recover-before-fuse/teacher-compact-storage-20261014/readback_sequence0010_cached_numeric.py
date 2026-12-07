"""Read terminal evidence only; never starts or modifies the remote experiment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
CONTRACT_SHA = '104683d555f4093b24186a094cdaa5ad0f07ef9a5216378a1c05b583b5bc1584'
ROOT = '/home/lbin/rbf-teacher-sequence0010-cached-numeric-20261015'
FILES = ('supervisor-terminal.json', 'output/verification/binding.json',
         'output/verification/independent-storage.json',
         'output/verification/sequence-numeric-result.json',
         'output/verification/terminal.json')
TARGET_FLAGS = (
    'all_initial_live_states_and_archived_prefix_counts_reconstructed',
    'all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed',
    'all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed',
    'all_raw_probe_root_support_and_exclusive_mass_verified',
    'all_18_features_and_signed_targets_independently_recomputed',
    'all_probe_operations_and_charged_steps_reconstructed',
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError('duplicate JSON key')
            out[key] = value
        return out
    def invalid(value):
        raise ValueError('nonfinite JSON number: ' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('nonfinite result')
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)


def metadata():
    raw = (HERE / 'sequence0010-cached-numeric-candidate-contract-20261015.json').read_bytes()
    assert digest(raw) == CONTRACT_SHA
    contract = strict_json(raw)
    docs = {}
    for key, spec in contract['metadata'].items():
        raw = (HERE / spec['name']).read_bytes()
        assert len(raw) == spec['bytes'] and digest(raw) == spec['sha256']
        docs[key] = strict_json(raw)
    return contract, docs


def validate(bundle, contract, docs):
    if not __debug__:
        raise RuntimeError('readback gates require Python assertions enabled')
    assert bundle['remote_root'] == ROOT
    assert bundle['supervisor_pid'] == 960886 and bundle['supervisor_absent'] is True
    assert bundle['failure_present'] is False
    assert bundle['numeric_scratch_absent'] is True
    assert set(bundle['files']) == set(FILES)
    values, hashes = {}, {}
    for name, spec in bundle['files'].items():
        raw = spec['text'].encode('utf-8')
        assert len(raw) == spec['bytes'] <= 2 * 1024**2
        assert digest(raw) == spec['sha256']
        values[name] = strict_json(raw)
        finite(values[name])
        hashes[name] = digest(raw)
    supervisor = values[FILES[0]]
    assert type(supervisor['returncode']) is int and supervisor['returncode'] == 0
    assert supervisor['contract_sha256'] == CONTRACT_SHA
    assert supervisor['scientific_acceptance'] is False
    base = values[FILES[1]]
    assert base['contract_sha256'] == CONTRACT_SHA
    assert base['seed'] == 1337 and base['sequence_id'] == '0010'
    assert base['task_id'] == contract['task_id']
    assert base['resources'] == {'CPU_affinity': [1], 'RAM_bytes': 2147483648,
                               'swap_bytes': 0, 'CUDA_disabled': True, 'pids_limit': 64}
    for flag in ('full_teacher_target_acceptance', 'full_cohort_provenance_accepted',
                 'paper_performance_complete', 'scientific_acceptance'):
        assert base[flag] is False
    storage, result, terminal = [values[name] for name in FILES[2:]]
    for record in (storage, result, terminal):
        for key, value in base.items():
            assert record[key] == value
        assert record['scientific_acceptance'] is False
    assert terminal['status'] == 'completed'
    assert terminal['sequence_numeric_passed'] is True
    assert terminal['verified_scratch_released'] is True
    assert terminal['numeric_result_sha256'] == hashes[FILES[3]]
    assert terminal['independent_storage_sha256'] == hashes[FILES[2]]
    assert 0 <= result['elapsed_seconds'] <= terminal['elapsed_seconds'] <= 14400
    original = docs['storage']['source_sha256']
    compact = docs['sealed']['decoded_sha256']
    for record in (storage, result):
        assert record['original_database_sha256'] == original
        assert record['compact_database_sha256'] == compact
    assert storage['witnesses'] == docs['source_bytes']['witness_count'] == 24855
    assert storage['typed_tables'] == len(docs['storage']['tables']) == 374
    assert storage['all_raw_witness_SHA_pass'] is True
    assert result['status'] == 'numeric_checks_passed_pending_final_seal'
    assert result['unchanged_six_oracles_complete'] is True
    numeric = result['numeric']
    assert numeric['database_sha256'] == compact
    for component in ('structure', 'causal', 'fresh_state', 'action',
                      'runtime_raw_cache203_context', 'targets'):
        assert type(numeric[component]['events']) is int
        assert numeric[component]['events'] == 124
    context, targets = numeric['runtime_raw_cache203_context'], numeric['targets']
    assert context['rows'] == numeric['causal']['observations'] == targets['observations'] == 2003
    assert targets['labels'] == 148075
    assert context['complete_original_sequence'] is True
    assert context['final_model_sha256'] == docs['constructor']['binding']['final_model_sha256']
    assert numeric['action']['capacity_undecided_counted_as_optimal'] is False
    for flag in TARGET_FLAGS:
        assert targets[flag] is True
    return {'terminal_readback_verified': True, 'sequence_frozen_numeric_passed': True,
            'sequence': '0010', 'seed': 1337, 'events': 124, 'witnesses': 24855,
            'result_file_sha256': hashes, 'contract_sha256': CONTRACT_SHA,
            'original_final_model_factor_phase_accepted': False,
            'full_teacher_target_acceptance': False, 'scientific_acceptance': False,
            'scope': 'single-sequence frozen numeric terminal readback only'}


def collect():
    remote = '''import json,hashlib
from pathlib import Path
r=Path(ROOT)
assert not r.is_symlink()
assert not Path('/proc/960886').exists(), 'experiment still running; wait existing observer'
out={'remote_root':ROOT,'supervisor_pid':960886,'supervisor_absent':True,
     'failure_present':(r/'output/verification/failure.json').exists(),
     'numeric_scratch_absent':not list((r/'output/verification').glob('rbf-one-database-*')),
     'files':{}}
for name in FILES:
 p=r/name
 assert p.is_file() and not any(x.is_symlink() for x in (p,*p.parents))
 assert p.stat().st_size<=2*1024**2
 b=p.read_bytes();out['files'][name]={'text':b.decode('utf-8'),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
print(json.dumps(out))
'''
    remote = 'ROOT=' + repr(ROOT) + '\nFILES=' + repr(FILES) + '\n' + remote
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                             'lbin@10.100.35.112', 'python3 -I -c ' + shlex.quote(remote)],
                            capture_output=True, text=True, timeout=30, check=True)
    assert len(result.stdout.encode()) <= 16 * 1024**2
    return strict_json(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    contract, docs = metadata()
    bundle = collect()
    # Save the exact evidence even if subsequent semantic checks reject it.
    args.output.mkdir(exist_ok=False)
    (args.output / 'readback-bundle.json').write_text(json.dumps(bundle, indent=2))
    proof = validate(bundle, contract, docs)
    (args.output / 'readback-summary.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
