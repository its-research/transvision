"""Independent result/source readback; never reruns real numeric work."""
from pathlib import Path
import json
import full0087_pair_once as pair


def readback():
    output = pair.OUTPUT
    terminal = json.loads((output / 'process-exit.json').read_bytes())
    start = json.loads((output / 'actual-child-start.json').read_bytes())
    assert terminal['PID'] == start['PID'] and terminal['exit_code'] == 0 and terminal['signal'] is None
    assert terminal['automatic_retry'] is False
    prep = pair.checked_preparation()
    claim = json.loads((output / 'attempt-claim.json').read_bytes())
    assert claim['entry_sha256'] == pair.cache.sha(pair.__file__)
    result = json.loads((output / 'pair-result.json').read_bytes())
    assert result['entry_sha256'] == claim['entry_sha256']
    assert result['preparation_sha256'] == pair.cache.sha(pair.P / 'full0087-pair-preparation.json')
    reports = {}
    for arm in ('baseline', 'candidate'):
        path = output / (arm + '-report.json')
        assert result['reports'][arm]['path'] == str(path)
        assert pair.cache.sha(path) == result['reports'][arm]['sha256']
        reports[arm] = json.loads(path.read_bytes())
    assert reports['baseline'] == reports['candidate']
    expected = prep['expected']
    assert all(reports['baseline'][k] == value for k, value in expected.items())
    assert reports['baseline']['database_sha256'] == prep['sources']['database']['sha256']
    assert reports['baseline']['atol'] == reports['baseline']['rtol'] == 1e-8
    assert reports['baseline']['stored_states_and_chosen_outputs_checked'] is True
    proof = result['measured']['candidate']['cache_proof']
    assert proof['original_groups_and_outputs_code_objects_unchanged'] is True
    assert proof['cached_numeric_results'] is False and proof['cached_groups_or_validation_results'] is False
    assert proof['module_restored'] is True
    assert result['thread_settings_unchanged'] is True
    assert result['GPU_mask_added'] is False and result['CPU_RAM_affinity_caps_added'] is False
    assert result['scientific_acceptance'] is False and result['live_task_switch_authorized'] is False
    observed = result['measured']['candidate']['wall_seconds'] < result['measured']['baseline']['wall_seconds']
    assert result['observed_candidate_faster'] is observed
    files = [*output.glob('*.json'), output / 'child.log', output / 'progress.jsonl']
    value = dict(kind='full0087_fresh_SQL_pair_independent_readback_v1', at=pair.now(),
                 full_original_report_exact=True, expected=expected, measured=result['measured'],
                 observed_candidate_faster=observed, original_ATOL_RTOL=[1e-8, 1e-8],
                 configured_thread_pools=result['configured_thread_pools'],
                 full_SHA_readback=[dict(path=str(p), bytes=p.stat().st_size, sha256=pair.cache.sha(p)) for p in files],
                 formal_resource_comparison=False, scientific_acceptance=False, live_task_switch_authorized=False)
    pair.write(output / 'independent-readback.json', value)
    return value


if __name__ == '__main__':
    print(json.dumps(readback(), ensure_ascii=False))
