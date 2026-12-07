"""Linux metadata-only historical evidence join; never grants full B acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

PINS = {
    'world-state-full-numeric-readback-20261012.json': '79e621d5aa6d9228a4477779c35b5b2dfe7fc032103e9c2e24492729d7aece56',
    'world-state-full-numeric-terminal-binding-20261012.json': '17aeb32dbf1999448b1a3fd4cea6c5b0d29effda8eb37c7af187c016358f06c1',
    'world-state-audit-source-bindings-20261012.json': 'ee751f5932b0f3aa60a55afe5a0462be823a944812c01240ef867c32f987fa5c',
    'raw-seven-state-full-byte-readback-20261012.json': '40027d0e7cff7f34f4020e87e124b4e8b283b5b26a40387e683a86e64b9cb6b9',
    'current-input-model-applicability-readback.json': '7f46ee7f60fc5eadbe856f33d576eca9884688c43bd18eb54832a7294745b8bb',
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        need(k not in result, 'duplicate cohort identity')
        result[k] = row
    return result


def validate(records):
    numeric, terminal, sources, raw, current = [records[n] for n in PINS]
    need(numeric['status'] == raw['status'] == terminal['status'] == 'passed', 'historical pass records')
    need(terminal['exit_code'] == 0 and terminal['source_hashes_unchanged'] is True, 'historical actual terminal')
    need(terminal['full_numeric_receipt_sha256'] == PINS['world-state-full-numeric-readback-20261012.json'], 'terminal numeric identity')
    need(terminal['source_bindings_sha256'] == PINS['world-state-audit-source-bindings-20261012.json'], 'terminal source identity')
    need(numeric['atol'] == numeric['rtol'] == 1e-4 and numeric['propagation_seconds'] == [0,0.2], 'retain original audit tolerance/scope')
    expected={(split,seed) for split in ('train','official_test') for seed in (1337,2027,3407)}
    key=lambda r:(r['split'],r['seed'])
    ns=unique(numeric['cohorts'],key); rs=unique(raw['cohorts'],key)
    need(set(ns) == set(rs) == expected, 'all six cohorts, no extras')
    need(sum(r['frames'] for r in ns.values()) == terminal['frames'] == 54588, 'complete historical frame count')
    need(sum(r['detections'] for r in ns.values()) == terminal['detections'] == 3060073, 'complete historical row count')
    for k in expected:
        need(ns[k]['frames'] == rs[k]['frames'] and ns[k]['detections'] == rs[k]['detections'], 'numeric/raw coverage join')
        need(rs[k]['original_seven_state_bytes_equal'] is True, 'raw seven-state preservation')
    cs=unique(current['seeds'],lambda r:r['seed'])
    need(set(cs) == {1337,2027,3407}, 'current three seeds')
    links=[]
    for seed,row in sorted(cs.items()):
        r=rs['official_test',seed]
        need(row['current_official_test_cache_manifest_sha256'] == r['cache_manifest_sha256'], 'current manifest differs from accepted source')
        need(row['test_frames_full_metadata_and_array_SHA_readback'] == r['frames'] and row['test_detection_rows'] == r['detections'], 'current full byte coverage')
        indexed={Path(p).name:h for p,h in sources['files'].items()}
        scoring=unique(row['scoring_sources'],lambda p:Path(p['path']).name)
        for name in ('tracking_v2.py','prediction_features.py'):
            need(scoring[name]['sha256'] == indexed[name], 'current transform source mismatch')
        links.append(dict(seed=seed,manifest_sha256=r['cache_manifest_sha256'],frames=r['frames'],detections=r['detections']))
    need(current['current_cache_files_full_SHA_count'] == 23916, 'current recorded full cache source proof')
    return dict(historical_world_state_components_joined_to_current_recorded_sources=True,
                official_test_sources=links,historical_frames=54588,historical_detection_rows=3060073,
                original_world_state_ATOL_RTOL=[1e-4,1e-4],historical_propagation_seconds=[0,0.2],
                current_payloads_rehashed=False,new_numerical_acceptance=False,
                B_fully_qualified=False,full81_replay_accepted=False,paper_metrics_qualified=False,
                complete_A_K=False,legacy_bridge_flags_overridden=False,
                remaining='Actual production source and runtime admission; per-unit complete branch/state/action/output and metrics acceptance. No duplicate fitting implied.')


def main():
    need(platform.system() == 'Linux', 'no Mac SHA processing')
    p=argparse.ArgumentParser();p.add_argument('--sources',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    records={};proof={}
    for name,expected in PINS.items():
        path=a.sources/name
        need(path.is_file() and not any(x.is_symlink() for x in (path,*path.parents)), 'ordinary source files required')
        b=path.read_bytes();h=hashlib.sha256(b).hexdigest();need(h == expected, 'complete source SHA mismatch: '+name)
        records[name]=json.loads(b);proof[name]=dict(bytes=len(b),sha256=h)
    result=validate(records);result['full_small_source_SHA_proof']=proof
    with a.output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')


if __name__ == '__main__':
    main()
