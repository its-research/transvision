"""One serial full-cohort attempt; original numerical modules are unchanged."""
import hashlib
import json
import os
import shutil
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.parse import urlsplit


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('artifact redirects forbidden')


def durable(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())


def run_cohort(request, admission, oracles, observer, root, out, base):
    from forest_rank_inputs_candidate import load_rank_inputs
    from verify_semantic_rank_candidate import consume_semantic_rank
    from aggregate_semantic_rank_receipts_candidate import aggregate_semantics
    contract = json.loads((root/'sequential-rank-execution-contract-v3-20261019.json').read_bytes())
    binding = json.loads((root/'dispatch-binding.json').read_bytes())['jobs'][0]
    plan = binding['plan']
    pins = request['source_pins']
    assert binding['task_id'] == contract['task_id'] == request['producer_id']
    assert hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest() == contract['recipe_sha256']
    assert request['producer_status'] == 'completed'
    assert len(request['artifacts']) == 8
    factor = 'verify_original_forest_rank_v2_candidate.py'
    assert pins[factor] == contract['source_pins'][factor]
    assert pins['stream_archive.py'] == next(v for k,v in contract['source_pins'].items() if k.endswith('/stream_archive.py'))
    reports = []
    for rank, spec in enumerate(contract['ranks']):
        assert spec['rank'] == rank
        artifact = request['artifacts']['replay-rank'+str(rank)]
        assert {k:artifact[k] for k in ('sha256','bytes')} == spec['artifact']
        parsed = urlsplit(artifact['url'])
        assert parsed.scheme == 'http' and parsed.netloc == '10.100.34.118:8081'
        assert not parsed.username and not parsed.password and not parsed.fragment
        # Recheck the same complete shared disk reservation before every rank.
        assert shutil.disk_usage(out).free > 34359738368
        phase = 'rank_pipeline:'+str(rank)
        observer(dict(stage=phase, completed=0, unit='completed_ranks'))
        checkpoint, expected, events, groups, proof = load_rank_inputs(plan,
            base/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json',
            base/'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json', rank=rank, world=8)
        assert proof['selected_sequences'] == spec['expected_sequences']
        assert proof['retained_reference_rows'] == spec['expected_reference_rows']
        assert sum(len(groups[s]) for s in proof['selected_sequences']) == spec['expected_events']
        durable(out/f'rank{rank}-input-proof.json', proof)
        req = Request(artifact['url'], headers={'Authorization':'Bearer '+request['token'], 'Accept-Encoding':'identity'})
        report = out/f'rank{rank}-verification.json'
        with build_opener(NoRedirect()).open(req, timeout=60) as response:
            assert response.status == 200
            assert response.headers.get_all('Content-Length',[]) == [str(artifact['bytes'])]
            assert not response.headers.get_all('Transfer-Encoding',[])
            assert response.headers.get_all('Content-Encoding',[]) in ([],['identity'])
            consume_semantic_rank(response, out/f'rank{rank}-scratch',
                transport_options=dict(archive_bytes=artifact['bytes'], archive_sha256=artifact['sha256'],
                    max_unpacked_bytes=spec['max_unpacked_bytes'], max_members=spec['max_members'],
                    free_reserve_bytes=17179869184, extractor_path=root/'stream_archive.py',
                    extractor_sha256=pins['stream_archive.py']),
                factor_verifier_path=root/factor, factor_verifier_sha256=pins[factor],
                factor_inputs=dict(rank=rank, world=8, plan=plan, checkpoint=checkpoint,
                    expected=expected, events=events, groups=groups, method='rbf'),
                admission=admission, oracles=oracles, observer=observer, report_path=report)
        reports.append(report)
        observer(dict(stage=phase, completed=1, unit='completed_ranks', outcome='completed'))
        print(json.dumps(dict(stage='full_semantic_rank_completed', rank=rank,
            completed_ranks=len(reports), scientific_acceptance=False)), flush=True)
    result = aggregate_semantics(reports, semantic_rank_sha256=pins['verify_semantic_rank_candidate.py'],
        semantic_adapter_sha256=pins['semantic_sequence_adapter_candidate.py'], plan=plan,
        groups=groups, rows_by_sequence=proof['reference_rows_by_sequence'],
        registered_artifacts=request['artifacts'], verifier_sha256=pins[factor],
        extractor_sha256=pins['stream_archive.py'])
    assert result['sequences'] == 46 and result['events'] == 7445 and result['reference_rows'] == 225177
    durable(out/'cohort-coverage.json', result)
    return result
