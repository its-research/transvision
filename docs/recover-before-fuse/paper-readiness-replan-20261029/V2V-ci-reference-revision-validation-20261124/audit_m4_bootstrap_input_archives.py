"""Independently bind a diagnostic method’s nine native input archives for resampling."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import download_verified
from join_native_m1_metrics import DELAYS, ROOT, SEEDS, verify_metrics
from native_operating_counts import SUMMARY
from read_native_metric_receipt import digest

PRED = 'AB3DMOT/results/v2v4real/rbf_vehicle/data_0'
GT = 'AB3DMOT/scripts/KITTI/v2v4real_val_label'
SEQMAP = 'AB3DMOT/scripts/KITTI/v2v4real_val_evaluate_tracking.seqmap.val'
NATIVE_FILES = [f'{role}/{i:04d}.txt' for role in (PRED,GT) for i in range(9)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit_archive(client, group, task, reference, expected_gt, method='m4'):
    folder = OUT/method/f'cohort{group}'
    metric = folder/'independent-metrics.json'
    conversion = folder/'independent-conversion.json'
    counts = folder/'independent-operating-counts.json'
    r,a,b = (json.loads(path.read_bytes()) for path in (metric,conversion,counts))
    assert r['group'] == a['group'] == b['group'] == reference['cohort'] == group
    assert verify_metrics(r,SEEDS[group//3],DELAYS[group%3]) == reference[method]
    assert digest(metric) == reference[f'{method}_receipt_sha256'] == b['formal_receipt_sha256']
    assert r['conversion_sha256'] == digest(conversion) and a['ground_truth_sha256'] == expected_gt
    meta = metadata_for(task,f'cohort{group}-native-files')
    receipt = metadata_for(task,f'cohort{group}-native-receipt')
    assert r['task'] == task['id'] and task['status'] == 'completed'
    assert meta['hash'] == r['archive_sha256'] and receipt['hash'] == r['receipt_sha256']
    with TemporaryDirectory(prefix=f'v2v-{method}-bootstrap-input-') as work:
        path = Path(work)/'formal.tar.gz'
        download_verified(client,meta,path)
        with tarfile.open(path,'r:gz') as archive:
            entries = {item.name:item for item in archive.getmembers()}
            assert len(entries) == len(archive.getmembers())
            names = ['report.json', SUMMARY, SEQMAP, *NATIVE_FILES]
            picked = {name:entries['formal/'+name] for name in names}
            assert all(item.isfile() for item in picked.values())
            with archive.extractfile(picked['report.json']) as stream:
                report_bytes = stream.read()
            assert sha(report_bytes) == r['report_sha256']
            report = json.loads(report_bytes)
            assert report['fixture'] is False and report['metrics'] == r['metrics']
            assert report['coverage']['predictions']['frames'] == report['coverage']['ground_truth']['frames'] == 1993
            hashes, sizes = {}, {}
            for name in sorted(names[1:],key=lambda name:picked[name].offset):
                with archive.extractfile(picked[name]) as stream:
                    hashes[name] = hashlib.file_digest(stream,'sha256').hexdigest()
                sizes[name] = picked[name].size
                assert hashes[name] == report['artifacts'][name]
            assert hashes[SUMMARY] == b['source_sha256']
    inputs = {name:hashes[name] for name in (SEQMAP,*NATIVE_FILES)}
    return dict(group=group,seed=r['seed'],delay_ms=r['delay_ms'],formal_task=task['id'],
        formal_metric_receipt_sha256=digest(metric),conversion_sha256=digest(conversion),
        formal_archive_sha256=meta['hash'],native_summary_sha256=hashes[SUMMARY],
        native_input_set_sha256=sha(json.dumps(inputs,sort_keys=True).encode()),
        native_input_sha256=inputs,native_text_bytes_per_sequence={f'{i:04d}':{
            'prediction':sizes[f'{PRED}/{i:04d}.txt'],'ground_truth':sizes[f'{GT}/{i:04d}.txt']}
            for i in range(9)}, formal_report_sha256=r['report_sha256'])


def main(method='m4'):
    source = ROOT/f'{method}-official-comparison.json'
    rows = json.loads(source.read_bytes())['records']
    assert [(r['seed'],r['delay_ms']) for r in rows] == [(s,d) for s in SEEDS for d in DELAYS]
    prior = ROOT/'native-bootstrap-input-storage-audit.json'
    previous = json.loads(prior.read_bytes())
    expected_gt = '101f41ef28773aa88046288140a035aacd423bb55eb0eb5c146824ab37857833'
    client = CoverageReader()
    jobs = {}
    for marker in (OUT/method).glob(f'{method}-metric-dispatch-*.json'):
        row = json.loads(marker.read_bytes())
        task = client.get_task(row['task'])
        jobs.update((g,task) for g in row['groups'])
    data = []
    for g, reference in enumerate(rows):
        row = audit_archive(client,g,jobs[g],reference,expected_gt,method)
        data.append(row)
        print(f'{method.upper()}_BOOTSTRAP_INPUT_STEP',g+1,9,flush=True)
    source_gt = {p:h for p,h in previous['methods']['main'][0]['native_input_sha256'].items()
                 if p.startswith(GT+'/')}
    assert len(source_gt) == 9 and all(row['native_input_sha256'].items() >= source_gt.items() for row in data)
    aliases=[]
    for a,b in ((0,1),(3,4),(6,7)):
        if data[a]['native_input_set_sha256'] == data[b]['native_input_set_sha256']:
            assert data[a]['native_summary_sha256'] == data[b]['native_summary_sha256']
            assert rows[a][method] == rows[b][method]
            aliases.append([a,b])
    count=len({r['native_input_set_sha256'] for r in data})
    assert count == len(data) - len(aliases)
    if method == 'm4':
        assert count == 6
    result = dict(observed_at=datetime.now().astimezone().isoformat(),cohorts=len(data),
                  unique_native_input_sets=count,equal_0_100ms_groups=aliases,rows=data,
                  prior_input_audit_sha256=digest(prior),frozen_plan_sha256=previous['plan_sha256'],
                  source_comparison_sha256=digest(source),formal_draws_executed=0)
    if method != 'm4':
        result['method'] = method
    output = ROOT/f'native-bootstrap-{method}-official-input-addendum.json'
    with NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    Path(stream.name).replace(output)
    print(output,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=('m0','m4'),default='m4')
    main(parser.parse_args().method)
