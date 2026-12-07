"""Independently reopen the native report, exact metric payload, summary and bound files."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def threshold_readback(summary,metrics,gt_objects,rows=None):
    lines=summary.splitlines()
    mota=[]
    smota=[]
    motp=[]
    for i,line in enumerate(lines):
        matched=re.search(r'evaluation with confidence threshold ([-.0-9]+), recall ([.0-9]+)',line)
        if not matched:
            continue
        confidence, target_recall=matched.groups()
        recall=float(target_recall)
        fields=lines[i+2].split()
        assert len(fields)==14 and recall>0
        ids=int(fields[5])
        tp,fp,fn=map(int,fields[-3:])
        assert tp+fn==gt_objects
        errors=fn+fp+ids
        m=1-errors/gt_objects
        scaled=min(1,max(0,1-(errors-(1-recall)*gt_objects)/(recall*gt_objects)))
        assert abs(m-float(fields[1]))<=0.0000500001 and abs(scaled-float(fields[0]))<=0.0000500001
        if rows is not None:
            rows.append(dict(confidence=confidence, recall=target_recall, TP=tp, FP=fp, FN=fn,
                             IDS=ids, Frag=int(fields[6]), MOTP=fields[2]))
        mota.append(m)
        smota.append(scaled)
        motp.append(float(fields[2]))
    assert len(mota)<=40
    for name,terms in [('AMOTA',mota),('sAMOTA',smota),('AMOTP',motp)]:
        limit=(0.00005*len(terms)/40 if name=='AMOTP' else 0)+1e-12
        assert abs(math.fsum(terms)/40-metrics[name])<=limit
    return len(mota)


def check(directory, rows=None):
    conversion=json.loads((directory/'independent-conversion.json').read_bytes())
    output=directory/'formal'
    report=json.loads((output/'report.json').read_bytes())
    payload=json.loads((output/'backend-result.json').read_bytes())
    assert report['fixture'] is False and report['status']=='native_metrics_computed'
    assert set(report['metrics'])=={'AMOTA','AMOTP','sAMOTA'} and payload['metrics']==report['metrics']
    for filename,expected in report['artifacts'].items():
        assert digest(output/filename)==expected
    manifest=directory/'converted/manifest.json'
    source_directory=manifest.parent
    for staging in ('stage216.json','stage-clearml.json'):
        remote_stage=directory/staging
        if remote_stage.exists():
            stage=json.loads(remote_stage.read_bytes())
            remote_root=Path(stage['remote_directory'])
            if str(remote_root/'manifest.json') in report['input_sha256']:
                assert stage['converted_manifest_sha256']==conversion['converted_manifest_sha256']
                source_directory=remote_root
                break
    expected_names={'manifest.json','predictions.jsonl','ground_truth.jsonl','conversion-receipt.json'}
    assert set(report['input_sha256'])=={str(source_directory/n) for n in expected_names}
    for filename,expected in report['input_sha256'].items():
        assert digest(manifest.parent/Path(filename).name)==expected
    assert digest(manifest)==conversion['converted_manifest_sha256']
    spec=json.loads(manifest.read_bytes())
    assert spec['predictions']['sha256']==conversion['predictions_sha256']
    assert spec['ground_truth']['sha256']==conversion['ground_truth_sha256']
    assert report['input_sha256'][str(source_directory/'manifest.json')]==conversion['converted_manifest_sha256']
    summary=(output/'AB3DMOT/results/v2v4real/rbf_vehicle/summary_car_average_eval3D.txt').read_text()
    match=re.search(r'sAMOTA\s+AMOTA\s+AMOTP\s*\n\s*([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)',summary)
    assert match
    for field,value in zip(('sAMOTA','AMOTA','AMOTP'),match.groups()):
        assert math.isfinite(report['metrics'][field]) and format(report['metrics'][field],'.4f')==value
    thresholds=threshold_readback(summary,report['metrics'],31419,rows)
    result=dict(verified_thresholds=thresholds,seed=conversion['seed'],delay_ms=conversion['delay_ms'],frames=conversion['frames'],
                sequences=conversion['sequences'],objects=conversion['objects'],metrics=report['metrics'],
                report_sha256=digest(output/'report.json'),conversion_sha256=digest(directory/'independent-conversion.json'))
    (directory/'independent-metrics.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    check(Path(sys.argv[1]).resolve())
