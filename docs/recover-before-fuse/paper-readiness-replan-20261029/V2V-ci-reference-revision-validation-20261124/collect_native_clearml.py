"""Verify and reopen recovery reports emitted by the private ClearML evaluator."""
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request

from collect_revised_coverage import CoverageReader,metadata_for
from read_native_metric_receipt import digest,check
from validate_native_amotp_cross_platform import compatible
from package_native_recovery import OUT


def collect(c,task,binding,g):
    folder=OUT/f'cohort{g}'
    done=folder/'clearml-result-readback.json'
    if done.exists() and json.loads(done.read_bytes()).get('task') == task['id'] and json.loads(done.read_bytes()).get('precision_policy') == 'native-cross-platform-v1':
        return True
    keys={a['key'] for a in task['execution'].get('artifacts',[])}
    report_key=f'cohort{g}-native-receipt'
    files_key=f'cohort{g}-native-files'
    if not {report_key,files_key}<=keys:return False
    meta=metadata_for(task,report_key)
    raw=c.read_artifact(meta)
    assert len(raw)==meta['content_size'] and hashlib.sha256(raw).hexdigest()==meta['hash']
    rec=json.loads(raw)
    assert rec['group']==g and rec['task']==task['id'] and rec['package_sha256']==binding['package']
    assert rec['converted_manifest_sha256']==digest(folder/'converted/manifest.json')
    path=Path(rec['remote_directory'])
    assert path.parent.name==f'cohort{g}' and path.name=='converted' and path.parent.parent.name.startswith('v2v-native-'+task['id']+'-')
    art=metadata_for(task,files_key)
    assert urlsplit(art['uri']).netloc in {'10.100.34.118:8081','10.100.35.118:8081'}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp=Path(tmp)
        h=hashlib.sha256()
        with c.opener.open(Request(art['uri'],headers={'Authorization':c.authorization}),timeout=150) as src, (tmp/'archive').open('wb') as dst:
            while block:=src.read(4<<20):
                h.update(block)
                dst.write(block)
        assert (tmp/'archive').stat().st_size==art['content_size'] and h.hexdigest()==art['hash']
        with tarfile.open(tmp/'archive') as archive:archive.extractall(tmp,filter='data')
        candidate=tmp/'formal'
        assert digest(candidate/'report.json')==rec['report_sha256']
        # Independently read the downloaded worker archive before comparing it to the published run.
        (tmp/'converted').symlink_to(folder/'converted',target_is_directory=True)
        (tmp/'independent-conversion.json').symlink_to(folder/'independent-conversion.json')
        (tmp/'stage-clearml.json').write_text(json.dumps(rec))
        check(tmp)
        remote=json.loads((tmp/'independent-metrics.json').read_bytes())
        if (folder/'independent-metrics.json').exists():
            official=json.loads((folder/'independent-metrics.json').read_bytes())
            fields=('seed','delay_ms','frames','sequences','objects','verified_thresholds','conversion_sha256')
            differences=[field for field in fields if remote[field]!=official[field]]
            if differences:
                raise ValueError(f'group {g} differs from formal receipt in {differences}')
            left,right=official['metrics'],remote['metrics']
            assert all(left[k]==right[k] for k in ('AMOTA','sAMOTA'))
            assert compatible(left['AMOTP'],right['AMOTP'],remote['verified_thresholds'])
            summary='AB3DMOT/results/v2v4real/rbf_vehicle/summary_car_average_eval3D.txt'
            assert (candidate/summary).read_bytes()==(folder/'formal'/summary).read_bytes()
        target=folder/'formal'
        (folder/'stage-clearml.json').write_text(json.dumps(rec,indent=2)+'\n')
        if not target.exists():
            try:candidate.rename(target)
            except OSError:
                if not (target/'report.json').exists():raise
        if candidate.exists():
            extra=json.loads((candidate/'report.json').read_bytes())
            authoritative=json.loads((target/'report.json').read_bytes())
            if not (all(authoritative['metrics'][k]==extra['metrics'][k] for k in ('AMOTA','sAMOTA')) and compatible(authoritative['metrics']['AMOTP'],extra['metrics']['AMOTP'],remote['verified_thresholds'])):
                candidate.rename(folder/'formal-clearml-discrepancy')
                raise ValueError(f'cross-host discrepancy for cohort {g}')
        check(folder)
    done.write_text(json.dumps(dict(precision_policy='native-cross-platform-v1',official_report_sha256=digest(folder/'formal/report.json'),task=task['id'],unit_group=g,archive_sha256=art['hash'],metrics=rec['metrics'],receipt_sha256=meta['hash']),indent=2)+'\n')
    return True


def main():
    reg=OUT/'native-clearml-compute-task.json'
    while not reg.exists():time.sleep(15)
    binding=json.loads(reg.read_bytes())
    c=CoverageReader()
    while True:
        t=c._api('tasks.get_by_id',{'task':binding['task']})['task']
        results=[collect(c,t,binding,g) for g in binding['cases']]
        if all(results):return
        if t['status'] in ('failed','stopped','completed'):
            raise RuntimeError(f"task {t['id']} is {t['status']}; native receipts {results}")
        time.sleep(30)


if __name__=='__main__':
    main()
