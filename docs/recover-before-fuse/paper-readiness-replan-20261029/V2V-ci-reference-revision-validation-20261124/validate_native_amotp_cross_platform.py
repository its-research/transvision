"""Isolated cross-platform check; never edits formal receipts or acceptance rules."""
import json
import math
import re
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request

from package_native_recovery import OUT
from collect_revised_coverage import CoverageReader, metadata_for
from read_native_metric_receipt import digest
from read_native_metric_receipt import threshold_readback

TASK = 'd6c93b6f6e8b429aaed97db6c44eefc4'
SUMMARY = 'AB3DMOT/results/v2v4real/rbf_vehicle/summary_car_average_eval3D.txt'


def compatible(a, b, n):
    # Conservative sensitivity scale for two binary64 sums of n positive
    # threshold terms and one normalization. This is a test envelope, not a
    # bound for errors in geometry upstream of the sums.
    u = 2.0**-53
    gamma = (n+1)*u / (1-(n+1)*u)
    limit = 2*gamma*max(abs(a),abs(b))
    return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=limit


def validate(g):
    c = CoverageReader()
    task = c.get_task(TASK)
    folder = OUT/f'cohort{g}'
    dest = folder/'5090-diagnostic'
    dest.mkdir(exist_ok=True)
    art = metadata_for(task,f'cohort{g}-native-files')
    bundle = dest/'archive'
    if not bundle.exists() or digest(bundle)!=art['hash']:
        tmp = dest/'download.tmp'
        with c.opener.open(Request(art['uri'],headers={'Authorization':c.authorization}),timeout=150) as src, tmp.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        assert digest(tmp)==art['hash']
        tmp.replace(bundle)
    with tarfile.open(bundle) as tar:
        def remote(name):
            return tar.extractfile('formal/'+name).read()
        orig = folder/'formal'
        a,b = [json.loads(raw) for raw in ((orig/'report.json').read_bytes(),remote('report.json'))]
        assert a['metrics']==json.loads((orig/'backend-result.json').read_bytes())['metrics']
        assert b['metrics']==json.loads(remote('backend-result.json'))['metrics']
        for key in ('coverage','wrapper_sha256','source','sequences','protocol','runtime'):
            assert a[key]==b[key],key
        inputs=lambda report:{key.rsplit('/',1)[-1]:value for key,value in report['input_sha256'].items()}
        assert inputs(a)==inputs(b)
        independent=json.loads((folder/'independent-metrics.json').read_bytes())
        assert independent['metrics']==a['metrics']
        receipt_meta=metadata_for(task,f'cohort{g}-native-receipt')
        receipt_bytes=c.read_artifact(receipt_meta)
        import hashlib
        assert hashlib.sha256(receipt_bytes).hexdigest()==receipt_meta['hash']
        receipt=json.loads(receipt_bytes)
        assert receipt['task']==TASK and receipt['group']==g and receipt['metrics']==b['metrics']
        assert receipt['report_sha256']==hashlib.sha256(remote('report.json')).hexdigest()
        for key in a['artifacts']:
            if key.endswith('.txt') or key.endswith('.val') or key=='frame-index.json':
                assert a['artifacts'][key]==b['artifacts'][key],key
        summary=remote(SUMMARY)
        assert summary==(orig/SUMMARY).read_bytes()
        n=threshold_readback(summary.decode(),b['metrics'],31419)
        rows=re.findall(r'evaluation with confidence threshold ([\d.-]+), recall ([\d.]+).*?\n[^\n]+\n([^\n]+)',summary.decode())
        assert len(rows)==n
        left,right=a['metrics'],b['metrics']
        assert left['AMOTA']==right['AMOTA'] and left['sAMOTA']==right['sAMOTA']
        x,y=left['AMOTP'],right['AMOTP']
        assert format(x,'.4f')==format(y,'.4f') and compatible(x,y,n)
        assert not compatible(x,x+1e-12,n) and not compatible(x,float('nan'),n)
        result=dict(group=g,threshold_rows=rows,all_printed_fields_equal=True,official=left,worker=right,
                    delta_ulp=(y-x)/math.ulp(x),archive_sha256=art['hash'],candidate_pass=True)
        (dest/'threshold-comparison.json').write_text(json.dumps(result,indent=2))
        print(g,n,result['delta_ulp'],flush=True)


if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(validate,(2,3,8)))
