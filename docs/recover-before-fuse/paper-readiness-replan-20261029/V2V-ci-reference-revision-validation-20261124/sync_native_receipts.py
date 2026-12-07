"""Synchronize verified receipts and the status of the nine formal cohorts."""
import json
from pathlib import Path

from read_native_metric_receipt import digest

ROOT=Path(__file__).resolve().parent
EVIDENCE=ROOT/'formal-cohort-readbacks'
OUT=Path('/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation')


def sync():
    EVIDENCE.mkdir(exist_ok=True)
    page=ROOT/'nine-cohort-formal-metrics.md'
    lines=page.read_text().splitlines()
    nc=nm=boxes=0
    for group in range(9):
        seed=(1337,2027,3407)[group//3]
        delay=(0,100,200)[group%3]
        prefix=f'| {seed} | {delay} |'
        ix,=[i for i,line in enumerate(lines) if line.startswith(prefix) and len(line.split('|'))==8]
        dest=OUT/f'cohort{group}'
        state='等待完整转换回执'
        c=dest/'independent-conversion.json'
        if c.exists():
            v=json.loads(c.read_bytes())
            assert (v['seed'],v['delay_ms'],v['frames'],v['sequences'])==(seed,delay,1993,9)
            assert digest(dest/'converted/manifest.json')==v['converted_manifest_sha256']
            copy=EVIDENCE/f'seed{seed}-delay{delay}-conversion.json'
            copy.write_bytes(c.read_bytes())
            nc+=1
            boxes+=v['objects']
            state=f"[{v['objects']:,} 框独立转换通过](formal-cohort-readbacks/{copy.name})"
            if (dest/'formal/invocation.json').exists():
                state+='，指标已启动'
            metric=dest/'independent-metrics.json'
            if metric.exists():
                result=json.loads(metric.read_bytes())
                assert result['conversion_sha256']==digest(c) and result['report_sha256']==digest(dest/'formal/report.json')
                ref=EVIDENCE/f'seed{seed}-delay{delay}-metrics.json'
                ref.write_bytes(metric.read_bytes())
                nm+=1
                state=f'[指标独立核对通过](formal-cohort-readbacks/{ref.name})'
        cells=lines[ix].split('|')
        cells[-2]=' '+state+' '
        lines[ix]='|'.join(cells)
    import re
    lines[2]=re.sub(r'队列级正式指标通过 \d+/9',f'九序列转换验收 {nc}/9，队列级正式指标通过 {nm}/9',re.sub(r'九序列转换验收 \d+/9，','',lines[2]))
    page.write_text('\n'.join(lines)+'\n')
    return nc,nm,boxes


if __name__=='__main__':
    print(sync())
