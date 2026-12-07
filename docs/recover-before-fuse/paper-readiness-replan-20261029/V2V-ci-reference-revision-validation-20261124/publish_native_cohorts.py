"""Publish the three-seed main table only after all nine verified native reports exist."""
import json
from pathlib import Path
from statistics import mean, stdev

from read_native_metric_receipt import check, digest
from sync_native_receipts import ROOT, OUT, sync

MANUSCRIPT=Path('/Users/lbin/thesis/tracking/recover-before-fuse/cvpr2017/main.tex')
LABEL=r'\label{tab:v2v-native-merged}'
METRICS=('AMOTA','AMOTP','sAMOTA')


def publish():
    results=[]
    for g in range(9):
        folder=OUT/f'cohort{g}'
        check(folder)
        result=json.loads((folder/'independent-metrics.json').read_bytes())
        assert (result['seed'],result['delay_ms'])==((1337,2027,3407)[g//3],(0,100,200)[g%3])
        results.append(result)
    assert sync()[:2]==(9,9)
    groups=[]
    for delay in (0,100,200):
        rows=[r['metrics'] for r in results if r['delay_ms']==delay]
        assert len(rows)==3
        groups.append((delay,{m:(mean(r[m] for r in rows),stdev(r[m] for r in rows)) for m in METRICS}))
    table=[r'\begin{table*}[t]',r'\centering\small',r'\begin{tabular}{rrrr}',r'\toprule',
           r'Delay (ms) & AMOTA & AMOTP & sAMOTA \\',r'\midrule']
    for delay,fields in groups:
        table.append(' & '.join([str(delay)]+[f'${fields[m][0]:.6f}\\pm{fields[m][1]:.6f}$' for m in METRICS])+r' \\')
    table.extend([r'\bottomrule',r'\end{tabular}',
                  r'\caption{V2V4Real official test, merged vehicle. Each run pools all nine sequences (1,993 frames). Values are means and sample standard deviations across seeds 1337, 2027, and 3407. AMOTP measures matched 3D IoU. The native AMOTA includes negative per-threshold MOTA values. Three RTX 5090 reruns passed independent cross-platform checks, with exact AMOTA and sAMOTA agreement and an AMOTP tolerance scaled to binary64 accumulation; the largest observed AMOTP difference was 3 ULP.}',LABEL,r'\end{table*}'])
    block='\n'.join(table)
    content=MANUSCRIPT.read_text()
    anchor=r'\subsection{E4: System comparisons and inference}'
    assert content.count(anchor)==1
    if LABEL not in content:
        content=content.replace(anchor,anchor+'\n\n'+r'Table~\ref{tab:v2v-native-merged} reports native tracking metrics for the evaluated Recover Before Fuse replay at each delay.'+'\n'+block+'\n')
        content=content.replace('The numerical results below are sealed historical diagnostics,','The SPD diagnostics below are sealed historical results,')
        tmp=MANUSCRIPT.with_suffix('.tex.native-tmp')
        tmp.write_text(content)
        tmp.replace(MANUSCRIPT)
    else:
        # Match only the table containing this unique label.
        start=content.rfind(r'\begin{table*}',0,content.index(LABEL))
        end=content.index(r'\end{table*}',content.index(LABEL))+len(r'\end{table*}')
        assert start>=0
        content=content[:start]+block+content[end:]
        MANUSCRIPT.write_text(content)
    page=ROOT/'nine-cohort-formal-metrics.md'
    title='## 官方 test 的 merged vehicle 正式指标'
    doc=page.read_text().split('\n'+title)[0].rstrip()
    doc=doc.replace('当前可发布的 merged vehicle 队列级正式数值为 0 组。','九组 merged vehicle 正式数值见下表。')
    lines=[title,'','| 种子 | 延迟（ms） | AMOTA | AMOTP | sAMOTA |','|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append('| '+' | '.join([str(r['seed']),str(r['delay_ms'])]+[f"{r['metrics'][m]:.8f}" for m in METRICS])+' |')
    lines+=['','论文主表按延迟汇总三个种子，使用样本标准差（分母为 2）。AMOTP 为 3D IoU，三项指标均以较高值为优。']
    page.write_text(doc+'\n\n'+'\n'.join(lines)+'\n')
    return groups


if __name__=='__main__':
    print(publish())
