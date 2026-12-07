"""Seal the three cross-platform checks after both 2027 native totals reproduce."""
import json
from fractions import Fraction

from collect_native_clearml import OUT,digest
from validate_native_amotp_cross_platform import TASK,compatible

ROOT=OUT/'cohort3/5090-diagnostic'


def load(p):
    return json.loads(p.read_bytes())


def main():
    comparisons=load(ROOT/'full-precision-threshold-comparison.json')
    assert len(comparisons)==35
    assert all('association' not in row['first'] and row['original']['tp']==row['matches'] for row in comparisons)
    original,worker=(load(ROOT/f'{k}-geometry-3.json')[1] for k in ('original','worker'))
    assert all(original[k]==worker[k] for k in ('gt_input','gt_rotation','gt_rotated_offsets','gt_corners',
                                                  'prediction_input','prediction_rotation','prediction_rotated_offsets',
                                                  'prediction_corners','clipped_polygon','height'))
    assert original['hull_area']!=worker['hull_area']
    first=comparisons[0]['first']['cost']
    assert first['ids']==[0,2,2,7] and first['row']==0
    assert original['cost']==[first['original']] and worker['cost']==[first['worker']]
    flat=[Fraction.from_float(float.fromhex(x)) for x in original['clipped_polygon']]
    points=list(zip(flat[::2],flat[1::2]))
    area=abs(sum(x1*y2-y1*x2 for (x1,y1),(x2,y2) in zip(points,points[1:]+points[:1])))/2
    report=dict(task=TASK,trace_task=load(ROOT/'trace-task.json')['task'],
                geometry_task=load(ROOT/'probe-task.json')['task'],thresholds=35,
                exact_matched_id_rows=sum(row['matches'] for row in comparisons),
                thresholds_with_motp_difference=sum(r['original']['motp']!=r['worker']['motp'] for r in comparisons),
                first_cost_difference=first,first_divergent_geometry_stage='scipy.spatial.ConvexHull(clipped_polygon).volume',
                reference_area_from_exact_binary64_vertices=str(area),area_rounded_to_binary64=float(area),
                threshold_trace_sha256=digest(ROOT/'full-precision-threshold-comparison.json'),cohorts=[])
    for g in (2,3,8):
        folder=OUT/f'cohort{g}';path=folder/'5090-diagnostic/threshold-comparison.json';r=load(path)
        formal=load(folder/'formal/report.json')
        assert all(digest(folder/'formal'/k)==v for k,v in formal['artifacts'].items())
        assert r['official']==formal['metrics']==load(folder/'independent-metrics.json')['metrics']
        assert r['candidate_pass'] and r['all_printed_fields_equal']
        a,b=r['official'],r['worker']
        assert all(a[k]==b[k] for k in ('AMOTA','sAMOTA'))
        assert compatible(a['AMOTP'],b['AMOTP'],len(r['threshold_rows']))
        if g==3:
            for index,k in enumerate(('original','worker')):
                replay=load(ROOT/f'{k}-trace/reproduced.json')
                assert replay==(a,b)[index]
                total=0.0
                for row in comparisons:total+=float.fromhex(row[k]['motp'])
                assert total/40==replay['AMOTP']
        report['cohorts'].append(dict(group=g,strict_exact=a==b,cross_platform=True,delta_ulp=r['delta_ulp'],
                                      receipt_sha256=digest(path),archive_sha256=r['archive_sha256']))
    result=ROOT/'cross-platform-final.json'
    result.write_text(json.dumps(report,indent=2)+'\n')
    print(result,report['exact_matched_id_rows'],report['thresholds_with_motp_difference'])


if __name__=='__main__':main()
