from pathlib import Path
exec(Path('measure_multicore_112.py').read_text().split('result=measure(')[0])
import random,statistics
from threaded_factors import ThreadedRestrictedFactors as Old
from prepared_threaded_factors_candidate import PreparedThreadedFactors as V1, METRICS
from prepared_threaded_factors_v2_candidate import PreparedThreadedFactors as V2
expected=original.children(prefix);expected_roots=[original.roots(x) for x in expected]
rng=random.Random(2027);samples=[]
for rep in range(7):
 order=[('original_adapter',Old),('prepared_v1',V1),('prepared_v2',V2)];rng.shuffle(order)
 for name,factory in order:
  METRICS.clear();METRICS.update(wrappers=0,calls=0,max_native_workers=0)
  w,c=time.perf_counter(),time.process_time();obj=factory(original,'/output/native.so',8)
  setup=time.perf_counter()-w;setupcpu=time.process_time()-c;w,c=time.perf_counter(),time.process_time();actual=obj.children(prefix)
  wall=time.perf_counter()-w;cpu=time.process_time()-c
  assert actual==expected and [obj.roots(x) for x in actual]==expected_roots
  samples.append(dict(version=name,repetition=rep,setup_seconds=setup,setup_CPU_seconds=setupcpu,call_seconds=wall,call_CPU_seconds=cpu,total_seconds=setup+wall,max_native_workers=obj.max_native_workers,stages=dict(METRICS)))
r={'passed':True,'scope':'same real historical prefix, controlled 130-parent fanout; not event313 latency','samples':samples,'medians':{name:{key:statistics.median(s[key] for s in samples if s['version']==name) for key in ('setup_seconds','call_seconds','call_CPU_seconds','total_seconds')} for name in ('original_adapter','prepared_v1','prepared_v2')}}
Path('/output/prepared-comparison.json').write_text(json.dumps(r,indent=2));print(json.dumps(r['medians']))
