"""Synthetic boundary controls only; never opens a production database."""
import datetime, hashlib, json, math, time
from pathlib import Path
from load_exact_state_kernel_raw_v2 import build
from synthetic_state_operator_checks import kernel, encode
P=Path(__file__).resolve().parent

def append(k,i,score,state_us):
    features=[0.0]*203;features[138]=1.0
    raw={'sequence_id':'synthetic','node':{'node_id':str(i),'source_id':i%2,'information_us':i*1000000,'arrival_us':i*1000000,'frame_id':str(i)},'detection_index':i,'state_us':state_us,'mean':[float(i),0,0,4,2,1,0,1,0],'covariance':k_module.np.eye(9).tolist(),'score':score,'features':features,'source_cache_sha256':'0'*64}
    k.db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?)',(i,encode(raw),score,state_us,i%2,str(i)))
    k.db.execute('INSERT INTO prefixes VALUES(?,?,?,?,?,?,?,?)',(i+1,i or None,i+1,0,0,i or None,'[]','0'*64))

def main():
    global k_module
    start=time.monotonic();old_module,old_ast=build('original');new_module,new_ast=build('candidate');k_module=old_module
    assert {k for k in old_ast if old_ast[k]!=new_ast[k]}=={'kernel:_predict'}
    rows=[]
    cases=[]
    for s in [math.nextafter(.3,-math.inf),.3,math.nextafter(.3,math.inf)]:
        cases.append(('birth_ULP',s,0,.9,int(s>=.3)))
    for reference in [1999999,2000000,2000001]:
        cases.append(('age_microsecond',.8,reference,.9,int(reference<=2000000)))
    for s in [math.nextafter(.5,-math.inf),.5,math.nextafter(.5,math.inf)]:
        cases.append(('decayed_prune_ULP',s,1000000,.1,int(s*.1>=.05)))
    for name,score,reference,survival,count in cases:
        old=kernel(old_module,[score],[0],reference);new=kernel(new_module,[score],[0],reference)
        old.config.state.survival_per_second=new.config.state.survival_per_second=survival
        a,b=old._predict(1,reference),new._predict(1,reference)
        assert encode(a)==encode(b) and len(a)==count,(name,score,reference)
        rows.append({'boundary':name,'score_hex':score.hex(),'reference_us':reference,'survival':survival,'outputs':count,'byte_exact':True})
        old.db.close();new.db.close()
    histories=[]
    # Entire low-score prefix is deferred. Later eligible observations include
    # equal timestamps and out-of-order timestamps, after clearing prefix caches.
    for variant,late_time in enumerate([0,500000,1000000,2000000]):
        old=kernel(old_module,[.1],[0],0);new=kernel(new_module,[.1],[0],0)
        compares=0
        steps=[(.2,1000000),(.15,500000),(.3,late_time),(.8,3000000)]
        assert encode(old._predict(1,0))==encode(new._predict(1,0));assert new.state_updates==0
        for i,(score,state_us) in enumerate(steps,1):
            for k in [old,new]:
                append(k,i,score,state_us);k.cache.clear();k.row_cache.clear();k.state_updates=0
            for reference in [3000000,5000000,5000001]:
                a,b=old._predict(i+1,reference),new._predict(i+1,reference)
                assert encode(a)==encode(b),(variant,i,reference);compares+=1
            # Audit the deferred state using exact original unchanged operators.
            if i==len(steps):assert encode(old._ensure_state(i+1))==encode(new._ensure_state(i+1))
            assert max(old.state_updates,new.state_updates)<=65536
        histories.append({'late_state_us':late_time,'observations':5,'output_comparisons':compares,'terminal_state_byte_exact':True,'prefix_caches_cleared_at_each_append':True})
        old.db.close();new.db.close()
    source_names=['synthetic_threshold_and_deferred_history_control.py','load_exact_state_kernel_raw_v2.py','synthetic_state_operator_checks.py','persistent_forest_output_prefilter_candidate.py']
    source=[{'path':str(P/n),'sha256':hashlib.sha256((P/n).read_bytes()).hexdigest()} for n in source_names]
    result={'at':datetime.datetime.now().astimezone().isoformat(),'boundary_cases':rows,'deferred_histories':histories,'all_passed':True,'source_readback':source,'only_predict_AST_changed':True,'original_work_cap':65536,'real_data_used':False,'failed_event_replayed':False,'production_failure_resolved':False,'whole_sequence_accepted':False,'active_task_modified':False,'wall_seconds':time.monotonic()-start}
    out=P/'synthetic-threshold-and-deferred-history-control-result.json'
    with out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    assert json.loads(out.read_bytes())==result
    print(json.dumps({'boundary_cases':len(rows),'deferred_histories':len(histories),'output_comparisons':len(rows)+sum(r['output_comparisons'] for r in histories)+len(histories),'all_passed':True,'real_data_used':False,'wall_seconds':result['wall_seconds']}))
if __name__=='__main__':main()
