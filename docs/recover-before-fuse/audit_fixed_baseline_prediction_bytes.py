import json,pathlib,hashlib,datetime
v=pathlib.Path(__file__).resolve().parent;r=v/'resource-cost-independent-20261011';index=json.loads((r/'six-cohort-original-full-timing-readback.json').read_text());out=[]
for cohort in index['cohorts']:
 rows=[]
 for binding in cohort['timing_bindings']:
  p=pathlib.Path(binding['receipt_path']);b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==binding['receipt_sha256'];receipt=json.loads(b);planbytes=(p.parent/'plan.json').read_bytes();assert hashlib.sha256(planbytes).hexdigest()==receipt['files']['plan.json'];plan=json.loads(planbytes);assert plan['protocol']['dataset']=='spd' and plan['protocol']['split']=='train';h=hashlib.sha256();events=objects=0;seen=set();pred=p.parent/'predictions.jsonl'
  with pred.open('rb') as f:
   for line in f:
    h.update(line)
    if not line.strip():continue
    d=json.loads(line);key=d['sequence_id'],d['frame_id'];assert key not in seen;seen.add(key);assert d['sequence_id']==binding['sequence'];assert d['decision_timestamp_us']>=d['box_reference_timestamp_us'];events+=1;objects+=len(d['predictions'])
  assert h.hexdigest()==receipt['files']['predictions.jsonl'];assert events==binding['events']==receipt['completed_events'];rows.append({'sequence':binding['sequence'],'path':str(pred),'prediction_sha256':h.hexdigest(),'events':events,'objects':objects,'split':'train','plan_sha256':receipt['files']['plan.json']})
 assert len(rows)==46;out.append({'method':cohort['method'],'seed':cohort['seed'],'sequences':rows,'events':sum(x['events'] for x in rows),'objects':sum(x['objects'] for x in rows)})
 print(json.dumps({'method':cohort['method'],'seed':cohort['seed'],'verified_sequences':46}),flush=True)
d={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cohorts':out,'scope':'Full prediction file byte hashes and event coverage from existing pinned receipts; SPD/train only','SPD_seen_val_evaluation':False,'paper_metrics_complete':False,'numeric_prediction_recomputation':False};(v/'A-fixed-baseline-full-prediction-byte-readback-current.json').write_text(json.dumps(d,indent=2)+'\n');print('All six prediction cohorts byte-verified',flush=True)
