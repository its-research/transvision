"""Aggregate completed byte-bound scorer receipts only; no scientific recomputation."""
import datetime,hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
RECEIPTS={
2027:BASE/'v2v-full-replay-inputs-20261011/full-scorer-candidate-20261021/A100-complete-scorer-terminal-readback-7d4d3d5a5b3d4c24a8d45a10345a5a5d.json',
3407:BASE/'v2v-full-replay-inputs-20261011/full-scorer-seed3407-candidate-20261021/storage-optimized/A100-complete-scorer-terminal-readback-a335103095d0497bb274955fd7ee7c92.json',
1337:BASE/'ubuntu26-2-admission-20261021/scorer1337-route-candidate/A100-complete-scorer-terminal-readback-978a8148efe5496fa1f785a5652cec60.json'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 rows=[]
 for seed,p in sorted(RECEIPTS.items()):
  r=json.loads(p.read_bytes())
  assert r['status']=='completed' and r['all_registered_artifact_bytes_read_back'] is True
  assert r['actual_CUDA_cache_scorer_complete_schedule_numeric_pass'] is True
  assert r['case_byte_join']==dict(cases=27,rank_receipts=4,rank_input_pins=58,report_receipt_archive_join_passed=True)
  assert r['scientific_acceptance'] is r['branch_state_accepted'] is r['full_cohort_forward_accepted'] is False
  a=r['artifacts']['independent-complete-scorer-result'];npath=Path(a['path']);assert sha(npath)==a['sha256']
  n=json.loads(npath.read_bytes());assert n['seed']==seed and n['complete_schedule_events']==5979
  assert n['sequences']==9 and n['delays']==3 and n['atol']==n['rtol']==1e-4 and n['Torch_imported'] is False
  rows.append(dict(seed=seed,task_id=r['task_id'],receipt=str(p),receipt_sha256=sha(p),numeric_report_sha256=a['sha256'],cases=27,events=5979,rows=n['rows']))
 report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Three seeds complete cached CUDA scorer schedule only',seeds=rows,scorer_schedule_accepted=True,branch_state_accepted=False,full_cohort_forward_accepted=False,scientific_acceptance=False)
 output=BASE/'three-seed-complete-scorer-summary-20261022.json'
 with output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps(report))
if __name__=='__main__':main()
