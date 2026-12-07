"""Read-only84-event original/candidate prediction-byte control after real replay."""
from pathlib import Path
import argparse,datetime,hashlib,json,tarfile
B=Path('/Volumes/Data/test/recover-before-fuse')
OLD=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit4-failed-collected-20261027/failed-partial-unit.json'
OLD_SHA='729126848dd0caf2c5612351432e272cb011fdd9bb699eb29f6396a2520b145a'
PRED_SHA='970924907efb6b4c4d1e6d8cb8df9d59d04f8e55290d327e943a65d58f165ff8'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def compare(newpath,newsha):
 newpath=Path(newpath).absolute();assert newpath!=OLD and not any(p.is_symlink() for p in (newpath,*newpath.parents));assert sha(OLD)==OLD_SHA and sha(newpath)==newsha
 records=[];oldhash=hashlib.sha256();newhash=hashlib.sha256();mismatches=[]
 with tarfile.open(OLD) as tar:
  member=tar.getmember('complete-unit-0004/replay/predictions.jsonl');assert member.size==71922408
  old=tar.extractfile(member)
  with newpath.open('rb') as new:
   for i in range(84):
    a=old.readline();b=new.readline();assert a.endswith(b'\n') and b.endswith(b'\n');oldhash.update(a);newhash.update(b)
    x=json.loads(a);y=json.loads(b)
    keys=('sequence_id','frame_id','decision_timestamp_us','box_reference_timestamp_us','coordinate_frame','state_layout')
    assert all(x[k]==y[k] for k in keys)
    equal=a==b
    if not equal:mismatches.append(i)
    records.append({'event_ordinal':i,'frame_id':x['frame_id'],'original_line_sha256':hashlib.sha256(a).hexdigest(),'candidate_line_sha256':hashlib.sha256(b).hexdigest(),'byte_exact':equal})
   assert old.read()==b'' and oldhash.hexdigest()==PRED_SHA
   count=84
   for b in new:
    assert b.endswith(b'\n') and b.strip();json.loads(b);count+=1
   assert count==180
 assert sha(OLD)==OLD_SHA and sha(newpath)==newsha
 return {'at':datetime.datetime.now().astimezone().isoformat(),'original_failed_task':'8e05134bd9fa4b3a88b6e0217b803be2','original_archive_sha256':OLD_SHA,'original_prediction_member_sha256':PRED_SHA,'actual_candidate_predictions_sha256':newsha,'original_committed_events':84,'candidate_complete_events':180,'prefix_byte_exact':not mismatches,'mismatch_ordinals':mismatches,'prefix_candidate_sha256':newhash.hexdigest(),'events':records,'event84_or_later_has_no_original_committed_output_reference':True,'audit_state_operation_counts_not_claimed_byte_equal':True,'six_independent_checks_still_required':True,'full81_accepted':False,'source_data_deleted':False}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--predictions',type=Path,required=True);ap.add_argument('--predictions-sha256',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not __import__('sys').flags.optimize
 out=a.output.absolute();assert out.is_relative_to(B) and not any(p.is_symlink() for p in (out,*out.parents))
 result=compare(a.predictions,a.predictions_sha256)
 with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({k:result[k] for k in ('original_committed_events','candidate_complete_events','prefix_byte_exact','mismatch_ordinals','full81_accepted')}))
 # A difference is retained and investigated; never silently change tolerance or delete failures.
 assert result['prefix_byte_exact'],'Full original committed prefix changed; preserve output and investigate'
if __name__=='__main__':main()
