"""Join source-checked partial reports only; never grant cohort acceptance."""
from pathlib import Path
import base64,json,shlex,subprocess
D=Path(__file__).absolute().parent
REMOTE=r'''
import base64,datetime,hashlib,json,sys
p=json.load(sys.stdin)
def body(key):return base64.b64decode(p[key],validate=True)
prior_raw,proof_raw,seal_raw=body('prior'),body('proof'),body('seal')
assert hashlib.sha256(prior_raw).hexdigest()=='071a5fc5e49ab51510116408bea452c359842c4566a74d743da2359cfd26b2bf'
prior,proof,seal=map(json.loads,[prior_raw,proof_raw,seal_raw])
assert seal['all_saved_files_SHA_verified_on112'] is True
files={r['name']:r for r in seal['files']}
pin=files['unchanged-original30-partial-source-check.json']
assert len(proof_raw)==pin['bytes'] and hashlib.sha256(proof_raw).hexdigest()==pin['sha256']
assert proof['original_per_report_assertions_preserved']==30 and proof['original_loop_AST_identical_in_this_interpreter'] is True
assert proof['checker']['sha256']=='8098445cc6e63e14824ebafe2c423110d32d4ee96ae267ed2a19f6db636e59ba'
assert proof['scientific_acceptance'] is False and proof['full46_six_scope_join_still_required'] is True
assert proof['new_numeric_execution'] is False and len(proof['records'])==1
row=proof['records'][0];assert row['sequence_id']=='0036'
assert (row['events'],row['labels'],row['factors'])==(176,168110,1562)
for name,pin in row['quartet'].items():
 actual=files[name+'-0036'];assert actual['bytes']==pin['bytes'] and actual['sha256']==pin['sha256']
assert prior['source_checked_report_count']==len(prior['source_checked_sequences'])==16
assert len(set(prior['source_checked_sequences']))==16 and '0036' not in prior['source_checked_sequences']
assert prior['complete_six_scope_teacher_sequences']==1 and prior['full_teacher_qualified'] is False
result=dict(kind='teacher3407_seventeen_original30_report_source_checks_partial_index',
 at=datetime.datetime.now().astimezone().isoformat(),source_checked_sequences=sorted(prior['source_checked_sequences']+['0036']),
 source_checked_report_count=17,reported_counts={k:prior['reported_counts'][k]+row[r] for k,r in [('events','events'),('labels','labels'),('factor_rows','factors')]},
 prior_sixteen_index_SHA256=hashlib.sha256(prior_raw).hexdigest(),new0036_source_proof_SHA256=hashlib.sha256(proof_raw).hexdigest(),
 new0036_saved_byte_readback_SHA256=hashlib.sha256(seal_raw).hexdigest(),
 new0036_wall_seconds={k:row[k] for k in ['target_wall_seconds','trajectory_wall_seconds','child_wall_seconds']},
 source_checked_target_reports_not_complete_sequence_or_cohort_acceptance=True,
 whole45_terminal_and_full46_source_join_still_required=True,complete_six_scope_teacher_sequences=1,
 full_teacher_qualified=False,priority_training_admitted=False,full_A_K_complete=False)
raw=(json.dumps(result,indent=2)+'\n').encode()
print(json.dumps(dict(raw=base64.b64encode(raw).decode(),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),summary=result)))
'''
def call(code,payload):
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    return json.loads(r.stdout)
def main():
    root=D/'reconciled-current-evidence';out=root/'seventeen-partial-source-checked-target-index.json'
    assert not out.exists()
    payload={k:base64.b64encode(q.read_bytes()).decode() for k,q in dict(prior=root/'sixteen-partial-source-checked-target-index.json',proof=D/'teacher0036-readback/unchanged-original30-partial-source-check.json',seal=D/'teacher0036-readback/complete-SHA-readback.json').items()}
    result=call(REMOTE,payload);out.write_bytes(base64.b64decode(result['raw'],validate=True))
    result['raw']=base64.b64encode(out.read_bytes()).decode()
    checked=call("import base64,hashlib,json,sys;p=json.load(sys.stdin);b=base64.b64decode(p['raw'],validate=True);assert len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256'];print(json.dumps(dict(saved_index_SHA_verified_on112=True,sha256=p['sha256'],bytes=len(b))))",result)
    (root/'seventeen-index-saved-SHA-on112.json').write_text(json.dumps(checked,indent=2)+'\n')
    print(json.dumps(result['summary']))
if __name__=='__main__':main()
