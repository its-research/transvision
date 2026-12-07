"""Transport candidate text; all control execution and SHA occurs on112."""
from pathlib import Path
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
REMOTE = r'''
import ast,copy,hashlib,json,sys,datetime
from pathlib import Path
p=json.load(sys.stdin);source=p['source'];ns={'__name__':'candidate_not_executed'}
exec(compile(source,'factor_only.py','exec'),ns)
entry_sha=hashlib.sha256(source.encode()).hexdigest()
count=0
def passed():
 global count
 count+=1
def reject(call):
 try:call()
 except (AssertionError,KeyError,TypeError,ValueError):passed()
 else:raise AssertionError('tamper accepted')
c={'sequence_id':'0010','seed':1337,'expected_events':124,'factor_origin_us':1626159837199045,'unchanged':'sentinel'}
s={'origin_us_by_sequence':{'0010':1626159832101030},'cache_manifest_sha256':'4882abe1c88c48559ba188afad45ef2d3be630dd5e79f90e265ea0bc6be39f7a','events':[{'sequence_id':'0010'} for _ in range(124)]}
fixed=ns['corrected_contract'](c,s);assert fixed['factor_origin_us']==1626159832101030 and c['factor_origin_us']==1626159837199045 and fixed['unchanged']=='sentinel';passed()
for key,value in [('sequence_id','0025'),('seed',2027),('expected_events',123),('factor_origin_us',0)]:
 bad=dict(c);bad[key]=value;reject(lambda:ns['corrected_contract'](bad,s))
for key,value in [('origin_us_by_sequence',{'0010':1626159837199045}),('cache_manifest_sha256','wrong'),('events',s['events'][:-1])]:
 bad=dict(s);bad[key]=value;reject(lambda:ns['corrected_contract'](c,bad))
g=dict(approved=True,direct_human_reply_received=True,scope='0010_failed_attempt_factor_origin_only_repair_once',entry_sha256=entry_sha,execution_count=1,automatic_retry=False,original_failed_container='6df35b02d4e69abc70eda246f400688ca1ab4e1a46490eb0455661fdef55bac1',factor_rows=2003,factor_ATOL_RTOL=[1e-4,1e-4],semantic_ATOL_RTOL=[1e-8,1e-8],rerun_six_oracles=False,delete_data=False,source7_transfer_authorized_by_this_grant=False)
ns['validate_grant'](g,entry_sha);passed()
for key,value in [('approved',False),('direct_human_reply_received',False),('scope','wrong'),('entry_sha256','wrong'),('execution_count',2),('automatic_retry',True),('original_failed_container','wrong'),('factor_rows',2002),('factor_ATOL_RTOL',[1e-3,1e-3]),('semantic_ATOL_RTOL',[1e-7,1e-7]),('rerun_six_oracles',True),('delete_data',True),('source7_transfer_authorized_by_this_grant',True)]:
 bad=dict(g);bad[key]=value;reject(lambda:ns['validate_grant'](bad,entry_sha))
assert count==22
old=Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
accept=Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace/source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py')
post=ns['six_report_postconditions'](old,accept)
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),entry_bytes=len(source.encode()),entry_SHA256=entry_sha,synthetic_controls_passed=count,actual_original_six_report_postconditions=post,actual_factor_function_called=False,numeric_oracles_reexecuted=False,authorization_granted=False,synthetic_grant_never_written=True,source7_transfer_started=False,Mac_SHA_or_control_execution=False)))
'''

if __name__ == '__main__':
    payload = json.dumps({'source': (HERE/'factor_only.py').read_text()})
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
        input=payload, text=True, capture_output=True, timeout=120)
    out=HERE/'controls-and-original-six-report-reuse-on112.json'
    with out.open('x') as stream:
        json.dump(dict(SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),stream,indent=2)
    assert r.returncode==0,r.stderr
    print(r.stdout)
