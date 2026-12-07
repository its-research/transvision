"""Stage unit 62 on 216 using the registered archived reports and qualified fresh-state engine."""
import json
from join_216_stage import stream_archive

from collect_revised_coverage import CoverageReader
from collect_revised_unit_receipts import FLAGS
from join_direct_historical_receipts import historical_source
from prepare_control_census import ROOT, digest, encoded, metadata_for, save_once
from unit68_revised_216 import transfer, remote

BASE = '/run/media/lbin/data/recover-before-fuse/V2V-unit62-acceptance-20261127'
DIR = ROOT/'unit62-216-followup'
TEMPLATES = ROOT/'unit80-216-followup'
ARCHIVE = '0b1382af5e32b65ded7a79e29b9101f2fc09f685f9b7d1e1aa68bded0c0660ab'
DATABASE = '90b59b6ce3250a2f7180c87b6e96fb14879171015fe0328009b9495d93f815ce'
REV = 'ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
REVIEW = '7fb73a2ec58b318628bab30ded27fc033f7d8330ed898157dbe489d38f59ce4a'
HOST = 'lbin-LEGION-REN7000K-26IOB'


def template(name, checksum):
    raw = (TEMPLATES/name).read_bytes()
    assert digest(raw) == checksum
    return raw.decode()


def case_parameters(src):
    for old, new in [
        ('cfcaa564cf147a1015cc41c6e42d8a03037cc37e69ad4a9c764a44ea1db4e950', DATABASE),
        ('60ee7917884205077647f306eb37ec5e259d8e048dba8b7900faba668fe144c3', ARCHIVE),
        ('unit80','unit62'),('unit 80','unit 62'),('80567','81951'),('47936','48000'),
        ('3407, 200000','3407, 0'), ('delay_us=200000','delay_us=0'), ('cpu4','cpu16'),
    ]:
        src=src.replace(old,new)
    import re
    return re.sub(r'\b80\b','62',src)


def source_verifier():
    src=case_parameters(template('verify_sources.py','07fba5f375dc7b818c10ffd5c53de0a539c7e15667295d150f450a12ffce881f'))
    src=src.replace("arc['archive'] == refs['archive.tar.gz']", "dict(arc['archive'],task=arc['producer']) == refs['archive.tar.gz']")
    begin=src.index("    roundoff = get(")
    end=src.index("    db = folder",begin)
    src=src[:begin]+'''    charges = get('activation-charges.json')
    assert all(d['unit']==62 and d['database_sha256']==PIN and d['archive']==refs['archive.tar.gz']
               for d in (prior, charges))
    assert arc['numerical_review']==refs['historical-ci-review.json']
    assert arc['prior_ci_review_sha256']==refs['historical-ci-review.json']['sha256']
    assert prior['charge_receipt_sha256']==refs['activation-charges.json']['sha256']
    assert prior['committed_state_charges']==charges['state_charges']==7480800
    assert prior['retained_states']==charges['retained_states']==81951
    assert prior['late_histories']==27003 and prior['logical_late_ci_steps']==8097359
    assert prior['non_bitwise_final_states']==prior['nonpositive_logical_steps']==prior['positive_input_corrections_verified']==0
    assert prior['max_abs_mean_error']==prior['max_abs_covariance_error']==0.0
    assert prior['requires_roundoff_review'] is False and prior['requires_recursive_replay'] is False
    assert prior['inputs']['all_event_factor_digests_verified'] and prior['inputs']['all_physical_input_rows_verified']
    assert prior['inputs']['all_raw_hashes_and_scalar_columns_verified']
    assert (prior['inputs']['events'],prior['inputs']['rows'])==(375,48000)
    assert sha(source/'decision.json')==REV

'''+src[end:]
    return src.replace("archive=arc['archive']", "archive=refs['archive.tar.gz']")


def stage():
    DIR.mkdir(exist_ok=True)
    c=CoverageReader()
    reg=json.loads((ROOT/'historical-unit62-semantic-task.json').read_bytes())
    row,(review,t,review_hash)=historical_source(c,62)
    assert review_hash==reg['review_sha256']==REVIEW and digest((ROOT/'project-acceptance-reference.json').read_bytes())==REV
    assert row['archive']['sha256']==ARCHIVE and row['case']['delay_us']==0
    tasks={}
    refs={}
    files={}
    def add(name,tid,key):
        if tid not in tasks:
            tasks[tid]=c.get_task(tid)
        a=metadata_for(tasks[tid],key)
        ref=dict(task=tid,key=key,bytes=a['content_size'],sha256=a['hash'])
        refs[name]=ref
        if name!='archive.tar.gz':
            raw=c.read_artifact(a)
            assert len(raw)==ref['bytes'] and digest(raw)==ref['sha256']
            files[name]=raw
        return ref
    assert add('archive.tar.gz',row['producer'],row['archive']['key'])==dict(row['archive'],task=row['producer'])
    assert add('archive-readback.json',reg['readback']['task'],reg['readback']['key'])==reg['readback']
    arc=json.loads(files['archive-readback.json'])
    assert arc['database']['sha256']==DATABASE
    assert add('historical-ci-review.json',t['id'],'unit62-resumed-ci-review')==arc['numerical_review']
    charge=add('activation-charges.json',review['charge_task'],'unit62-activation-charges')
    assert charge['sha256']==review['charge_receipt_sha256']
    for kind in sorted(FLAGS.keys()-{'fresh_state'}):
        ref=add(kind+'.json',reg['raw_task'] if kind in ('raw','factors') else reg['task'],'unit62-independent-'+kind)
        assert tasks[ref['task']]['status']=='completed'
    files['decision.json']=(ROOT/'project-acceptance-reference.json').read_bytes()
    plan=dict(unit=62,revision=REV,registered=refs,archive_members=arc['registered_members'],
              expected_states=81951,events=375,factor_rows=48000,database=arc['database'],case=row['case'])
    files['source-plan.json']=encoded(plan)
    for name in ('revised_oracle.py','parallel_fresh_state.py','runtime_readonly.py'):
        files[name]=(TEMPLATES/name).read_bytes()
    src=source_verifier()
    compile(src,'verify_sources.py','exec')
    files['verify_sources.py']=src.encode()
    transfer(files,BASE+'/inputs')
    archive=refs['archive.tar.gz']
    stream_archive(c,metadata_for(tasks[archive['task']],archive['key']),'archive.tar.gz',archive,remote_root=BASE)
    save_once(DIR/'source-plan.json',files['source-plan.json'])
    remote(f"set -e; cd {BASE}; test \"$(hostname)\" = {HOST}; if test ! -f source-verified.json; then python3 -B inputs/verify_sources.py {BASE} > source-verification.log; fi; python3 -c \"import json; r=json.load(open('source-verified.json')); print('verified',r['unit'],len(r['members']),r['events'],r['factor_rows'])\"")



def fresh_program():
    src=case_parameters(template('unit80_fresh_216.py','0434b1d3cca323429514f0b19f626856c323c2ea9a4a6d693a6b8fb353f87356'))
    src=src.replace('WORKERS = 4','WORKERS = 16').replace('roundoff-review.json','historical-ci-review.json')
    needle="    for name,body in (('parallel_fresh_state.py',engine),"
    assert src.count(needle)==1
    edits=(("parent.f_locals['workers'] != 4","parent.f_locals['workers'] != 16"),
           ("parent.f_locals['rank'] not in range(4)","parent.f_locals['rank'] not in range(16)"),
           ("for rank in range(4):","for rank in range(16):"),
           ("assert len(ranks)==4","assert set(ranks)==set(range(16))"),
           ("_verify_worker(1,4)","_verify_worker(15,16)"),
           ("directory/'rank-1.jsonl'","directory/'rank-15.jsonl'"))
    src=src.replace(needle,"    for old,new in "+repr(edits)+":\n        logger = replace(logger,old,new)\n"+needle)
    return src


def join_program():
    src=case_parameters(template('unit80_join_216.py','899285537a244be5bf15e8635473eda8d68451388d194676d37c95fcd312790b'))
    src=src.replace("roundoff_report=refs['roundoff-review.json']", "ci_review=refs['historical-ci-review.json']")
    src=src.replace("roundoff_rank_reports=[refs[f'roundoff-rank-{i}.json'] for i in range(8)]", "activation_charge_receipt=refs['activation-charges.json']")
    return src.replace("refs['roundoff-review.json']", "refs['historical-ci-review.json']")


def launch():
    from hashlib import sha256
    programs={'unit62_fresh_216.py':fresh_program(),'unit62_join_216.py':join_program()}
    files={k:v.encode() for k,v in programs.items()}
    for name,src in programs.items():
        compile(src,name,'exec')
    transfer(files,BASE+'/entry')
    pins={k:sha256(v).hexdigest() for k,v in files.items()}
    save_once(DIR/'entry-sha256.json',encoded(pins))
    checks='\n'.join(f"printf '%s  %s\\n' {v} entry/{k} | sha256sum -c -" for k,v in pins.items())
    chain=f"""set -eu
cd {BASE}
test "$(hostname)" = {HOST}
mountpoint -q /run/media/lbin/data
test -f source-verified.json
{checks}
systemd-run --user --wait --pipe --unit=rbf-v2v-unit62-fresh-cpu16 --property=Type=exec --property=MemoryAccounting=yes --property=MemoryHigh=20G --property=MemoryMax=24G --property=Nice=5 --property=Restart=no /usr/bin/python3 -Bu {BASE}/entry/unit62_fresh_216.py
/usr/bin/python3 -Bu {BASE}/entry/unit62_join_216.py
"""
    transfer({'chain.sh':chain.encode()},BASE+'/entry')
    remote(f"""set -eu
cd {BASE}
if test ! -d fresh-cpu16-once && test "$(systemctl --user show -p LoadState --value rbf-v2v-unit62-chain.service)" = not-found; then
 systemd-run --user --unit=rbf-v2v-unit62-chain --working-directory={BASE} --property=Type=exec --property=Restart=no --property=RemainAfterExit=yes --property=StandardOutput=append:{BASE}/chain.log --property=StandardError=inherit /bin/bash {BASE}/entry/chain.sh
fi
systemctl --user show rbf-v2v-unit62-chain -p ActiveState -p SubState""")


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('stage','launch'))
    {'stage':stage,'launch':launch}[parser.parse_args().phase]()
