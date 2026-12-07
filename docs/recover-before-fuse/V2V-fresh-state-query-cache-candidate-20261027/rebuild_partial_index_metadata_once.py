"""Rebuild coverage and all terminal summary references from preserved source reports; no numerical work."""
import datetime,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
O=V/'ubuntu26-full-replay-20261025';F=O/'remaining80-first-wave-20261026'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
source=F/'persistent-report-index-partial-unit0-unit1-unit2-20261026.json'
assert sha(source)=='188458f8694302b00c1aaf9a6ed54540e09dd1fdba3d4fc69afab78a58141949'
x=json.loads(source.read_bytes())
units_path=V/'full81-original-execution-units-20261024/execution-units.json'
assert sha(units_path)=='028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
units=json.loads(units_path.read_bytes())['units']
key=lambda r:(r['seed'],r['sequence_id'],r['delay_us'])
bykey={key(u):i for i,u in enumerate(units)}
assert len(units)==len(bykey)==81
indices=[bykey[key(case)] for case in x['cases']]
assert indices==[0,1,2]
proofs=[(O/'unit0-six-checks-terminal-readback-20261026.json','016be6ba1a9113ca27b4b38ac7369d0feeeabae4d5e1f6c1c4adffb86433e1d8'),(F/'unit1-six-checks-terminal-readback-20261026.json','4e139c6a28e334c90d558c36f3670bfa15164acda70e96fdfcfcbf1d5eed2ebe'),(F/'unit2-six-checks-terminal-readback-20261026.json','138ba0210056744ea7ab82bc5c17372e6da8d556ebed01435ebd77b9b656357d')]
summaries=[]
for index,(path,digest) in enumerate(proofs):
    assert sha(path)==digest
    report=json.loads(path.read_bytes())
    assert report['unit_index']==index
    if index==0:
        assert report['six_declared_checks_completed'] and report['exit_code']==0
        record=x['unit_summaries'][0]
    else:
        assert report['six_checks_accepted_scoped_unit'] and report['full_database_and_six_report_SHA_readback']
        record={'path':report['summary'],'sha256':report['summary_sha256'],'terminal_readback':{'path':str(path),'sha256':digest}}
    assert sha(record['path'])==record['sha256']
    summaries.append(record)
    for kind in ['raw','factors','structure','causal','fresh_state','conditional_action_search']:
        record=x['cases'][index][kind]
        assert sha(record['path'])==record['sha256']
assert len(summaries)==len(x['cases'])==3
x['prior_stale_coverage']=x['coverage']
x['coverage']={'required_cases':81,'recorded_cases':len(indices),'recorded_events':sum(units[i]['events'] for i in indices),'recorded_factor_rows':sum(units[i]['expected_original_factor_rows'] for i in indices),'not_yet_recorded_unit_indices':[i for i in range(81) if i not in indices]}
x['unit_summaries']=summaries
x['created_at']=datetime.datetime.now().astimezone().isoformat()
x['source_previous_index']={'path':str(source),'sha256':sha(source)}
x['correction']='coverage and all three terminal summary references rebuilt from actual bound cases; historical source and intermediate metadata retained'
x['intermediate_metadata_fix']='first metadata generator wrote after unit0 due loop indentation; this version writes only after all three terminal references are bound; numerical reports unchanged'
assert x['coverage']['recorded_events']==405 and x['coverage']['recorded_factor_rows']==32891
out=P/'persistent-report-index-partial-units0-2-corrected-v2.json'
assert not out.exists()
out.write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps({'index':str(out),'sha256':sha(out),'cases':len(x['cases']),'terminal_summaries':len(summaries),'recorded_events':405,'recorded_factor_rows':32891,'full81_accepted':False}))
