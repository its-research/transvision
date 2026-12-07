"""Derive sequence0055 once-only control and collection; no remote calls."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent
OLD=P.parents[1]/'teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/first0037-complete-numeric-preparation'
s=(OLD/'control_first0037_once.py').read_text().replace('0037','0055').replace('20261028','20261030').replace("len(manifest['files'])==18","len(manifest['files'])==19").replace('verified_files=18','verified_files=19').replace('1168982016','1800871936').replace('==119','==199').replace('source-stage-manifest.json','candidate-stage-manifest.json')
for name in ['rbf-original1337-four-raw-factor-source-stable-','rbf-teacher-final-model-reference-','rbf-teacher1337-seq0060-original-numeric-','rbf-original1337-first0030-cache-numeric-']:
 s=s.replace(name+'20261030',name+'20261028')
a=s.index(' prior_state=json.loads(');b=s.index(" pre=json.loads((root/'preflight-complete.json')",a);s=s[:a]+s[b:]
a=s.index("  if a.mode=='numeric':\n   assert a.qualified0030");b=s.index('  marker=HERE/',a);s=s[:a]+s[b:]
s=s.replace(";ap.add_argument('--qualified0030',type=Path)",'')
s=s.replace("assert auth['stage_manifest_SHA']==p['manifest_SHA']", "assert auth['stage_manifest_SHA']==p['manifest_SHA']\nassert auth['controller_SHA']==p['controller_SHA']")
s=s.replace('manifest_SHA=sha(manifest_path))','manifest_SHA=sha(manifest_path),controller_SHA=sha(Path(__file__)))')
s=s.replace("assert auth['stage_manifest_SHA']==sha(manifest_path);payload['authorization']=auth", "validate_authorization(auth,a.mode,sha(manifest_path),sha(Path(__file__)));payload['authorization']=auth")
gate='''\ndef validate_authorization(auth, mode, manifest_SHA, controller_SHA):
 assert mode in ('stage','preflight','numeric')
 assert auth['approved'] is True and auth['direct_human_reply_received'] is True
 assert auth['scope'] == 'original1337_first0055_full_independent_numeric_once'
 assert auth['stage_manifest_SHA'] == manifest_SHA and auth['controller_SHA'] == controller_SHA
 assert auth['stage_count'] == auth['source_preflight_count'] == auth['execution_count'] == 1
 assert auth['preserve_current_tasks'] is True
 assert auth['semantic_ATOL_RTOL'] == [1e-8,1e-8] and auth['factor_ATOL_RTOL'] == [1e-4,1e-4]
 assert auth['sequence'] == '0055' and auth['seed'] == 1337
 assert auth['expected_events'] == 199 and auth['expected_factor_rows'] == 3123
 assert auth['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
 assert auth['automatic_retry'] is False

'''
a=s.index('\ndef main():');s=s[:a]+gate+s[a:]
compile(s,'control0055','exec');(P/'control_first0055_once.py').write_text(s)
s=(OLD/'collect_first0037_once.py').read_text().replace('0037','0055').replace('20261028','20261030').replace('source-stage-manifest.json','candidate-stage-manifest.json').replace('source_bytes.json','source_preparation.json').replace("source['files']","source['original_files']").replace('==119','==199').replace('events=119','events=199').replace('4358','3123').replace('15192','22383').replace('==449','==454')
s=s.replace("POSTCHECK=HERE.parents[1]/'postcheck_original_rank6_completed.py'",'POSTCHECK=Path('+repr(str((OLD.parents[1]/'postcheck_original_rank6_completed.py').resolve()))+')')
s=s.replace('a55d674c54a44b3941ed2995c401eafe5da56a8028531007fc247851e25ed385','47a9b5bf0d028241ecb705f5b3a4882e87cd312d61d7d2bcdfa210a2dc1bce62').replace('c1bac607781a948dc92cf3d07e85a2484d7c26ef672e6217a59a9749c5eda43c','0d820079f366ce421ea25319d046f2ab361840ed567807ac957f91694e7e29b0')
s=s.replace("logs=subprocess.run(['docker','logs',name],capture_output=True)","logs=subprocess.run(['docker','logs',name],capture_output=True)\ninspect=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]")
s=s.replace('record=dict(at=time.time(),state=state,files={},large_files=[])',"record=dict(at=time.time(),state=state,container_identity=dict(Id=inspect['Id'],Image=inspect['Image'],Path=inspect['Path'],Args=inspect['Args'],Name=inspect['Name']),files={},large_files=[])")
s=s.replace("assert d['state']['Status']=='exited'", "identity=d['container_identity'];assert identity['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'\n assert '/job/run_first0055_complete_cache_candidate.py' in identity['Args']\n assert d['state']['Status']=='exited'")
compile(s,'collect0055','exec');(P/'collect_first0055_once.py').write_text(s)
print(json.dumps(dict(controller=str(P/'control_first0055_once.py'),collector=str(P/'collect_first0055_once.py'),execute=False)))
