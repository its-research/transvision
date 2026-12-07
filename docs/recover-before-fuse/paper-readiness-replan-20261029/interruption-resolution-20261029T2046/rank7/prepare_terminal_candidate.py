"""Prepare wrapper-only observability candidate; never execute remote source code."""
from pathlib import Path
import ast
import hashlib
import json

P=Path(__file__).resolve().parent
REPO=P.parents[4]
ORIGINAL=REPO/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916/read_batch_once.py'
EXPECTED='7019c4f9bd9ddb6a7bb0d1b14762777d1005f8e8dbacfc44f5fe3dc8e9c591fc'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert sha(ORIGINAL)==EXPECTED
    text=ORIGINAL.read_text(); tree=ast.parse(text)
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REMOTE' for t in n.targets))
    original=ast.literal_eval(assignment.value)
    marker='code=1\ntry:\n'; prefix=original[:original.index(marker)]
    helper=(P/'terminal_observation.py').read_text()
    candidate=prefix+'\n'+helper+'''\nobservation=TerminalObservation(sys.stderr,p['headers_in_memory'].values())
code=1
encoder=None
result=None
try:
 progress=observation.progress
 encoder=sys.modules['single_xz_original_wire_stream'].SingleXZWriter(sys.stdout.buffer)
 result=engine.read_original_http_archive_batch_to_wire(p['url'],p['headers_in_memory'],p['inventory'],c['sequences'],encoder,progress)
 progress({'phase':'single_XZ_finalized','proof':encoder.proof()})
 for name,entry in p['sources'].items():
  assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==entry['sha256']
 code=0
except BaseException as e:
 observation.capture_primary(e)
 observation.progress({'phase':'failure_preserved','error_type':type(e).__name__,'automatic_retry':False})
finally:
 terminal=observation.terminal(code,encoder,result)
 with (root/'source-terminal.json').open('x') as f:
  json.dump(terminal,f,indent=2);f.write('\\n');f.flush();os.fsync(f.fileno())
raise SystemExit(code)
'''
    compile(candidate,'prepared_remote_terminal_candidate.py','exec')
    oldtree=ast.parse(original);newtree=ast.parse(candidate)
    oldpre=oldtree.body[:next(i for i,n in enumerate(oldtree.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='code' for t in n.targets))]
    newpre=newtree.body[:len(oldpre)]
    assert ast.dump(ast.Module(body=oldpre,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=newpre,type_ignores=[]),include_attributes=False)
    oldtry=next(n for n in oldtree.body if isinstance(n,ast.Try))
    newtry=next(n for n in newtree.body if isinstance(n,ast.Try))
    # Progress callback definition is replaced; encoder, transfer invocation,
    # finalization proof, all source SHA checks and success marker are unchanged.
    assert ast.dump(ast.Module(body=oldtry.body[1:],type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=newtry.body[1:],type_ignores=[]),include_attributes=False)
    target=P/'prepared_remote_terminal_candidate.py';target.write_text(candidate)
    frozen=ORIGINAL.parent.parent
    names=['original_source_member_wire','stream_original_archive_selected_sequence_wire','original_source_batch_member_wire','stream_original_archive_selected_batch_wire','single_xz_original_wire_stream']
    pins={name+'.py':sha(frozen/(name+'.py')) for name in names}
    proof=dict(kind='rank7_failure_observability_wrapper_only_candidate_v1',original_entry_sha256=EXPECTED,
               original_REMOTE_sha256=hashlib.sha256(original.encode()).hexdigest(),candidate_REMOTE_sha256=sha(target),
               helper_sha256=sha(P/'terminal_observation.py'),all_remote_preflight_AST_unchanged=True,
               encoder_transfer_finalization_and_source_checks_AST_unchanged=True,
               five_transport_modules_unchanged=pins,remote_executed=False,retry_authorized=False,
               original_failure_root_cause_fixed=False,root_cause_still_unknown=True,
               launchable_replacement=False,
               remaining_before_execution=['fresh attempt root and exact one-shot authorization must be prepared separately',
                 'root source exception remains unknown; do not represent observability as transmission repair'])
    with (P/'candidate-source-proof.json').open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
