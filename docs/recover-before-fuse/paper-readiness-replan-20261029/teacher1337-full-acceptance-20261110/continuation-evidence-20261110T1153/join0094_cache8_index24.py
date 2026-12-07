
from pathlib import Path
import sys,json,hashlib,copy,argparse
assert sys.platform=="linux" and not sys.flags.optimize
ap=argparse.ArgumentParser()
for key in ("source7","collection","external","client"): ap.add_argument("--"+key+"-SHA256",required=True)
args=ap.parse_args()
assert all(len(v)==64 and all(c in "0123456789abcdef" for c in v) for v in vars(args).values())
P=Path("/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029")
sys.path.insert(0,str(P))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(P/"join_collected_teacher1337_receipt.py")=="1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3"
assert sha(P/"audit_collected_teacher1337_receipt.py")=="abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f"
import join_collected_teacher1337_receipt as original

import importlib.util
transport_adapter_path=Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110/local_collection_transport_adapter_0094.py')
assert sha(transport_adapter_path)=='b1410a93e15c84dc8fc5af2c96d246f9afaad5d5e5f0f633bb6d54f6de4d7bfe'
spec=importlib.util.spec_from_file_location('explicit_local_transport_adapter',transport_adapter_path);transport_adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport_adapter)
transport_adapter_proof=transport_adapter.install(original.audit,P/'audit_collected_teacher1337_receipt.py')
PREP=Path("/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106")
OUT=P/"0094-index-join-on112-20261110"
source=Path('/home/lbin/rbf0094-cache8-collection-20261110/source7-once/complete-source-seven.json')
proof=Path('/home/lbin/rbf0094-cache8-collection-20261110/final-collection-on112-once/first0094-complete-source-target-factor-readback.json')
assert sha(source)==args.source7_SHA256
assert sha(proof)==args.collection_SHA256
s=json.loads(source.read_bytes());p=json.loads(proof.read_bytes());pre=json.loads((PREP/"source_preparation.json").read_bytes())
assert s["all7_full_source_SHA_passed_on112"] is True and s["sequence"]=="0094"
assert s["source_preparation_SHA"]==sha(PREP/"source_preparation.json")=="6e15c3d63328f11fe60e92c6d90e1befb5b3c05f998d6b877e3f6e8d852802e2"
assert s["Mac_computation"] is False and s["remote_payload_saved"] is False
assert s["successful_numeric_container_id"]=="83e0342296fe30d6adb1977d48bb4b2a51fa4d0269a6271c6d79833665fb4c66"
expected={r["path"]:(r["bytes"],r["sha256"]) for r in pre["original_files"]}
observed={r["path"]:(r["bytes"],r["sha256"]) for r in s["files"]}
assert len(expected)==len(observed)==7 and expected==observed
VERIFIER=Path('/home/lbin/rbf0094-cache8-collection-20261110/verify_source7.py')
assert sha(VERIFIER)=="34374a904372a85c5cfb149a6e585f7c657c7e2b71a489b8cdc5bc8559511b75"
assert s["exact_EOF"] is True
assert p["source_stream_proof_SHA"] == sha(source)
client = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110/source-client-closure.json')
assert sha(client) == args.client_SHA256
closure = json.loads(client.read_bytes())
assert type(closure['actual_client_exit_code']) is int and closure['actual_client_exit_code'] == 0
assert closure['source_before_metadata'] == closure['source_after_metadata']
assert closure['source_metadata_stable'] is True and closure['original_client_session_id'] == 23985
assert closure['source7_proof_SHA256'] == sha(source)
assert closure['source_before_metadata'] and len(closure['source_before_metadata']) == 7
assert closure['Mac_SHA_or_numeric_computation'] is False
assert "assert stream.read(1) == b" in VERIFIER.read_text()
external=Path('/home/lbin/rbf0094-cache8-collection-20261110/external-preservation-once/saved-external-full-SHA-proof.json')
assert sha(external)==args.external_SHA256
assert json.loads(external.read_bytes())["external_saved_archive_and_all_members_full_SHA_passed_on112"] is True
PRIOR=P/"0040-index-join-on112-20261106/original1337-twentythree-targets-twentythree-factors-current-source-join-20261106.json"
PRIOR_SHA="7f4c2aa0f6c9833c76a5922b7a9d0c581102b6fc86a50031a3a092b4ec8d7eb7"
prior=original.checked_prior(PRIOR,PRIOR_SHA)
assert prior["full_scoped_qualified_sequences"]==23
canonical=copy.deepcopy(p);canonical["target_report"]=str(OUT/"readback/output/verification/sequence-numeric-result.json")
canonical["path_mapping_only_original_collection"]=dict(path=str(proof),sha256=sha(proof))
canonical["explicit_original7_full_SHA_EOF_proof"]=dict(path=str(source),sha256=sha(source))
restored=copy.deepcopy(canonical);restored["target_report"]=p["target_report"]
del restored["path_mapping_only_original_collection"];del restored["explicit_original7_full_SHA_EOF_proof"]
assert restored==p
with (OUT/"formal-index-join-once.json").open("x") as f:json.dump(dict(source7_SHA256=sha(source),collection_SHA256=sha(proof),external_preservation_SHA256=sha(external),automatic_retry=False),f)
receipt=OUT/"source-bound-path-mapped-collection-receipt.json"
with receipt.open("x") as f:json.dump(canonical,f,indent=2)
audit=original.audit.audit(receipt)
with (OUT/"original-collection-metadata-audit.json").open("x") as f:json.dump(audit,f,indent=2)
result=original.joined_index(prior,receipt)
row=next(r for r in result["rows"] if r["sequence"]=="0094")
row["explicit_original7_full_SHA_EOF_proof"]=canonical["explicit_original7_full_SHA_EOF_proof"]
row["original_collection_receipt"]=canonical["path_mapping_only_original_collection"]
result.update(supersedes_current_index=str(PRIOR),supersedes_current_index_SHA=PRIOR_SHA,original_checked_prior_unmodified=True,original_joined_index_unmodified=True,original_audit_unmodified=False,original_audit_body_unmodified=True,explicit_local_transport_adapter=transport_adapter_proof,only_new_receipt_target_path_mapped=True)
assert result["full_scoped_qualified_sequences"]==24
assert result["full_scoped_qualified_events"]==3425
assert result["factor_qualified_rows"]==89628
assert prior["full_scoped_qualified_labels"]==2467556
assert result["full_scoped_qualified_labels"]==2467556+p["teacher_model_improvement_labels"]
before={r["sequence"]:r for r in prior["rows"]}
for r in result["rows"]:
 if r["sequence"]!="0094":assert r==before[r["sequence"]]
assert result["full46_accepted"] is False and result["priority_training_admitted"] is False and result["full_A_K_complete"] is False
file=OUT/"original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261110.json"
with file.open("x") as f:json.dump(result,f,indent=2)
print(json.dumps(dict(index=str(file),sha256=sha(file),sequences=24,events=3425,labels=result["full_scoped_qualified_labels"],factors=89628,original_audit_and_join_unmodified=True,full46_accepted=False)))
