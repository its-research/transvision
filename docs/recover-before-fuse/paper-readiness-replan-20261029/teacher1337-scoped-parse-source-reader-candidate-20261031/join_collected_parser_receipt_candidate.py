"""Unexecuted0010 parser-receipt index join candidate. Original scope/counters retained."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys,types
P=Path(__file__).resolve().parent.parent;HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));import audit_collected_parser_receipt_candidate as audited
assert hashlib.sha256((P/'join_collected_teacher1337_receipt.py').read_bytes()).hexdigest()=='1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
sys.path.insert(0,str(P));spec=importlib.util.spec_from_file_location('original_teacher1337_index_join',P/'join_collected_teacher1337_receipt.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
namespace=dict(original.joined_index.__globals__);namespace['audit']=audited
joined_index=types.FunctionType(original.joined_index.__code__,namespace,'joined_index',original.joined_index.__defaults__,original.joined_index.__closure__)
assert joined_index.__code__ is original.joined_index.__code__

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--prior-sha256',required=True);ap.add_argument('--receipt',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 prior=original.checked_prior(a.prior,a.prior_sha256)
 result=joined_index(prior,a.receipt)
 receipt=audited.load(a.receipt);row=next(r for r in result['rows'] if r['sequence']==receipt['sequence']);row['verification_runtime_protocol']='source_bound_per_tree_jumps_parse_once_v1'
 result.update(supersedes_current_index=str(a.prior.absolute()),supersedes_current_index_SHA=a.prior_sha256,join_entry=audited.ref(Path(__file__)),unchanged_original_index_joiner=audited.ref(P/'join_collected_teacher1337_receipt.py'),source_protocol_auditor=audited.ref(HERE/'audit_collected_parser_receipt_candidate.py'))
 out=audited.safe(a.output)
 with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(dict(output=str(out),sha256=audited.sha(out),complete_sequences=result['full_scoped_qualified_sequences'],full46_accepted=False)))
if __name__=='__main__':main()
