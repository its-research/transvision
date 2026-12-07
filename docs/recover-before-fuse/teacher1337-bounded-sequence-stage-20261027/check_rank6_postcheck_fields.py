from pathlib import Path
import copy,hashlib,importlib.util,json
P=Path(__file__).resolve().parent;f=P/'postcheck_original_rank6_completed.py';spec=importlib.util.spec_from_file_location('rank6_source_postcheck_test',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
O=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-sequence0079-original-numeric-terminal-readback-20261028T0252');r=json.loads((O/'output/verification/sequence-numeric-result.json').read_bytes());s=json.loads((O/'sequence0079-original-storage.json').read_bytes());m.numeric_fields('0079',r,s);passed=['real completed0079 metadata matches original six-oracle postconditions']
def reject(label,mutate):
 x=copy.deepcopy(r);mutate(x)
 try:m.numeric_fields('0079',x,s)
 except AssertionError:passed.append(label);return
 raise AssertionError('must reject '+label)
reject('wrong seed rejected',lambda x:x.update(seed=3407))
reject('incomplete event count rejected',lambda x:x['numeric']['targets'].update(events=98))
reject('wrong checkpoint rejected',lambda x:x['numeric']['runtime_raw_cache203_context'].update(checkpoint_sha256='0'*64))
reject('loosened semantic tolerance rejected',lambda x:x['numeric']['fresh_state'].update(atol=1e-4))
reject('capacity undecided treated optimal rejected',lambda x:x['numeric']['action'].update(capacity_undecided_counted_as_optimal=True))
reject('missing original target reconstruction rejected',lambda x:x['numeric']['targets'].update(all_18_features_and_signed_targets_independently_recomputed=False))
reject('raw original SHA impersonating compact SHA rejected',lambda x:x.update(compact_database_sha256=x['original_database_sha256']))
proof={'entry_SHA':hashlib.sha256(f.read_bytes()).hexdigest(),'checks_passed':len(passed),'checks':passed,'numeric_oracles_reexecuted':False,'full_source_postcheck_or_full46_accepted':False};out=P/'rank6-generic-postcheck-field-checks-20261028.json';assert not out.exists();out.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
