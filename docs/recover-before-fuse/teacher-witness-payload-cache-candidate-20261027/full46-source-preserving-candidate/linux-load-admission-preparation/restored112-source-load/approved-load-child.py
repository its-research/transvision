from pathlib import Path
import sys,json,importlib.util
stage,root,expectation=map(str,sys.argv[1:]);sys.path.insert(0,stage)
import run_mixed_teacher_numeric as d
root=Path(root);e=d.load_entry(root,expectation);trajectory,binder=e.load_oracles()
assert callable(trajectory.verify_database) and callable(trajectory.numeric.verify_database) and callable(binder)
f=root/'portable_sequence_factors_candidate.py';assert d.sha(f)==e.FACTOR_ENTRY_SHA
spec=importlib.util.spec_from_file_location('load_only_factors',f);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
assert callable(module.verify_sequence)
print(json.dumps({'actual_entry_SHA256':d.sha(root/'verify_portable_sequence_targets_candidate.py'),'actual_reader_SHA256':d.sha(root/'independent-storage-v2/compact_teacher_live_reader.py'),'source_expectation_SHA256':expectation,'target_trajectory_factor_modules_loaded':True,'numerical_function_called':False,'database_opened':False}))
