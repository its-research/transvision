"""Linux import/oracle-source qualification only; no sample DB or model use."""
from pathlib import Path
import importlib.util,json,sys,hashlib,sqlite3
P=Path('/job');R=Path('/Volumes/Data/test/recover-before-fuse')
manifest=json.loads((P/'original-oracle-container-probe-files.json').read_bytes())
assert hashlib.sha256((P/'original-oracle-container-probe-files.json').read_bytes()).hexdigest()=='b0f8a69a11f9a677f55470af50834f59dc3d0f8f632aa488893cd6d864e19a47'
for name,pin in manifest['files'].items():
 f=R/name;assert f.is_file() and f.stat().st_size==pin['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==pin['sha256']
spec=importlib.util.spec_from_file_location('raw0078_load_only_candidate',P/'run_sequence0078_original_raw_numeric.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
folder=R/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005';sys.path.insert(0,str(folder));spec=importlib.util.spec_from_file_location('load_only_original_acceptor',folder/'accept_final_refit_capacity_teacher.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);driver,refs=a.modules()
assert refs['fresh'].ATOL==refs['fresh'].RTOL==refs['cache203'].ATOL==refs['cache203'].RTOL==1e-8
assert sqlite3.connect.__module__=='_sqlite3'
assert 'compact_teacher_oracle_adapter' not in sys.modules and 'compact_teacher_reader' not in sys.modules and 'torch' not in sys.modules
import numpy
print(json.dumps({'sequence':'0078','seed':1337,'source_count':len(manifest['files']),'entry_import_passed':True,'original_six_oracle_module_loading_passed':True,'original_SQLite_binding_unmodified':True,'NumPy_version_observed':numpy.__version__,'resources':m.runtime_contract(),'actual_sample_database_mounted':False,'CacheAdmission_constructed':False,'model_forward_called':False,'numeric_oracle_called':False,'complete_source_readback_still_required':True,'full46_accepted':False}))
