"""Persist small synthetic fixtures before existing corruption controls mutate them."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    output=HERE/'cached-oracle-integration-fixtures-v2-20261015';output.mkdir(exist_ok=False)
    # Pure CPU fixture paths do not execute Tensor operations. Fail immediately
    # on any attempt; these controls cannot qualify Torch or GPU execution.
    torch=types.ModuleType('torch');torch.__path__=[]
    nn=types.ModuleType('torch.nn');nn.__path__=[]
    class ForbiddenExecution:
        def __new__(cls,*a,**kw):raise AssertionError('Tensor execution forbidden in software fixture')
    def forbidden(name):raise AssertionError('Tensor access forbidden: '+name)
    nn.Module=ForbiddenExecution;nn.__getattr__=forbidden
    torch.nn=nn;torch.__getattr__=forbidden
    sys.modules['torch']=torch;sys.modules['torch.nn']=nn
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/'tests/event_track_v2x'))
    import test_compact_teacher_cached_oracle_adapter_candidate as candidate
    original=candidate.original_tests;compact=original.compact;records=[]
    def capture(source,destination,expected,*args,**kwargs):
        report=compact(source,destination,expected,*args,**kwargs)
        folder=output/('case-'+str(len(records)));folder.mkdir()
        files={}
        for name,path in [('legacy.sqlite',source),('compact.sqlite',destination)]:
            target=folder/name;shutil.copyfile(path,target)
            files[name]={'path':str(target.relative_to(output)),'bytes':target.stat().st_size,'sha256':sha(target)}
        assert files['legacy.sqlite']['sha256']==expected
        assert files['compact.sqlite']['sha256']==report['output_sha256']
        records.append({'case_index':len(records),'files':files})
        return report
    suite=unittest.TestSuite([candidate.FrozenOracleControls('test_frozen_full_trajectory_oracle_legacy_vs_compacted')])
    with patch.object(original,'compact',capture):
        result=unittest.TextTestRunner(verbosity=1).run(suite)
    assert result.wasSuccessful() and len(records)==6
    oracle_path=Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py')
    assert sha(oracle_path)=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    spec=importlib.util.spec_from_file_location('cached_fixture_frozen_trajectory',oracle_path)
    oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
    for record in records:
        source=output/record['files']['legacy.sqlite']['path']
        value=oracle.verify_database(source,record['files']['legacy.sqlite']['sha256'])
        value.pop('elapsed_seconds');value.pop('database_sha256')
        assert value['events']==4 and value['labels']>0 and value['atol']==value['rtol']==1e-8
        record['expected_numeric_result']=value
    total=sum(f['bytes'] for r in records for f in r['files'].values());assert total<=16*1024**2
    manifest={'kind':'six_preserved_synthetic_frozen_trajectory_cache_adapter_controls',
        'cases':records,'total_SQLite_bytes':total,'oracle_sha256':sha(oracle_path),
        'candidate_source_sha256':sha(ROOT/'tools/event_track_v2x/compact_teacher_cached_oracle_adapter_candidate.py'),
        'original_test_source_sha256':sha(ROOT/'tests/event_track_v2x/test_compact_teacher_oracle_adapter.py'),
        'torch_import_only_sentinels':True,'tensor_execution':False,'real_dataset':False,
        'teacher_numeric_acceptance':False,'scientific_acceptance':False}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'fixtures':str(output),'cases':6,'bytes':total,'manifest_sha256':sha(output/'manifest.json')}))


if __name__=='__main__':main()
