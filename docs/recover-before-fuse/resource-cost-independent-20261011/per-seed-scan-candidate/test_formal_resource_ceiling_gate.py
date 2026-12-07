import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('scan_ceiling_gate',Path(__file__).with_name('scan_paper_resources_world_BEV.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
@pytest.mark.parametrize('constraints',[{}, {'peak_rss_bytes':1}, {'p95_seconds':1}, {'state_file_bytes':1}])
def test_missing_formal_ceiling_rejected_before_assets_or_output(tmp_path,constraints):
    out=tmp_path/'not-created'
    with pytest.raises(ValueError,match='predeclared peak_rss_bytes and p95_seconds'):
        m.plan_scan({'fixture':False,'constraints':constraints},out)
    assert not out.exists()
@pytest.mark.parametrize('spec',[{'fixture':True,'constraints':{}},{'fixture':False,'measurement_only':True,'constraints':{}},{'fixture':False,'constraints':{'peak_rss_bytes':1,'p95_seconds':1}}])
def test_scoped_modes_pass_presence_gate(spec):
    m.require_formal_resource_ceilings(spec)
