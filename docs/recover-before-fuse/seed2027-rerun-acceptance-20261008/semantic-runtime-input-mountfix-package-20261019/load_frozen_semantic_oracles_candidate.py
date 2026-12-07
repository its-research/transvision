"""Load the unchanged original oracle namespace in a fresh interpreter only."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path('/Volumes/Data/test/recover-before-fuse/source-freezes')
DRIVER = ROOT / 'rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004'
FREEZE_SHA = 'f36f644f5f18fad3e5ab489edbc949e93bcab4efce22749dcb90211c8c8b27f7'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load():
    assert not any(n in sys.modules for n in ('oracle', 'causal', 'final_cache203', 'rbf_final_refit_forest_binding'))
    assert sha(DRIVER / 'source-freeze.json') == FREEZE_SHA
    freeze = json.loads((DRIVER / 'source-freeze.json').read_bytes())
    for name, digest in freeze['sources'].items():
        assert sha(DRIVER / name) == digest
    for item in freeze['unchanged_independent_sources']:
        assert sha(Path(item['path'])) == item['sha256']
    tree = ROOT / 'rbf-independent-identity-forest-audit-v1-20261001/oracle.py'
    assert sha(tree) == '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'

    def module(name, path):
        assert name not in sys.modules
        spec = importlib.util.spec_from_file_location(name, path)
        value = importlib.util.module_from_spec(spec)
        sys.modules[name] = value
        spec.loader.exec_module(value)
        return value

    sys.path.insert(0, str(DRIVER))
    structure = module('oracle', ROOT / 'rbf-independent-exclusive-forest-structure-recovery-v1-20261002/oracle.py')
    causal = module('causal', ROOT / 'rbf-independent-exclusive-forest-structure-recovery-v1-20261002/causal.py')
    fresh = module('rbf_frozen_fresh_semantic', ROOT / 'rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py')
    action = module('rbf_frozen_action_semantic', DRIVER / 'decoder_capacity.py')
    cache = module('final_cache203', DRIVER / 'final_cache203.py')
    for obj in (structure, fresh, action, cache):
        assert obj.ATOL == obj.RTOL == 1e-8
    return cache.CacheAdmission, dict(runtime_raw_cache203_context=cache.verify_database,
        structure=structure.audit_database, causal=causal.verify_database,
        fresh_state=fresh.verify_database, conditional_action_search=action.verify_database)
