"""Isolated frozen-source configuration check; no training or remote changes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path('/private/tmp/rbf-3090-native-input-route-readback/63990396cc3de73bf743708412cab1f36d577b992c7262d7bacc0a3bf14558a7.partial')
FROZEN = Path('/Volumes/Data/test/recover-before-fuse/source-freezes/v2v4real-three-seed-native-identity-rows-20261006T161442413941Z')


def main():
    assert not (ROOT/'dependency-diagnosis.json').exists()
    with tempfile.TemporaryDirectory(prefix='rbf-native-dependency-check-') as temp:
        root = Path(temp)
        with tarfile.open(ARCHIVE) as tar:
            plan = json.load(tar.extractfile('bundle-plan.json'))
            manifest = json.load(tar.extractfile('rows/manifest.json'))
            for name, expected in plan['semantic']['source_sha256'].items():
                raw = tar.extractfile('source/'+name).read()
                assert hashlib.sha256(raw).hexdigest() == expected
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        code = "import sys,json;sys.path.insert(0,sys.argv[1]);from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig;from transvision.models.event_track_v2x.forest_training_data import row_protocol;print(json.dumps(row_protocol(PaperForestTrackingConfig()),sort_keys=True))"
        def run():
            result = subprocess.run([sys.executable, '-I', '-c', code, str(root)], capture_output=True, text=True, timeout=30)
            return dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        before = run()
        assert before['returncode'] != 0 and "No module named 'transvision.models.event_track_v2x.paper_protocol'" in before['stderr'], before
        added = {}
        for name in ('paper_protocol.py', 'paper_evaluation_policy.py'):
            relative = Path('transvision/models/event_track_v2x')/name
            frozen = FROZEN/relative
            raw = frozen.read_bytes()
            assert raw == (Path('/Users/lbin/transvision')/relative).read_bytes()
            destination = ROOT/'source'/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            assert not destination.exists()
            destination.write_bytes(raw)
            (root/relative).write_bytes(raw)
            added[str(relative)] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), frozen_source=str(frozen))
        after = run()
        assert after['returncode'] == 0, after
        assert json.loads(after['stdout']) == manifest['row_protocol']
        for name, expected in plan['semantic']['source_sha256'].items():
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected
        result = dict(kind='native_training_config_lazy_import_failure_and_dependency_candidate',
                      negative_control=before, corrected_isolated_configuration=after,
                      original_27_sources_unchanged=True, added_dependencies=added,
                      row_protocol_matches_original_manifest=True,
                      GPU_training_executed=False, new_cloud_package_submitted=False,
                      retry_submitted=False, scientific_acceptance=False)
        (ROOT/'dependency-diagnosis.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result))


if __name__ == '__main__':
    main()
