"""Stage the frozen scorer and revised CI for native identity comparisons."""
import hashlib
import io
import json
import subprocess
import tarfile

from audit_native_baseline_inputs import REPO, ROOT, COMPOSITION, original_path
from collect_native_clearml import OUT
from dispatch_native_geometry import package as nominal_package
from prepare_native_rbf_ablation_inputs import AUDIT as ABLATION_AUDIT
from read_native_metric_receipt import digest

MODEL = 'transvision/models/event_track_v2x/'
FILES = ('learned_identity.py', 'forest_potentials.py', 'forest_row_context.py',
         'forest_training.py', 'forest_tracking.py', 'prediction_features.py', 'tracking_v2.py')


def package():
    audit = ROOT/'native-identity-baseline-input-readback.json'
    proof = json.loads(audit.read_bytes())
    assert digest(COMPOSITION) == proof['composition_sha256']
    manifest = ROOT/'native-baseline-input-audit.json'
    assert digest(manifest) == proof['audit_sha256']
    assert digest(ROOT/'identity-frozen-load-readback.json') == proof['checkpoint_load_readback_sha256']

    sources = {}
    for seed in (1337, 2027, 3407):
        row = next(row for row in json.loads(COMPOSITION.read_bytes())['runs']
                   if row['split'] == 'official_test' and row['seed'] == seed)
        checkpoint = json.loads(original_path(row['checkpoint']).read_bytes())
        pins = {MODEL + name: checkpoint['source_sha256'][MODEL + name] for name in FILES}
        if sources:
            assert sources == pins
        sources = pins

    runner = ROOT/'run_native_identity_baseline.py'
    reference = REPO/(MODEL + 'tracking_v2.py')
    nominal = nominal_package()
    ablation = ROOT/ABLATION_AUDIT
    assert json.loads(ablation.read_bytes())['identity_input_readback_sha256'] == digest(audit)
    sha = '-'.join(digest(path)[:12] for path in (audit, runner, reference, nominal, ablation))
    output = OUT/f'native-identity-inputs-{sha}.tar.gz'
    if output.exists():
        return output
    pending = output.with_suffix('.partial')
    with tarfile.open(pending, 'w:gz', compresslevel=2) as tar:
        tar.add(audit, arcname=audit.name)
        tar.add(ablation, arcname=ablation.name)
        tar.add(runner, arcname=runner.name)
        tar.add(reference, arcname='v2v-ci-source.py')
        for path, expected in sorted(sources.items()):
            raw = subprocess.check_output(
                ['git', 'show', f"{proof['frozen_git_revision']}:{path}"], cwd=REPO)
            assert hashlib.sha256(raw).hexdigest() == expected
            member = tarfile.TarInfo(path)
            member.size = len(raw)
            tar.addfile(member, io.BytesIO(raw))
        with tarfile.open(nominal, 'r:gz') as extra:
            for member in extra:
                if member.name.startswith(('nominal-admission-', 'nominal-assets/')):
                    with extra.extractfile(member) as content:
                        tar.addfile(member, content)
    pending.replace(output)
    return output


if __name__ == '__main__':
    path = package()
    print(path)
    print(digest(path))
