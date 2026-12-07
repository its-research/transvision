"""Audit exact official-test inputs for geometric and identity-head baselines."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from collect_native_clearml import CoverageReader, metadata_for
from read_native_metric_receipt import digest

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
COMPOSITION = (REPO/'docs/recover-before-fuse/v2v-full-replay-inputs-20261011/'
               'bound-run-composition-20261021/composed-runs.json')


def original_path(record):
    path = Path(record['path'])
    old = Path('/Users/lbin/transvision')
    if path.is_relative_to(old):
        path = REPO/path.relative_to(old)
    if digest(path) != record['sha256']:
        raise ValueError(f'frozen asset identity differs: {path}')
    return path


def index_cache(path, pin, split='official_test'):
    manifest = json.loads(path.read_bytes())
    assert manifest['dataset'] == 'v2v4real' and manifest['split'] == split
    assert manifest['fixture'] is False and manifest['gt_in_cache'] is False
    assert manifest['producer']['evaluation_class'] == 'vehicle'
    index = {}
    for record in manifest['frames']:
        meta = path.parent/record['metadata']['path']
        assert digest(meta) == record['metadata']['sha256']
        raw = meta.read_bytes()
        m = json.loads(raw)
        key = (m['sequence_id'],m['side'],m['frame_id'])
        assert key not in index and m['dataset_split'] == split
        index[key] = (json.dumps(record).encode(),raw)
    return SimpleNamespace(index=index,manifest_json=path.read_bytes(),manifest_sha256=pin)


def main():
    from transvision.models.event_track_v2x.forest_training_checkpoint import SCORING_SOURCES
    from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
    from transvision.models.event_track_v2x.paper_nominal_admission import validate

    rows = [row for row in json.loads(COMPOSITION.read_bytes())['runs'] if row['split']=='official_test']
    assert len(rows)==9
    c = CoverageReader()
    caches, models, groups = {}, {}, []
    reference = ROOT/'project-acceptance-reference.json'
    frozen_revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    with TemporaryDirectory() as tmp:
        for row in rows:
            seed = row['seed']
            pin = row['cache_manifest']['sha256']
            if seed not in caches:
                caches[seed] = index_cache(original_path(row['cache_manifest']),pin)
                training = c._api('tasks.get_by_id',{'task':row['checkpoint_task']})['task']
                assert training['status']=='completed'
                checkpoint = json.loads(original_path(row['checkpoint']).read_bytes())
                assert checkpoint['seed']==seed and checkpoint['data_split']=='train' and checkpoint['fixture'] is False
                assert checkpoint['frozen_cache_identity']==frozen_cache_identity(caches[seed])
                mismatches = []
                frozen_matches = []
                for name in SCORING_SOURCES:
                    source = 'transvision/models/event_track_v2x/'+name
                    expected = checkpoint['source_sha256'][source]
                    if expected != digest(REPO/source):
                        mismatches.append(name)
                    original = subprocess.check_output(['git','show',f'{frozen_revision}:{source}'],cwd=REPO)
                    if expected == hashlib.sha256(original).hexdigest():
                        frozen_matches.append(name)
                asset = metadata_for(training,'checkpoint')
                assert asset['hash']==row['checkpoint']['sha256']
                models[seed] = dict(task=training['id'],clearml_checkpoint_sha256=asset['hash'],
                                    manifest_sha256=row['checkpoint']['sha256'],frozen_cache_identity_matched=True,
                                    source_mismatches=mismatches,frozen_git_source_matches=frozen_matches,
                                    paper_eligible=checkpoint['paper_eligible'])
            assert caches[seed].manifest_sha256==pin
            source_config = json.loads(original_path(row['configuration']).read_bytes())
            assert source_config['method']=='rbf' and source_config['state']['ci_weight']==.5
            configuration = dict(source_config,method='geometry')
            admission = json.loads(original_path(row['nominal_admission']).read_bytes())
            for item in admission.values():
                item['path'] = str(original_path(item))
            admitted = Path(tmp)/f'{seed}-admission.json'
            admitted.write_text(json.dumps(admission,sort_keys=True))
            events = [json.loads(line) for line in original_path(row['schedule']).open()]
            assert len(events)==1993 and len({e['sequence_id'] for e in events})==9
            binding = validate(caches[seed],events,configuration,admitted,digest(admitted))
            assert binding['schedule']==row['nominal_binding']['schedule']
            groups.append(dict(seed=seed,delay_us=binding['schedule']['remote_delay_us'],
                               events=len(events),cache_manifest_sha256=pin,
                               schedule_sha256=row['schedule']['sha256'],
                               original_configuration_sha256=row['configuration']['sha256'],
                               original_nominal_admission_sha256=row['nominal_admission']['sha256'],
                               relocated_nominal_binding=binding,geometry_configuration=configuration))
    assert {(r['seed'],r['delay_us']) for r in groups}=={(s,d) for s in (1337,2027,3407) for d in (0,100000,200000)}
    path = ROOT/'native-baseline-input-audit.json'
    path.write_text(json.dumps(dict(composition_sha256=digest(COMPOSITION),reference_sha256=digest(reference),
                                   frozen_git_revision=frozen_revision,
                                   groups=groups,identity_checkpoints=models),indent=2)+'\n')
    print(path,flush=True)


if __name__=='__main__':
    main()
