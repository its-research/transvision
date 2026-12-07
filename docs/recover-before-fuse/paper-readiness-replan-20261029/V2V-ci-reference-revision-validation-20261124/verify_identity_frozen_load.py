"""Read back three identity checkpoints and exercise their original strict loader."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from audit_native_baseline_inputs import COMPOSITION, REPO, ROOT, original_path
from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import download_verified
from read_native_metric_receipt import digest

LOAD = """
import json,sys
from pathlib import Path
import torch
from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint

root,pin,config=sys.argv[1:]
torch.set_num_threads(1)
scorer,manifest=load_identity_checkpoint(root,pin,config=PaperForestTrackingConfig(**json.loads(config)))
assert not scorer.model.training and all(not p.requires_grad for p in scorer.model.parameters())
assert all(p.device.type=='cpu' and torch.isfinite(p).all() for p in scorer.model.parameters())
print(json.dumps(dict(seed=manifest['seed'],model_sha256=scorer.model_sha256,
                      scorer_signature=scorer.signature,tensor_parameters=sum(p.numel() for p in scorer.model.parameters()),
                      torch=torch.__version__)))
"""


def verify(row, reference, workspace, source, environment):
    seed = row['seed']
    target = workspace/f'model-{seed}'
    target.mkdir()
    client = CoverageReader()
    task = client._api('tasks.get_by_id',{'task':reference['task']})['task']
    assert task['status']=='completed'
    archive_asset = metadata_for(task,'identity-training')
    original = OUT.parent/'remaining-seed-scorer-weight-readback-20261021'/f'seed{seed}'/'identity-training.tar.gz'
    if original.is_file() and digest(original)==archive_asset['hash'] and original.stat().st_size==archive_asset['content_size']:
        archive = original
    else:
        archive = target/'training.tar.gz'
        download_verified(client,archive_asset,archive)
    checkpoint = target/'checkpoint.json'
    weights = target/'weights.pt'
    with tarfile.open(archive) as tar:
        for path in (checkpoint,weights):
            with tar.extractfile('training/final/'+path.name) as stream:
                path.write_bytes(stream.read())
    recorded = json.loads(checkpoint.read_bytes())
    assert digest(checkpoint)==reference['manifest_sha256']==metadata_for(task,'checkpoint')['hash']
    assert recorded['weights']['path']==weights.name and digest(weights)==recorded['weights']['sha256']
    configuration = json.loads(original_path(row['configuration']).read_bytes())['state']
    result = subprocess.check_output([sys.executable,'-c',LOAD,str(target),reference['manifest_sha256'],
                                      json.dumps(configuration)],cwd=source,env=environment,text=True)
    verified = json.loads(result)
    assert verified['seed']==seed and verified['model_sha256']==recorded['model_sha256']
    verified.update(checkpoint_sha256=digest(checkpoint),weights_sha256=digest(weights),task=task['id'],
                    training_archive_sha256=archive_asset['hash'],paper_eligible=recorded['paper_eligible'])
    print('IDENTITY_STRICT_FROZEN_LOAD',seed,verified['tensor_parameters'],flush=True)
    return verified


def main():
    import torch

    proof = json.loads((ROOT/'native-baseline-input-audit.json').read_bytes())
    revision = proof['frozen_git_revision']
    configs = {}
    for row in json.loads(COMPOSITION.read_bytes())['runs']:
        if row['split']=='official_test':
            configs.setdefault(row['seed'],row)
    assert set(configs)=={1337,2027,3407}
    with TemporaryDirectory(dir=OUT,prefix='identity-frozen-proof-') as scratch:
        workspace = Path(scratch)
        source = workspace/'source'
        source.mkdir()
        payload = workspace/'frozen.tar'
        with payload.open('wb') as stream:
            subprocess.run(['git','archive',revision,'transvision'],cwd=REPO,stdout=stream,check=True)
        with tarfile.open(payload) as tar:
            tar.extractall(source,filter='data')
        torch_site = Path(torch.__file__).resolve().parents[1]
        environment = dict(os.environ,PYTHONPATH=os.pathsep.join((str(source),str(torch_site))))
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(verify,row,proof['identity_checkpoints'][str(seed)],workspace,source,environment)
                       for seed,row in configs.items()]
            loaded = [future.result() for future in futures]
    output = ROOT/'identity-frozen-load-readback.json'
    output.write_text(json.dumps(dict(frozen_git_revision=revision,readback=loaded,
                                      scope='strict CPU checkpoint load; native forward and full replay pending'),indent=2)+'\n')
    print(output,flush=True)


if __name__=='__main__':
    main()
