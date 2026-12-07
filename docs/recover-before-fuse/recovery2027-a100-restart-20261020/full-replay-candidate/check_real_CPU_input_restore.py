"""Actual input byte restore control on external disk; never numerical replay."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import time

from restore_CPU_inputs import restore,cache_rows,sidecar_rows,sha

HERE=Path(__file__).resolve().parent
EVIDENCE=Path('/Volumes/Data/test/recover-before-fuse')


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    output=args.output.absolute()
    assert output.is_relative_to(EVIDENCE) and not output.exists()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    inputs=EVIDENCE/'full46-CPU-inputs-20261021'
    preparation=json.loads((inputs/'preparation.json').read_text())
    assert sha(inputs/'input-members.json')==preparation['input_manifest_sha256']
    manifest=json.loads((inputs/'input-members.json').read_text())
    assert preparation['raw_cache_artifact']==json.loads((HERE/'full-submission.json').read_text())['plan']['cache_archive']
    output.mkdir();namespace=output/'namespace';namespace.mkdir()
    started=time.monotonic();stage='sidecars';results={}
    try:
        with (inputs/'input-sidecars.tar.gz').open('rb') as source:
            results['sidecars']=restore(source,sidecar_rows(manifest,preparation),namespace=namespace,
                archive_bytes=preparation['sidecar_archive_bytes'],archive_sha256=preparation['sidecar_archive_sha256'])
        print(json.dumps(dict(stage='sidecars',members=results['sidecars']['members'],all_bytes_verified=True)),flush=True)
        stage='raw-cache'
        cache=EVIDENCE/'artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001/seed2027/cache-v2.tar.gz'
        with cache.open('rb') as source:
            results['cache']=restore(source,cache_rows(manifest,preparation),namespace=namespace,
                archive_bytes=preparation['raw_cache_artifact']['bytes'],
                archive_sha256=preparation['raw_cache_artifact']['sha256'])
        assert sum(r['members'] for r in results.values())==len(manifest['files'])==32692
        assert sum(r['restored_bytes'] for r in results.values())==manifest['total_bytes']
        result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=2027,
                    input_manifest_sha256=preparation['input_manifest_sha256'],results=results,
                    total_files=len(manifest['files']),total_restored_bytes=manifest['total_bytes'],
                    receiver_sha256=sha(HERE/'restore_CPU_inputs.py'),elapsed_seconds=time.monotonic()-started,
                    scope='Actual original input byte restoration on macOS external disk; no model/semantic checks',
                    remote_CPU_environment_admitted=False,scientific_acceptance=False,
                    original_source_assets_preserved=True,successful_new_scratch_release=True)
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        # Original archives/inputs and durable proof stay; only this invocation's
        # fully verified scratch is released after its receipt is saved.
        shutil.rmtree(namespace)
        print(json.dumps({k:v for k,v in result.items() if k!='results'}))
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps(dict(stage=stage,error_type=type(error).__name__,
            error=str(error),completed_stages=list(results),failed_scratch_preserved=True,
            scientific_acceptance=False),indent=2)+'\n')
        raise


if __name__=='__main__':main()
