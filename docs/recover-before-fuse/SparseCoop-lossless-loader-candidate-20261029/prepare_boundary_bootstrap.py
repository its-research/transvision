"""Local-only source-bound assembly. No publication or task mutation."""
from pathlib import Path
import ast
import datetime
import hashlib
import io
import json
import tarfile

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/ubuntu26-2-eight-card')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


FETCH = '''
# Package publication and this CPU boundary run require explicit scoped authority.
if sys.flags.optimize:
 raise RuntimeError('enabled assertions required before any remote task work')
BOUNDARY_ASSET = ASSET_LITERAL

def load_boundary_candidate(task, out):
 from urllib.parse import urlsplit
 params=task.get_parameters()
 publication_id=params.get('General/boundary_publication_task')
 assert publication_id and params.get('General/boundary_once_authorized')=='yes'
 publisher=Task.get_task(task_id=publication_id);publisher.reload();assert str(publisher.status)=='completed'
 a=publisher.artifacts[BOUNDARY_ASSET['name']]
 assert a.size==BOUNDARY_ASSET['bytes'] and a.hash==BOUNDARY_ASSET['sha256']
 u=urlsplit(a.url);assert u.scheme=='http' and u.hostname=='10.100.34.118' and u.port==8081
 path=out/'frozen-pipeline-boundary-candidate.tar';h=hashlib.sha256();size=0
 with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as response:
  response.raise_for_status();response.raw.decode_content=False
  with path.open('xb') as f:
   for block in iter(lambda:response.raw.read(1024**2),b''):
    size+=len(block);h.update(block);f.write(block)
 assert size==BOUNDARY_ASSET['bytes'] and h.hexdigest()==BOUNDARY_ASSET['sha256']
 folder=out/'boundary-candidate';folder.mkdir();seen=set()
 with tarfile.open(path) as archive:
  for m in archive:
   assert m.isfile() and m.name in BOUNDARY_ASSET['members'] and m.name not in seen
   raw=archive.extractfile(m).read();spec=BOUNDARY_ASSET['members'][m.name]
   assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
   with (folder/m.name).open('xb') as f:f.write(raw)
   assert sha(folder/m.name)==spec['sha256'];seen.add(m.name)
 assert seen==set(BOUNDARY_ASSET['members'])
 return folder
'''


def main():
    controls = json.loads((HERE / 'pipeline-boundary-software-controls.json').read_text())
    assert controls['software_controls_passed'] == 22
    assert sha(HERE / 'compare_frozen_pipeline_boundary.py') == controls['entry_sha256']
    files = {'lossless_image_loader.py': HERE / 'lossless_image_loader.py',
             'compare_frozen_pipeline_boundary.py': HERE / 'compare_frozen_pipeline_boundary.py',
             'execution-plan.json': ORIGINAL / 'execution-plan.json'}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.USTAR_FORMAT) as archive:
        for name, path in files.items():
            raw = path.read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(raw), 0o644, 0
            archive.addfile(info, io.BytesIO(raw))
    package = HERE / 'frozen-pipeline-boundary-candidate.tar'
    if package.exists():
        assert package.read_bytes() == buf.getvalue(), 'preserve existing package, never replace silently'
    else:
        package.write_bytes(buf.getvalue())
    members = {n: {'bytes': p.stat().st_size, 'sha256': sha(p)} for n, p in files.items()}
    with tarfile.open(package) as archive:
        seen = set()
        for member in archive:
            assert member.isfile() and member.name in members and member.name not in seen
            raw = archive.extractfile(member).read()
            spec = members[member.name]
            assert len(raw) == spec['bytes'] and hashlib.sha256(raw).hexdigest() == spec['sha256']
            seen.add(member.name)
        assert seen == set(members)
    asset = {'name': 'frozen-pipeline-boundary-candidate', 'bytes': package.stat().st_size,
             'sha256': sha(package), 'members': members}
    original = ORIGINAL / 'memory-diagnostic-candidate/diagnostic-bootstrap.py'
    source = original.read_text()
    source = source.replace('def main():', FETCH.replace('ASSET_LITERAL', repr(asset)) + '\ndef main():', 1)
    needle = "  assert not Path('/opt/cooptrack').exists() and not Path('/work/native-py38-venv').exists()"
    assert source.count(needle) == 1
    source = source.replace(needle, "  candidate=load_boundary_candidate(t,out)\n" + needle, 1)
    start = source.index("  for side in ['vehicle-side','infrastructure-side']:")
    end = source.index(' except BaseException as e:', start)
    block = '''  boundary=out/'boundary-output'
  command([py,str(candidate/'compare_frozen_pipeline_boundary.py'),'--plan',str(candidate/'execution-plan.json'),'--manifest',str(out/'native-model-inputs-20261024-manifest.json'),'--work-root',str(w),'--dataset-root',str(root),'--output',str(boundary)],env=env,cwd=root,timeout=1800)
  result=json.loads((boundary/'boundary-result.json').read_bytes())
  assert result['passed'] and result['batches']==64 and result['samples']==384
  assert not result['native_eight_rank_qualified'] and not result['model_step_run'] and not result['OOM_fixed']
  report.update(full_pipeline_boundary_qualified=True,boundary_report_SHA256=sha(boundary/'boundary-result.json'),boundary_package_SHA256=BOUNDARY_ASSET['sha256'],eight_card_runtime_qualified=False,native_model_execution_started=False)
'''
    source = source[:start] + block + source[end:]
    source = source.replace("report.update(error=repr(e),traceback=traceback.format_exc(),eight_card_runtime_qualified=False)",
        "report.update(error=repr(e),traceback=traceback.format_exc(),full_pipeline_boundary_qualified=False,eight_card_runtime_qualified=False)", 1)
    needle = "  reports=out/'preserved-reports';reports.mkdir()"
    assert source.count(needle) == 1
    source = source.replace(needle, needle + "\n  if (out/'boundary-output').exists():shutil.copytree(out/'boundary-output',reports/'boundary-output')", 1)
    ast.parse(source)
    assert 'torch.distributed.run' not in source
    defs = lambda text: {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    old, new = defs(original.read_text()), defs(source)
    assert all(old[n] == new[n] for n in old if n != 'main')
    target = HERE / 'boundary-only-clearml-bootstrap.py'
    with target.open('x') as f:
        f.write(source)
    proof = {'at': datetime.datetime.now().astimezone().isoformat(),
        'package': str(package), **asset, 'full_tar_and_all_member_SHA_readback_passed': True,
        'bootstrap': str(target), 'bootstrap_sha256': sha(target),
        'original_bootstrap': str(original), 'original_bootstrap_sha256': sha(original),
        'original_helpers_AST_identical': True,
        'runtime_inputs_configuration_and_resource_gates_unchanged': True,
        'original_eight_rank_model_launch_removed_for_this_preflight': True,
        'only_serial_full_pipeline_boundary_scope': True, 'native_eight_rank_qualified': False,
        'new_package_publication_authorized': False, 'published': False, 'submitted': False,
        'needs_fresh_resource_admission': True, 'original_eight_rank_once_authorization_consumed': False}
    (HERE / 'boundary-package-preparation.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps({k: v for k, v in proof.items() if k != 'members'}))


if __name__ == '__main__':
    main()
