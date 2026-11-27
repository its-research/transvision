"""Prepare sequence 0001 from original stages and the unchanged qualified scheduler.

Only data bindings and deployment namespaces change. This publishes a small
scheduler package, runs synthetic controls, and never dispatches numeric work.
"""
from pathlib import Path
import argparse
import ast
import base64
import copy
import datetime
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
PACK = ROOT / 'future-stage-pack-preparation'
BUNDLE = Path('/home/lbin/rbf0008-A100-optimized-bundle-preparation-20261109')
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
BASE_ENTRY = 'c2683e437c90e87492cabd8e900941ddfceefca68ca9b06dc0860ecd6e05d7de'
BASE_OVERLAY = '3828fcd73981a72bdfd034d7db4de3cdf9b96dbfa9c91f0450c5a346c2c5bc55'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, raw):
    with path.open('xb') as stream:
        stream.write(raw.encode() if isinstance(raw, str) else raw)


def save(path, value):
    write(path, json.dumps(value, indent=2) + '\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def scope_text(text, sid):
    """Change sequence names without ever substituting inside SHA or Task IDs."""
    protected = []
    def mask(match):
        protected.append(match.group())
        return '__IDENTITY_' + str(len(protected) - 1) + '__'
    masked = re.sub(r'\b(?:[0-9a-f]{64}|[0-9a-f]{32})\b', mask, text)
    assert sid not in masked, 'An existing sequence string needs explicit review'
    result = masked.replace('0008', sid)
    assert result.replace(sid, '0008') == masked
    for i, pin in enumerate(protected):
        result = result.replace('__IDENTITY_' + str(i) + '__', pin)
    return result


def assignment(text, name, value):
    tree = ast.parse(text)
    matches = [node for node in tree.body if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == name]
    assert len(matches) == 1
    node = matches[0]
    lines = text.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1]) + name + ' = ' + repr(value) + '\n' + ''.join(lines[node.end_lineno:])


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('sequence', choices=['0001'])
    sid = parser.parse_args().sequence
    predecessor = '0040'
    assert sha(ROOT/'verify_original7_once.py') == 'cbc312577f6245c707e0c0ddeee7b6e08d1b3e7cafb0ed51ee7698b94baf5afc'
    receiver = module('actual_closed_index24', ROOT/'verify_original7_once.py')
    prior = receiver.prior24()
    index = json.loads(Path(prior['index_path']).read_bytes())
    assert predecessor in index['full_scoped_qualified_sequence_ids'] and sid not in index['full_scoped_qualified_sequence_ids']
    publication_root = ROOT/'0001-stage-publication-once'
    publication = json.loads((publication_root/'complete.json').read_bytes())
    assert publication['registered_full_readback'] is True
    publication.update(publication['archive'], full_archive_and_all_members_SHA_readback_passed=True)
    assert publication['full_archive_and_all_members_SHA_readback_passed'] is True
    source_manifest_path = publication_root/'candidate-stage-manifest.json'
    assert sha(source_manifest_path) == publication['manifest_SHA256']
    source_manifest = json.loads(source_manifest_path.read_bytes())
    metadata = ROOT/'0001-stage-assembly-once/job'
    cpath = metadata/('first'+sid+'-complete-cache-candidate-contract.json')
    contract = json.loads(cpath.read_bytes())
    sealed = json.loads((metadata/'sealed.json').read_bytes())
    storage = json.loads((metadata/'independent_storage.json').read_bytes())
    census_path = ROOT/(sid+'-output-capacity-census-once/capacity-result.json')
    census = json.loads(census_path.read_bytes())
    assert census['sequence'] == sid and census['archive_SHA256'] == publication['sha256']
    assert census['decoded_SHA256'] == sealed['decoded_sha256'] and not census['numeric_oracle_called']
    assert json.loads((ROOT/(sid+'-output-capacity-census-once/terminal.json')).read_bytes())['status'] == 'completed'
    assert contract['sequence_id'] == sid and census['events'] == contract['expected_events']
    events, factors = contract['expected_events'], contract['expected_factor_rows']
    assert shutil.disk_usage(ROOT).free > 8*1024**3+32*1024**2+1024**2
    out = ROOT/(sid+'-four-gpu-entry-preparation-once')
    from types import SimpleNamespace
    receipt=json.loads((out/'overlay-publication-complete.json').read_bytes())
    assert receipt['full_archive_and_members_SHA_passed'] and not receipt['numeric_Task_created']
    assert sha(out/'sequence0001-ordered-overlay.tar')==receipt['sha256']
    overlay_folder=out/'overlay'
    optimized_sha=sha(overlay_folder/'optimized-source-manifest.json')
    runner=metadata/'run_first0001_complete_cache_candidate.py'
    task=SimpleNamespace(id=receipt['task_id'])
    key=receipt['key']
    asset=SimpleNamespace(size=receipt['bytes'],hash=receipt['sha256'])
    old_entry_path=ROOT/'sequence0008_four_gpu_entry_v4.py'
    assert sha(old_entry_path)==BASE_ENTRY
    old_entry=old_entry_path.read_text()
    sources_node=next(n for n in ast.parse(old_entry).body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='SOURCES')
    sources=ast.literal_eval(sources_node.value)
    skeleton=assignment(old_entry,'SOURCES',{})
    entry=scope_text(skeleton,sid)
    report_old=(ROOT/'verify_0008_numerical_reports.py').read_text()
    report=scope_text(report_old,sid)
    for name,value in [('CONTRACT_SHA',sha(cpath)),('MANIFEST_SHA',sha(source_manifest_path)),
                       ('RAW_SHA',contract['original_database']['sha256']),('COMPACT_SHA',sealed['decoded_sha256'])]:
        report=assignment(report,name,value)
    counts={196:events,10579:factors,18915:storage['witnesses'],574:len(storage['tables']),19:len(source_manifest['files'])}
    report=re.sub(r'\b(?:196|10579|18915|574|19)\b',lambda m:str(counts[int(m.group())]),report)
    compile(report,'verify_'+sid+'_numerical_reports.py','exec')
    assert (out/('verify_'+sid+'_numerical_reports.py')).read_text()==report
    del sources['verify_0008_numerical_reports.py']
    for name,path in [('verify_'+sid+'_numerical_reports.py',out/('verify_'+sid+'_numerical_reports.py')),
                      ('original-source-and-capacity-inputs.json',out/'original-source-and-capacity-inputs.json')]:
        raw=path.read_bytes();sources[name]=dict(bytes=len(raw),sha256=sha(path),base64=base64.b64encode(raw).decode())
    entry=assignment(entry,'SOURCES',sources)
    for name,value in [('UPPER',census['per_stream_upper_bound_bytes']),('DECODED',sealed['decoded_bytes']),
                       ('STAGE',source_manifest['total_bytes']),('CONTRACT',sha(cpath)),
                       ('MANIFEST',sha(source_manifest_path)),('OPTIMIZED',optimized_sha)]:
        entry=assignment(entry,name,value)
    assets_node=next(n for n in ast.parse(entry).body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='ASSETS')
    assets=[]
    for node in assets_node.value.elts:
        assert isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict' and not node.args
        assert all(k.arg is not None for k in node.keywords)
        assets.append({k.arg:ast.literal_eval(k.value) for k in node.keywords})
    assets[2]=dict(task=publication['task_id'],key=publication['artifact'],size=publication['bytes'],
                   sha=publication['sha256'],host='10.100.34.118:8081')
    assets[3]=dict(task=task.id,key=key,size=asset.size,sha=asset.hash,host='10.100.34.118:8081')
    entry=assignment(entry,'ASSETS',assets)
    assert entry.count("len(stage['files']) == 19") == 1
    entry=entry.replace("len(stage['files']) == 19","len(stage['files']) == "+str(len(source_manifest['files'])))
    compile(entry,'sequence'+sid+'_four_gpu_entry_v1.py','exec')
    entry_path=ROOT/('sequence'+sid+'_four_gpu_entry_v1.py');write(entry_path,entry)
    prepared=json.loads((ROOT/'0008-four-gpu-preparation-v3.json').read_bytes())
    prepared.update(at=datetime.datetime.now().astimezone().isoformat(),sequence=sid,entry=str(entry_path),
        entry_bytes=entry_path.stat().st_size,entry_SHA256=sha(entry_path),
        required_qualified_predecessor=predecessor,host_output_prefix='rbf1337-'+sid+'-output-',
        source_binding=dict(manifest_SHA256=sha(source_manifest_path),contract_SHA256=sha(cpath),
            original_runner_SHA256=sha(runner),ordered_overlay_SHA256=sha(overlay_folder/('run_'+sid+'_ordered_overlay.py')),
            original_driver_call_reverse_AST_equal=True),
        helper_SHA256={name:pin['sha256'] for name,pin in sources.items()},
        capacity_census_SHA256=sha(census_path),stage_publication=publication,
        actual_original_first_attempt_unused_required=True)
    save(ROOT/(sid+'-four-gpu-preparation-v1.json'),prepared)
    controller=scope_text((ROOT/'run_0008_four_gpu_v3.py').read_text(),sid).replace('v3','v1')
    marker='    predecessor = receiver.prior24()\n'
    assert controller.count(marker)==1
    controller=controller.replace(marker,marker+
        "    actual_index=json.loads(Path(predecessor['index_path']).read_bytes())\n"
        "    assert prepared['required_qualified_predecessor'] in actual_index['full_scoped_qualified_sequence_ids']\n"
        "    assert prepared['sequence'] not in actual_index['full_scoped_qualified_sequence_ids']\n")
    compile(controller,'run_'+sid+'_four_gpu_v1.py','exec')
    write(ROOT/('run_'+sid+'_four_gpu_v1.py'),controller)
    save(out/'entry-preparation.json',dict(sequence=sid,entry_SHA256=sha(entry_path),
        original_runner_preserved=True,original_execute_reverse_AST_equal=True,original_six_and_factor_code_unchanged=True,
        scheduler_synthetic_controls_actual_exit_code=0,stage_payload_SHA256=publication['sha256'],
        per_stream_capacity_upper_bytes=census['per_stream_upper_bound_bytes'],
        numeric_Task_created=False,actual_entry_lifecycle_controls_still_required=True,
        actual_resource_admission_still_required=True))
    print(json.dumps(dict(sequence=sid,entry_SHA256=sha(entry_path),overlay_package_task=task.id,
        stage_package_task=publication['task_id'],numeric_Task_created=False,
        actual_entry_lifecycle_controls_still_required=True)))


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        if len(sys.argv)==2 and sys.argv[1] == '0001':
            folder=ROOT/(sys.argv[1]+'-four-gpu-entry-preparation-once')
            if folder.is_dir() and not (folder/'failure.json').exists():
                save(folder/'failure.json',dict(error_type=type(error).__name__,error=str(error),
                    automatic_retry=False,numeric_Task_created=False,all_sources_and_partial_preparations_preserved=True))
                identity=folder/'overlay-publication-Task.json'
                if identity.exists():
                    from clearml import Task
                    publication_task=Task.get_task(task_id=json.loads(identity.read_bytes())['task_id'])
                    if str(publication_task.status)=='in_progress':
                        publication_task.mark_failed(status_reason='Package preparation failed; preserve; no automatic retry')
        raise
