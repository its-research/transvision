"""Read all original bytes and prepare a contract; no runtime import or model execution."""
import ast
import base64
import datetime
import hashlib
import json
from pathlib import Path
import tarfile
from single_event_common import canonical, database_head, record, relative_file, require, selected_event, sha, verify

ROOT = Path(__file__).resolve().parent
ROUTE = ROOT.parent
WORK = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = ROUTE.parents[1] / 'full-unit4-retry-preparation/local-overlay-source-check-v1/runtime'
INPUT = WORK / 'V2V-independent-raw-context-inputs-20261023/packaged-runtime-admission-standalone-20261024/seed1337'
ARCHIVE = WORK / 'V2V-independent-raw-context-inputs-20261023/full-replay-deployment-inputs-20261024/seed1337-original-replay-inputs.tar.gz'
DB = WORK / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350/original-committed-state.sqlite'


def original_plan():
    path = ROUTE / 'unit5-qualified-output-prefilter-bootstrap.py'
    require(sha(path) == '2514a096a2a7f62f3e6f8d20be787fa72ce5ef60ffd029693cd0e24833a0d03e', 'original bootstrap differs')
    tree = ast.parse(path.read_text())
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(x, ast.Name) and x.id == 'PLAN' for x in node.targets))


def main():
    plan = original_plan()
    manifest_path = ROUTE / 'unit5-runtime-admission-full-readback/actual-production-runtime-manifest.json'
    require(sha(manifest_path) == 'dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57', 'actual runtime manifest differs')
    manifest = json.loads(manifest_path.read_bytes())
    require(len(manifest['sources']) == 151, 'frozen source inventory differs')
    for name, pin in manifest['sources'].items():
        verify(relative_file(SOURCE, name), pin)
    seed_package = next(x for x in plan['items'] if x['name'] == 'seed1337')
    verify(ARCHIVE, seed_package)
    members = {}
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        seen = set()
        for member in tar:
            require(member.name not in seen and (member.isfile() or member.isdir()), 'unsafe input archive')
            seen.add(member.name)
            local = relative_file(INPUT, member.name)
            if member.isdir():
                require(local.is_dir(), 'missing input directory')
                continue
            h = hashlib.sha256()
            stream = tar.extractfile(member)
            count = 0
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block); count += len(block)
            require(count == member.size, 'input member truncated')
            pin = dict(bytes=count, sha256=h.hexdigest())
            verify(local, pin)
            members[member.name] = pin
    unit = json.loads(plan['continuation_files']['execution-units.json']['text'])['units'][5]
    deployment = json.loads((INPUT / 'deployment-plan.json').read_bytes())
    case = deployment['cases'][unit['case_index']]
    lines = (INPUT / case['schedule']).read_bytes().splitlines(keepends=True)
    events, event = selected_event(lines, unit, 272)
    previous = events[unit['event_indices'][271]]
    db_pin = dict(bytes=1223376896, sha256='ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666')
    verify(DB, db_pin)
    head = database_head(DB)
    require(head['committed_events'] == 272 and head['last_ordinal'] == 271 and head['last_event_id'] == previous['event_id'], 'committed database head differs')
    configuration = json.loads((INPUT / case['configuration']).read_bytes())
    require(head['meta']['config'] == dict(configuration['limits'], state=configuration['state']), 'database configuration differs')
    require(head['meta']['sequence_id'] == unit['sequence_id'], 'database sequence differs')
    nominal = []
    for row in plan['nominal_original_path_assets']:
        raw = base64.b64decode(row['base64'], validate=True)
        require(len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256'], 'original nominal asset differs')
        verify(Path(row['path']), row)
        nominal.append({k: row[k] for k in ('path', 'bytes', 'sha256')})
    contract = dict(kind='V2V_unit5_single_failed_transaction_diagnostic_v1',
        source_task='d730774aadd849879a2f3e8244f87f2b', unit_index=5, event_ordinal=272,
        maximum_event_calls=1, device='cuda:0', unit=unit, original_case=case,
        event=event, previous_event=previous, event_original_line_sha256=hashlib.sha256(lines[1055]).hexdigest(),
        original_database=db_pin, original_database_head=head,
        input_members=members, actual_runtime_manifest=record(manifest_path), runtime_sources=manifest['sources'],
        original_bootstrap=record(ROUTE / 'unit5-qualified-output-prefilter-bootstrap.py'),
        nominal_assets=nominal, input_packages=plan['items'], dependency_pins=plan['dependency_pins'],
        container_image='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb',
        python_major_minor=[3,12], torch_version='2.6.0+cu124', cuda_version='12.4',
        original_environment={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NVIDIA_TF32_OVERRIDE':'0','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE':'0'},
        failed_archive=dict(bytes=443426581, sha256='288d6e9a5877c9ef8207f0df56ecdc75d3aff029bc7688e0eeb1ebc85d7dd793',
            task='d730774aadd849879a2f3e8244f87f2b', artifact='failed-partial-unit', member='complete-unit-0005/replay/sequence-0.sqlite'),
        preserve_original_budget=True, semantic_atol=1e-8, semantic_rtol=1e-8, factor_tolerance=1e-4,
        full_sequence_retry=False, numerical_acceptance=False, automatic_retry=False)
    destination = ROOT / 'single-event-contract.json'
    with destination.open('xb') as stream:
        stream.write(canonical(contract) + b'\n')
    receipt = dict(at=datetime.datetime.now().astimezone().isoformat(), contract=record(destination),
        original_runtime_sources_verified=len(manifest['sources']), original_input_members_verified=len(members),
        original_input_uncompressed_bytes=sum(x['bytes'] for x in members.values()), original_database=db_pin,
        original_bootstrap=contract['original_bootstrap'], original_nominal_assets_verified=len(nominal),
        local_paths=dict(runtime=str(SOURCE), inputs=str(INPUT), original_database=str(DB), input_archive=str(ARCHIVE)),
        actual_failed_transaction_run=False, scientific_acceptance=False, source_modified=False)
    with (ROOT / 'single-event-input-readback.json').open('x') as stream:
        json.dump(receipt, stream, indent=2); stream.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k != 'local_paths'}))


if __name__ == '__main__':
    main()
