"""Linux saved-file reader; trusted binding must come from live SDK/dispatch.

No network, task mutation, extraction, model or numerical oracle execution.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform

ENTRY_SHA = 'd68cc8b6c49162c3738de6314e68a23e0d1a54b01a6d481f15bc91b83c59cfbf'
PACKAGE_SHA = '28ad027a66227e255def53e97378cd4cba98ec7202c2a0f62d219e985d1b1e29'
COMPONENT_PINS = {
    'logical_count_table.py': '59da52963591799845a27b6c99c91248a5c28279dd1e8ea38195ca5ce4323317',
    'check_logical_count_table.py': '7ff9252070fcc93e30d695affa8e2ff18294bfe22712bfcfd9bb7ed4e450225b',
    'logical_state_bank.py': '8d21522ab34cda4887d81eba8484f089c1dc847fa2c4f9840f8c5f54c0809e04',
    'check_torch_logical_state_bank.py': '51d09af11b8b512198dea902696c310c56053de2266f8a30bbf10eacd424aa8e',
    'logical_loader_pair.py': '9f06bb8d4805742ab1dd0a6660429d6834062133d5545a4996c310558055b255',
    'check_logical_loader_pair.py': '7af9ae6bca8e00b27172ea0bf3211fa229b7bf82155477c1332a5eaa9b19d741',
}
ASSETS = {
    'frozen-runtime.tar.gz': (2392552132, 'e27c561ee6ff083a6834ee8ded2632f74cbf7bb12ed92040adac35fddf22b2a7'),
    'python-base-libraries.tar.gz': (53072125, '0b55237da5fb0a30ea987717c82fc81f85df223a80bd2380de0e46613b73654b'),
    'public-native-build-prerequisites.tar.gz': (1357245, 'f575ef3795b06cc670009879348a3563ee8bdc789e97ae12ffdb8d7c6d5ea727'),
}


def need(ok, text):
    if not ok:
        raise ValueError(text)


def saved(root, name):
    part = PurePosixPath(name)
    need(not part.is_absolute() and '..' not in part.parts and str(part) == name,
         'ordinary relative saved artifact path')
    path = root/name
    need(path.is_file() and not any(item.is_symlink() for item in (path, *path.parents)),
         'ordinary saved artifact')
    data = path.read_bytes()
    return data, dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def verify(root, binding):
    need(binding['status'] == 'completed' and binding['entry_sha256'] == ENTRY_SHA,
         'independently registered terminal entry')
    need(binding['registration_stable_across_transport'] is True, 'before/after registered identity')
    need(binding['component_package_sha256'] == PACKAGE_SHA, 'independently published component package')
    task_id = binding['task_id']
    uuids = binding['expected_gpu_uuids']
    need(type(uuids) is list and len(uuids) == len(set(uuids)) == 4, 'four trusted physical UUIDs')
    artifacts = binding['artifacts']
    result_name = 'software-runtime-result.json'
    data, spec = saved(root, result_name)
    need(spec == artifacts['runtime/'+result_name], 'full registered bootstrap result SHA')
    report = json.loads(data)
    need(report.get("library_probe_exit_code") == 0, "original library probe exit0")
    lib = report["original_library_resolution"]
    need(lib["python"] == "3.8.20" and lib["torch"] == "1.13.0+cu116" and lib["torch_cuda"] == "11.6" and lib["model_executed"] is False, "original runtime import identity")
    prefix = "/work/native-py38-venv/lib/python3.8/site-packages/torch/"
    need(lib["torch_file"].startswith(prefix) and ".." not in PurePosixPath(lib["torch_file"]).parts and lib["libtorch_python_paths"] and all(x.startswith(prefix+"lib/") and ".." not in PurePosixPath(x).parts for x in lib["libtorch_python_paths"]), "actual original Torch library paths")
    need(report.get("duplicate_count") == 985 and report.get("duplicate_digest") == "b753e0c88eec912945c70967a1fd2435b7e9be56840f2b7ddca4f8d6fe3fa249", "exact original owned duplicate witness")
    need(report['task_id'] == task_id and report['worker'] == binding['expected_worker'], 'task and worker binding')
    need(report['passed'] is True and not any(key in report for key in ('error', 'error_type', 'traceback')),
         'no hidden software runtime failure')
    need(type(report['component_exit_code']) is int and report['component_exit_code'] == 0,
         'bootstrap observed component exit0')
    for flag in ('model_executed', 'dataset_executed', 'actual_four_GPU_model_qualified',
                 'full_training_admitted', 'teacher_modified', 'automatic_retry'):
        need(report[flag] is False, 'retain software-only boundary: '+flag)
    need(set(report['resources']['GPU_UUIDs']) == set(uuids), 'reported physical UUID identity')
    need(report['resources']['mount']['fstype'] in ('ext4', 'xfs'), 'native cache report')
    observed_assets = report['assets']
    need(len(observed_assets) == len(ASSETS) and {row['name'] for row in observed_assets} == set(ASSETS),
         'all original runtime assets')
    for row in observed_assets:
        need((row['bytes'], row['sha256']) == ASSETS[row['name']], 'original runtime asset identity')
    files = report['registered_small_files']
    mandatory = {'components.stdout', 'components.stderr',
                 'component-results/runtime-components-result.json',
                 'component-results/counts.json', 'component-results/state.json',
                 'component-results/logical-loader-wiring-controls.json'}
    mandatory.update('component-results/'+stage+suffix
                     for stage in ('logical_counts', 'logical_state', 'loader_wiring')
                     for suffix in ('.stdout', '.stderr'))
    need(set(files) == mandatory, 'complete exact software report and log coverage')
    need(set(artifacts) == {'runtime/'+name for name in mandatory|{result_name}},
         'exact registered output coverage')
    bodies = {}
    for name, expected in files.items():
        data, spec = saved(root, name)
        need(spec == expected == artifacts['runtime/'+name], 'complete saved and declared SHA: '+name)
        if name.endswith('.json'):
            bodies[name] = json.loads(data)
    runtime = bodies['component-results/runtime-components-result.json']
    need(runtime['passed'] is True and runtime['python'] == '3.8.20' and
         runtime['executable'] == '/work/native-py38-venv/bin/python' and
         runtime['torch'] == '1.13.0+cu116' and runtime['torch_cuda'] == '11.6',
         'actual original interpreter and framework report')
    need(runtime['sources_before'] == runtime['sources_after'], 'component sources unchanged')
    need(set(runtime['sources_before']) == set(COMPONENT_PINS), 'all six frozen component sources')
    for name, expected in COMPONENT_PINS.items():
        need(runtime['sources_before'][name]['sha256'] == expected, 'original component source: '+name)
    need([row['name'] for row in runtime['stages']] == ['logical_counts', 'logical_state', 'loader_wiring']
         and all(row['exit_code'] == 0 for row in runtime['stages']), 'all original-runtime components exit0')
    child_names = {name[len('component-results/'):] for name in mandatory
                   if name.startswith('component-results/') and not name.endswith('runtime-components-result.json')}
    need(set(runtime['saved_outputs']) == child_names, 'complete child output cross-binding')
    for name, expected in runtime['saved_outputs'].items():
        need(files['component-results/'+name] == expected, 'child output and bootstrap binding')
    for flag in ('actual_model_or_dataset_executed', 'actual_four_gpu_execution_qualified',
                 'actual_SparseCoop_model_step_qualified', 'complete_training_admitted', 'automatic_retry'):
        need(runtime[flag] is False, 'child scientific boundary: '+flag)
    counts = bodies['component-results/counts.json']
    state = bodies['component-results/state.json']
    loader = bodies['component-results/logical-loader-wiring-controls.json']
    need(counts['all_controls_passed'] is True and counts['synthetic_only'] is True, 'logical count controls')
    need(state['all_software_controls_passed'] is True and state['torch_version'] == runtime['torch'], 'state framework controls')
    need(len(state['cases']) == 2 and all(row['state_RNG_forward_gradient_optimizer_checks_passed'] is True
                                       for row in state['cases']), 'both checkpoint state cases')
    need(loader['logical_loaders'] == 8 and loader['declared_workers'] == 192 and
         loader['original_RNG_and_batch_bytes_qualified'] is False, 'loader wiring scope')
    return dict(task_id=task_id, original_runtime_software_components_saved_verified=True,
                registered_output_count=len(artifacts), actual_four_card_model_step_qualified=False,
                original_dataset_batch_bytes_qualified=False, full_training_admitted=False,
                full_A_K_complete=False)


def main():
    need(platform.system() == 'Linux', 'Linux only; no Mac SHA work')
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proof = verify(args.root, json.loads(args.binding.read_bytes()))
    with args.output.open('x') as stream:
        json.dump(proof, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
