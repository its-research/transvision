"""Linux synthetic protocol fixtures; not real framework or GPU evidence."""
import copy
import hashlib
import json
from pathlib import Path
import platform
import sys
import verify_runtime_component_outputs as reader


def raw(obj):
    return (json.dumps(obj, sort_keys=True)+'\n').encode()


def spec(data):
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def build(root, change=None):
    root.mkdir()
    child = dict(passed=True, python='3.8.20', executable='/work/native-py38-venv/bin/python',
                 torch='1.13.0+cu116', torch_cuda='11.6',
                 sources_before={name:dict(sha256=sha) for name,sha in reader.COMPONENT_PINS.items()},
                 stages=[dict(name=name, exit_code=0) for name in ('logical_counts','logical_state','loader_wiring')],
                 actual_model_or_dataset_executed=False, actual_four_gpu_execution_qualified=False,
                 actual_SparseCoop_model_step_qualified=False, complete_training_admitted=False, automatic_retry=False)
    child['sources_after'] = copy.deepcopy(child['sources_before'])
    report = dict(task_id='synthetic-task', worker='synthetic-worker', passed=True, component_exit_code=0,
                  model_executed=False, dataset_executed=False, actual_four_GPU_model_qualified=False,
                  full_training_admitted=False, teacher_modified=False, automatic_retry=False,
                  resources=dict(GPU_UUIDs=['synthetic-'+str(i) for i in range(4)],mount=dict(fstype='ext4')),
                  assets=[dict(name=name,bytes=value[0],sha256=value[1]) for name,value in reader.ASSETS.items()])
    if change:
        change(report,child)
    files = {'components.stdout':b'synthetic\n', 'components.stderr':b''}
    child_files = {
        'counts.json':raw(dict(all_controls_passed=True,synthetic_only=True)),
        'state.json':raw(dict(all_software_controls_passed=True,torch_version=child['torch'],
                             cases=[dict(state_RNG_forward_gradient_optimizer_checks_passed=True)]*2)),
        'logical-loader-wiring-controls.json':raw(dict(logical_loaders=8,declared_workers=192,
                                                      original_RNG_and_batch_bytes_qualified=False)),
    }
    for stage in ('logical_counts','logical_state','loader_wiring'):
        child_files[stage+'.stdout']=b'synthetic\n'
        child_files[stage+'.stderr']=b''
    child['saved_outputs']={name:spec(data) for name,data in child_files.items()}
    files.update({'component-results/'+name:data for name,data in child_files.items()})
    files['component-results/runtime-components-result.json']=raw(child)
    report['registered_small_files']={name:spec(data) for name,data in files.items()}
    files['software-runtime-result.json']=raw(report)
    for name,data in files.items():
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    return dict(status='completed',entry_sha256=reader.ENTRY_SHA,registration_stable_across_transport=True,
                component_package_sha256=reader.PACKAGE_SHA,task_id='synthetic-task',expected_worker='synthetic-worker',
                expected_gpu_uuids=['synthetic-'+str(i) for i in range(4)],
                artifacts={'runtime/'+name:spec(data) for name,data in files.items()})


def main():
    assert platform.system()=='Linux' and not sys.flags.optimize
    output=Path(sys.argv[1]);output.mkdir()
    good=output/'good';binding=build(good)
    proof=reader.verify(good,binding)
    assert proof['original_runtime_software_components_saved_verified'] is True
    assert proof['actual_four_card_model_step_qualified'] is False
    rejected=[]
    changes=[
        ('wrong-torch',lambda report,child:child.update(torch='1.9.1+cu111')),
        ('wrong-python',lambda report,child:child.update(python='3.12.3')),
        ('missing-source-pins',lambda report,child:child.update(sources_before={},sources_after={})),
        ('failed-stage',lambda report,child:child['stages'][0].update(exit_code=1)),
        ('model-claim',lambda report,child:report.update(model_executed=True)),
        ('wrong-UUID',lambda report,child:report['resources'].update(GPU_UUIDs=['other'])),
    ]
    for label,change in changes:
        root=output/label;registration=build(root,change)
        try:reader.verify(root,registration)
        except ValueError:rejected.append(label)
        else:raise AssertionError(label)
    for field,value in [('entry_sha256','wrong'),('status','in_progress'),('registration_stable_across_transport',False),('component_package_sha256','wrong')]:
        changed=copy.deepcopy(binding);changed[field]=value
        try:reader.verify(good,changed)
        except ValueError:rejected.append(field)
        else:raise AssertionError(field)
    report=dict(synthetic_only=True,positive=1,rejected=rejected,real_artifacts_read=False,
                original_runtime_or_model_executed=False,Mac_computation=False)
    (output/'reader-controls.json').write_bytes(raw(report))
    print(json.dumps(report))


if __name__=='__main__':main()
