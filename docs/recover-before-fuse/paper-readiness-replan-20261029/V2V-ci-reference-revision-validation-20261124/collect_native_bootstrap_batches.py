"""Independently collect formal bootstrap blocks as ClearML registers them."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from collect_native_clearml import CoverageReader, metadata_for
from dispatch_native_bootstrap_batches import PARENT, sha
from native_bootstrap_block_artifacts import block_key, collect_block, read_qualification
from prepare_native_bootstrap_remote_inputs import FROZEN, OUTPUT_WITH_M0, select_batch, select_canonical_job


def collect_batch(client, registration, admission_path, output):
    if str(FROZEN) not in sys.path:
        sys.path.insert(0,str(FROZEN))
    from native_bootstrap_draw_shards import execution_binding, read_block
    from run_native_cluster_bootstrap import read_bound, resource_receipt_binding

    task_id = registration['task']
    task = client._api('tasks.get_by_id',{'task':task_id})['task']
    if (task['id'] != task_id or task['parent'] != PARENT
            or sha(task['script']['diff'].encode()) != registration['program_sha256']):
        raise ValueError('formal bootstrap task does not match the dispatch registration')
    manifest_sha = registration['manifest_sha256']
    admission = {'path':admission_path,'sha256':registration['admission_sha256']}
    resources = resource_receipt_binding(admission,manifest_sha)
    manifest,selected = select_batch(OUTPUT_WITH_M0,manifest_sha,registration['cohorts'],
                                    read_bound(admission)['CPU_quota'])
    runtime = manifest['native_runtime']['sha256']
    expected = {}
    for row,_ in selected:
        job = select_canonical_job(manifest,row['method'],row['group'])
        for first,stop in row['ranges']:
            expected[block_key(row['method'],row['group'],first,stop)] = (job,first,stop)
    available = [r['key'] for r in task.get('execution',{}).get('artifacts',[])
                 if r['key'].startswith('native-bootstrap-') and r['key'] != 'native-bootstrap-qualification']
    if len(set(available)) != len(available) or set(available) - expected.keys():
        raise ValueError('formal bootstrap task registered unexpected or duplicate result blocks')
    if task['status'] == 'completed' and set(available) != expected.keys():
        raise ValueError('completed formal bootstrap task has missing result blocks')
    collected = []
    if available:
        qualifier = read_qualification(client,task,runtime)
        draws = np.load(FROZEN/'shared-sequence-draws.npy',allow_pickle=False)
        output.mkdir(parents=True,exist_ok=True)
        for key in available:
            job,first,stop = expected[key]
            destination = output/key
            if destination.exists():
                receipt = json.loads((destination/'independent-readback.json').read_bytes())
                binding = execution_binding(job,runtime)
                if ((receipt['first_draw'],receipt['stop_draw']) != (first,stop)
                        or receipt['execution_binding'] != binding
                        or receipt['formal_resource_binding'] != resources
                        or receipt['clearml_task'] != task_id
                        or receipt['qualification_sha256'] != qualifier
                        or receipt['clearml_archive_sha256'] != metadata_for(task,key)['hash']):
                    raise ValueError(f'previous independent readback differs for {key}')
                receipt['path'] = str(destination/'block.npz')
                read_block(draws,receipt,binding)
            else:
                receipt = collect_block(client,task_id,job,runtime,draws,first,stop,resources,destination)
            collected.append(dict(method=job['canonical_method'],group=job['canonical_group'],receipt=receipt))
    return dict(task=task_id,status=task['status'],verified_blocks=len(collected),
                expected_blocks=len(expected),receipts=collected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('registration',type=Path)
    parser.add_argument('admission',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    registration = json.loads(args.registration.read_bytes())
    print(json.dumps(collect_batch(CoverageReader(),registration,args.admission,args.output),sort_keys=True))
