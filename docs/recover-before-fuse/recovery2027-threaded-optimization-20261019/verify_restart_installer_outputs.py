"""Post-terminal installer artifact audit; never loads the downloaded library."""
import argparse,ast,hashlib,json,pathlib
from collect_projection_terminal import inventory
from verify_paired_replay_outputs import sha

CANDIDATE='2970c568fe6528c2981c1fbb65e438c75cc5403c141069730a39735dabf6528d'
UUIDS={
 '10.100.34.18-A100:gpu0,1,2,3':{'GPU-34b2e1f1-f1e9-9b47-b959-25a229ad3f8c','GPU-61cda1ee-cb79-9c9c-16fe-8e77bc60c51f','GPU-805b5ff4-452d-24ef-5ceb-cf0531a9e6dc','GPU-1127a71f-f719-b690-0ba8-964a5aae51a1'},
 '10.100.34.18-A100:gpu4,5,6,7':{'GPU-4c2f5864-985f-a768-63f4-8e018a8722fb','GPU-decfb0b5-3433-6a46-d51f-e3e295928133','GPU-fb345e2e-e231-9037-fbd3-ba0218db9997','GPU-fca4bf43-c561-4454-5a83-74680cf58784'}}

def verify(root):
    before=json.loads((root/'terminal-before.json').read_text())['task']
    after=json.loads((root/'terminal-after.json').read_text())['task']
    entries=inventory(before,'clearml-restart-installer')
    assert entries==inventory(after,'clearml-restart-installer')
    receipt=json.loads((root/'byte-readback-receipt.json').read_text())
    assert receipt['task_id']==after['id'] and receipt['full_byte_readback']
    assert receipt['artifacts']==entries
    for item in entries:
        p=root/item['key'];assert not p.is_symlink()
        assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256']
    result=json.loads((root/'result.json').read_text())
    assert result['passed'] and result['actual_Linux_install_compile_load_passed']
    assert result['candidate_bootstrap_sha256']==CANDIDATE and result['platform'].startswith('Linux-')
    candidate=pathlib.Path(__file__).parent/'four-GPU-restart-candidate-bootstrap.py'
    assert sha(candidate)==CANDIDATE
    assignment=next(n for n in ast.parse(candidate.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OPTIMIZATION' for t in n.targets))
    sources={k:v['sha256'] for k,v in ast.literal_eval(assignment.value).items()}
    manifest=json.loads((root/'threaded-source-manifest.json').read_text())
    assert manifest['sources']==sources and manifest['library_sha256']==sha(root/'native.so')
    assert manifest['threads_per_rank']==[4]*4 and manifest['CPU_RAM_caps_added'] is False
    assert manifest['compile_command'][:6]==['g++','-O3','-std=c++17','-shared','-fPIC','-pthread']
    resource=json.loads((root/'restart-resource-observation.json').read_text())
    assert not resource['compute_processes'] and len(resource['GPUs'])==4
    assert {row[0] for row in resource['GPUs']}==UUIDS[after['last_worker']]
    assert all('A100' in row[1] for row in resource['GPUs'])
    assert resource['CPU_RAM_caps_added'] is False and resource['CPU_affinity']
    return {'passed':True,'task_id':after['id'],'candidate_sha256':CANDIDATE,
            'scope':'Linux installer compilation/loading and recorded physical binding only',
            'full_real_replay_parity':False,'thread_scaling_qualified':False,'formal_restart':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True)
    print(json.dumps(verify(p.parse_args().root),indent=2))
