"""Build an explicit dependency inventory, never a deployment or acceptance claim."""
from pathlib import Path
import json,hashlib
BASE=Path(__file__).resolve().parent
ROOT=Path('/Volumes/Data/test/recover-before-fuse')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    files={};inputs={}
    def add(path,sha,size):
        path=Path(path);key=str(path)
        item={'path':key,'sha256':sha,'bytes':size}
        if key in files:assert files[key]==item, 'conflicting byte binding: '+key
        assert path.is_file() and path.stat().st_size==size
        files[key]=item
    for name in ['independent-target-frozen-dependency-inventory.json','independent-target-model-cache-prerequisite-inventory.json','independent-target-producer-prerequisite-inventory.json','independent-target-static-import-supplement.json','independent-target-source-gate-supplement.json']:
        p=BASE/name;inputs[name]=digest(p)
        for item in json.loads(p.read_bytes())['files']:
            path=Path(item['path']);assert digest(path)==item['sha256'];add(path,item['sha256'],item['bytes'])
    p=BASE/'independent-target-cache-full-byte-readback-current.json';inputs[p.name]=digest(p);readback=json.loads(p.read_bytes())
    assert readback['all_readback_manifests_bound_to_original_admission'] is True
    for row in readback['seeds']:
        assert row['all_member_SHA_pass'] is True
        seed=row['seed'];receipt=Path(ROOT/f'artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001/seed{seed}/byte-readback-receipt.json')
        assert digest(receipt)==row['receipt_SHA'];root=Path(json.loads(receipt.read_bytes())['cache_root']);manifest=root/'manifest.json';assert digest(manifest)==row['manifest_SHA'];add(manifest,row['manifest_SHA'],manifest.stat().st_size)
        metadata=ROOT/f'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed{seed}/metadata.jsonl';assert digest(metadata)==row['metadata_SHA']
        for line in metadata.open():
            entry=json.loads(line)['manifest_entry']
            for field in ['metadata','arrays']:
                item=entry[field];relative=Path(item['path']);assert not relative.is_absolute() and '..' not in relative.parts
                path=root/relative;assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve());add(path,item['sha256'],item['bytes'])
    ready=BASE/'independent-target-execution-readiness.json';inputs[ready.name]=digest(ready)
    for job in json.loads(ready.read_bytes())['jobs']:
        command=job['command']
        for flag in ['--main-admission','--main-byte-admission','--published-prerequisite','--teacher-journal','--checkpoint']:
            p=Path(command[command.index(flag)+1]);add(p,digest(p),p.stat().st_size)
    result={'input_manifest_sha256':inputs,'files':sorted(files.values(),key=lambda x:x['path']),'file_count':len(files),'listed_file_bytes':sum(x['bytes'] for x in files.values()),'all_duplicate_path_bindings_consistent':True,'cache_member_hashes_reused_from_bound_full_readback':True,'cache_member_hashes_recomputed_this_build':False,'full_runtime_dependency_closure_proven':False,'remaining':['transitive runtime import and source_gate closure','completed teacher cohort','qualified remote runtime and resource contract'],'remote_deployed':False,'teacher_targets_accepted':False}
    p=BASE/'independent-target-explicit-dependency-manifest.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='files'}))
if __name__=='__main__':main()
