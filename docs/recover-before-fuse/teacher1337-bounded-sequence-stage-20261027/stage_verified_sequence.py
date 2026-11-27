"""Stream a preserved rank archive; stage only one sequence. No deletion or numeric execution."""
from pathlib import Path, PurePosixPath
import argparse, datetime, hashlib, json, shutil, tarfile

TASK='da292c8e4a084b689f8b1daedbc42cbd'
BASE=Path('/Volumes/Data/test/recover-before-fuse')
BLOCK=1024**2

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(BLOCK),b''): h.update(chunk)
    return h.hexdigest()

def ordinary(path):
    p=Path(path).absolute()
    assert not any(x.is_symlink() for x in [p,*p.parents]), 'ordinary path required'
    return p

def save(path,value):
    with Path(path).open('x') as f: f.write(json.dumps(value,indent=2,allow_nan=False)+'\n')

def load_inventory(index_path,index_sha,inventory_path,inventory_sha,rank):
    index_path=ordinary(index_path);inventory_path=ordinary(inventory_path)
    assert digest(index_path)==index_sha and digest(inventory_path)==inventory_sha
    index=json.loads(index_path.read_bytes());assert index['task']==TASK
    pins={str(Path(r['path']).resolve()):r['sha256'] for r in index['source_pins']}
    assert pins[str(inventory_path.resolve())]==inventory_sha
    registered=next(r for r in index['registered_archives'] if r['rank']==rank)
    inventory=json.loads(inventory_path.read_bytes())
    if rank==0:
        assert inventory['task_id']==TASK and inventory['returncode']==0
        inventory=next(json.loads(x)['result'] for x in inventory['stdout'].splitlines()
                       if json.loads(x).get('stage')=='inventory_complete')
    assert inventory['archive_bytes']==registered['registered_bytes']
    assert inventory['archive_sha256']==registered['registered_sha256']
    assert len(inventory['files'])==registered['inventory_files']
    assert sum(r['bytes'] for r in inventory['files'])==inventory['unpacked_file_bytes']
    return inventory

class HashReader:
    def __init__(self,stream): self.stream=stream;self.h=hashlib.sha256();self.count=0
    def read(self,n):
        assert 0<=n<=16*BLOCK, 'bounded compressed reads required'
        data=self.stream.read(n);self.h.update(data);self.count+=len(data);return data

def stage_sequence(archive,inventory,rank,sequence,output,reserve_bytes):
    archive=ordinary(archive);output=ordinary(output)
    assert archive.is_file() and output.parent.is_dir() and not output.exists()
    assert type(reserve_bytes) is int and reserve_bytes>=0
    assert sequence.isdecimal() and len(sequence)==4
    expected={r['name']:r for r in inventory['files']}
    assert len(expected)==len(inventory['files'])
    for name,row in expected.items():
        p=PurePosixPath(name)
        assert not p.is_absolute() and '..' not in p.parts and len(p.parts)==3
        assert p.parts[0]==f'rank-{rank}' and type(row['bytes']) is int and row['bytes']>=0
    prefix=f'rank-{rank}/{sequence}/'
    selected={k:v for k,v in expected.items() if k.startswith(prefix)}
    assert len(selected)==7 and len({PurePosixPath(k).name for k in selected})==7
    required=sum(r['bytes'] for r in selected.values())
    assert archive.stat().st_size==inventory['archive_bytes']
    assert digest(archive)==inventory['archive_sha256'], 'archive SHA must pass before parsing'
    assert shutil.disk_usage(output.parent).free>=required+reserve_bytes
    source_stat=archive.stat();output.mkdir()
    save(output/'staging-started.json',{'sequence':sequence,'rank':rank,
         'expected_archive_sha256':inventory['archive_sha256'],
         'expected_archive_bytes':inventory['archive_bytes'],'selected_member_bytes':required,
         'reserve_bytes':reserve_bytes,'ready':False,'numeric_execution':False})
    try:
        seen=set();records=[]
        with archive.open('rb') as raw:
            reader=HashReader(raw)
            with tarfile.open(fileobj=reader,mode='r|gz') as tar:
                for member in tar:
                    p=PurePosixPath(member.name)
                    assert not p.is_absolute() and '..' not in p.parts
                    assert p.parts and p.parts[0]==f'rank-{rank}'
                    if member.isdir():
                        assert len(p.parts)<=2
                        if len(p.parts)==2: assert any(k.startswith(str(p)+'/') for k in expected)
                        continue
                    assert member.isfile() and member.name in expected and member.name not in seen
                    row=expected[member.name];assert member.size==row['bytes'];seen.add(member.name)
                    h=hashlib.sha256();count=0;target=None
                    if member.name in selected: target=(output/p.name).open('xb')
                    try:
                        src=tar.extractfile(member)
                        for block in iter(lambda:src.read(BLOCK),b''):
                            count+=len(block);assert count<=row['bytes'];h.update(block)
                            if target:
                                assert shutil.disk_usage(output).free>=reserve_bytes+len(block)
                                target.write(block)
                    finally:
                        if target: target.close()
                    assert count==row['bytes']
                    if row.get('sha256'): assert h.hexdigest()==row['sha256'], 'member SHA differs'
                    if member.name in selected:
                        assert digest(output/p.name)==h.hexdigest()
                        records.append({'archive_member':member.name,'path':p.name,'bytes':count,
                                        'sha256':h.hexdigest(),
                                        'historical_member_sha_present':bool(row.get('sha256'))})
            while reader.read(BLOCK): pass
            assert reader.count==inventory['archive_bytes']
            assert reader.h.hexdigest()==inventory['archive_sha256'], 'complete archive SHA differs'
        assert seen==set(expected) and len(records)==7
        after=archive.stat()
        assert (source_stat.st_dev,source_stat.st_ino,source_stat.st_size,source_stat.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
        result={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':sequence,'rank':rank,
                'complete_archive_bytes':reader.count,'complete_archive_sha256':reader.h.hexdigest(),
                'all_inventory_file_members_streamed':len(seen),'staged_members':records,
                'staged_payload_bytes':required,'ready':True,'numeric_execution':False,
                'independent_teacher_accepted':False,'source_deleted':False,
                'successful_or_failed_scratch_deleted':False}
        save(output/'staging-ready.json',result);return result
    except BaseException as error:
        save(output/'staging-failure.json',{'error':type(error).__name__,'message':str(error),
             'ready':False,'automatic_retry':False,'all_partial_outputs_preserved':True})
        raise

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['index','inventory']: ap.add_argument('--'+name,type=Path,required=True);ap.add_argument('--'+name+'-sha256',required=True)
    ap.add_argument('--rank',type=int,required=True);ap.add_argument('--sequence',required=True)
    ap.add_argument('--inspect-only',action='store_true');ap.add_argument('--archive',type=Path)
    ap.add_argument('--output',type=Path);ap.add_argument('--reserve-bytes',type=int)
    a=ap.parse_args();assert not __import__('sys').flags.optimize
    inv=load_inventory(a.index,a.index_sha256,a.inventory,a.inventory_sha256,a.rank)
    if a.inspect_only:
        selected=[r for r in inv['files'] if r['name'].startswith(f'rank-{a.rank}/{a.sequence}/')]
        assert len(selected)==7
        print(json.dumps({'metadata_admission_passed':True,'selected_members':7,
              'selected_payload_bytes':sum(r['bytes'] for r in selected),
              'archive_read':False,'numeric_execution':False,'disk_peak_admitted':False}));return
    assert a.archive and a.output and a.reserve_bytes is not None
    assert ordinary(a.archive).is_relative_to(BASE) and ordinary(a.output).is_relative_to(BASE)
    result=stage_sequence(a.archive,inv,a.rank,a.sequence,a.output,a.reserve_bytes)
    print(json.dumps({'ready':result['ready'],'staged_members':7,'numeric_execution':False}))
if __name__=='__main__': main()
