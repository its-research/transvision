"""Prepared Linux streaming archive identity/overlap diagnostic; no extraction."""
import argparse
import ast
import datetime
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tarfile

BOOT=Path('/home/lbin/rbf-fourcard-loader-path-fixed-package-preparation-20261104/tools/original_runtime_components_bootstrap.py')
BOOT_SHA='560647548fc63826ff4cb803a0aa80ccfc6a755dccdb2480559cf001b39a20f8'
EXPECTED={
    'frozen-runtime.tar.gz':(2392552132,'e27c561ee6ff083a6834ee8ded2632f74cbf7bb12ed92040adac35fddf22b2a7'),
    'python-base-libraries.tar.gz':(53072125,'0b55237da5fb0a30ea987717c82fc81f85df223a80bd2380de0e46613b73654b'),
    'public-native-build-prerequisites.tar.gz':(1357245,'f575ef3795b06cc670009879348a3563ee8bdc789e97ae12ffdb8d7c6d5ea727'),
}


def need(ok,message):
    if not ok:raise ValueError(message)


class HashedInput:
    def __init__(self,stream,limit):
        self.stream=stream;self.limit=limit;self.count=0;self.hash=hashlib.sha256()
    def read(self,n=-1):
        b=self.stream.read(n);self.count+=len(b);need(self.count<=self.limit,'oversized source');self.hash.update(b);return b


def scan(stream,size,expected_sha):
    source=HashedInput(stream,size);records={};directories=set();members=0
    with tarfile.open(fileobj=source,mode='r|gz') as archive:
        for m in archive:
            name=m.name.rstrip('/');p=PurePosixPath(name)
            need(name and not p.is_absolute() and '..' not in p.parts and name not in records and name not in directories,'safe unique member')
            need(name in ('opt/cooptrack','work') or name.startswith(('opt/cooptrack/','work/')),'original runtime prefix')
            members+=1
            if m.isdir():directories.add(name);continue
            need(m.isfile() or m.issym() or m.islnk(),'ordinary runtime file or link')
            row=dict(mode=m.mode,uid=m.uid,gid=m.gid)
            if m.isfile():
                digest=hashlib.sha256();count=0
                with archive.extractfile(m) as f:
                    for b in iter(lambda:f.read(1024**2),b''):count+=len(b);digest.update(b)
                need(count==m.size,'exact member payload EOF');row.update(kind='file',bytes=count,sha256=digest.hexdigest())
            else:row.update(kind='symlink' if m.issym() else 'hardlink',linkname=m.linkname)
            records[name]=row
    while source.read(1024**2):pass
    need(source.count==size and source.hash.hexdigest()==expected_sha,'full registered compressed archive SHA')
    return dict(member_count=members,compressed_bytes=size,compressed_sha256=expected_sha,records=records)


def overlaps(archives):
    seen={};rows=[]
    for archive,index in archives:
        for name,row in index['records'].items():
            if name in seen:
                prior_archive,prior=seen[name]
                content_keys=('kind','bytes','sha256','linkname')
                rows.append(dict(path=name,first_archive=prior_archive,later_archive=archive,
                                 content_identical=all(prior.get(k)==row.get(k) for k in content_keys),
                                 complete_member_metadata_identical=prior==row,
                                 first=prior,later=row))
            else:seen[name]=(archive,row)
    return rows


def original_assets(raw):
    values={}
    def value(node):
        if isinstance(node,ast.Constant) and type(node.value) in (str,int):return node.value
        if isinstance(node,ast.Name) and node.id in values:return values[node.id]
        if isinstance(node,(ast.List,ast.Tuple)):
            rows=[value(x) for x in node.elts];return rows if isinstance(node,ast.List) else tuple(rows)
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add):
            left,right=value(node.left),value(node.right);need(type(left) is type(right) is str,'only literal URL concatenation');return left+right
        raise ValueError('only frozen asset literal expressions')
    for node in ast.parse(raw).body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in ('FILES','BASE','ASSETS'):
                need(name not in values,'duplicate asset constant');values[name]=value(node.value)
    need(values.get('FILES')=='http://10.100.34.118:8081','original source destination')
    need({n:(s,h) for n,s,h,u in values['ASSETS']}==EXPECTED,'only fixed archives')
    return values['ASSETS']


def self_test():
    def make(rows):
        b=io.BytesIO()
        with tarfile.open(fileobj=b,mode='w:gz') as t:
            for name,data in rows:
                m=tarfile.TarInfo(name);m.size=len(data);m.mode=0o644;t.addfile(m,io.BytesIO(data))
        raw=b.getvalue();return raw
    a=make([('work/shared.py',b'original\n')]);b=make([('work/shared.py',b'original\n')]);c=make([('work/shared.py',b'changed\n')])
    def run(raw):return scan(io.BytesIO(raw),len(raw),hashlib.sha256(raw).hexdigest())
    need(overlaps([('a',run(a)),('b',run(b))])[0]['complete_member_metadata_identical'],'identical overlap')
    need(not overlaps([('a',run(a)),('c',run(c))])[0]['content_identical'],'different bytes must be distinguished')
    refused=[]
    for label,raw,pin in [('wrong-SHA',a,'0'*64),('unsafe-member',make([('../outside',b'x')]),None)]:
        try:scan(io.BytesIO(raw),len(raw),pin or hashlib.sha256(raw).hexdigest())
        except ValueError:refused.append(label)
        else:raise AssertionError(label)
    print(json.dumps(dict(synthetic_only=True,identical_and_changed_overlap_controls=True,rejected=refused,real_archives_read=False,extracted=False)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--approval',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    need(os.uname().sysname=='Linux','no Mac hashing or inflation')
    if a.self_test:return self_test()
    need(a.approval and a.output,'actual exact approval and new output required')
    grant=json.loads(a.approval.read_bytes())
    need(grant.get('approved') is True and grant.get('scope')=='three fixed SparseCoop runtime archives streaming full SHA and member-overlap diagnostic once; no extraction or execution','specific diagnostic approval')
    need(grant.get('human_approval_text'),'actual human reply')
    b=BOOT.read_bytes();need(hashlib.sha256(b).hexdigest()==BOOT_SHA,'actual original archive source bindings')
    assets=original_assets(b)
    a.output.mkdir();result=dict(started=datetime.datetime.now().astimezone().isoformat(),passed=False,archive_bodies_saved=False,extracted=False,model_or_dataset_executed=False,software_matrix_retried=False,automatic_retry=False)
    try:
        os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
        from clearml.backend_api.session import Session
        import requests
        scanned=[]
        for name,size,pin,url in assets:
            need(url.startswith('http://10.100.34.118:8081/'),'original file server')
            with requests.get(url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as response:
                response.raise_for_status();need(response.status_code==200,'HTTP200');response.raw.decode_content=False
                index=scan(response.raw,size,pin)
            scanned.append((name,index));print(json.dumps(dict(archive=name,full_SHA_passed=True,members=index['member_count'])),flush=True)
        repeated=overlaps(scanned)
        result.update(passed=True,archives=[dict(name=n,compressed_bytes=x['compressed_bytes'],compressed_sha256=x['compressed_sha256'],members=x['member_count']) for n,x in scanned],overlapping_members=len(repeated),content_identical_overlaps=sum(x['content_identical'] for x in repeated),different_content_overlaps=sum(not x['content_identical'] for x in repeated),first_overlaps=repeated[:20],worker_existing_files_not_checked=True,runtime_restoration_admitted=False)
        (a.output/'all-overlaps.json').write_text(json.dumps(repeated,indent=2)+'\n')
    except BaseException as exc:
        result.update(error_type=type(exc).__name__,error=str(exc));raise
    finally:
        result['finished']=datetime.datetime.now().astimezone().isoformat()
        with (a.output/'diagnostic-result.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
