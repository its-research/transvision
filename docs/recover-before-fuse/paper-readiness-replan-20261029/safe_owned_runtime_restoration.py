"""Restore frozen archives; allow exact duplicates only within this restoration.

Unknown pre-existing files always fail. Original tar order and metadata handling
are retained, including later-member timestamps. No model code is imported.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import stat
import subprocess
import tarfile


def restore_need(ok,message):
    if not ok:raise ValueError(message)


def restore_signature(archive,member):
    row=dict(mode=member.mode,uid=member.uid,gid=member.gid)
    if member.isfile():
        digest=hashlib.sha256();n=0
        with archive.extractfile(member) as f:
            for b in iter(lambda:f.read(1024**2),b''):n+=len(b);digest.update(b)
        restore_need(n==member.size,'exact runtime member bytes')
        row.update(kind='file',bytes=n,sha256=digest.hexdigest())
    else:row.update(kind='symlink' if member.issym() else 'hardlink',linkname=member.linkname)
    return row


def restore_target(root,name):
    p=PurePosixPath(name)
    restore_need(name and not p.is_absolute() and '..' not in p.parts and str(p)==name,'safe runtime member path')
    restore_need(name in ('opt/cooptrack','work') or name.startswith(('opt/cooptrack/','work/')),'original runtime prefixes')
    target=root/name
    restore_need(not any(p.is_symlink() for p in target.parents),'no existing symlink parent')
    return target


def safe_runtime_members(path,all_members,duplicates,target_root=Path('/')):
    seen=set();payload=0;members={}
    with tarfile.open(path,'r|gz') as archive:
        for m in archive:
            name=m.name.rstrip('/');restore_need(name not in seen,'unique member within each archive');seen.add(name)
            target=restore_target(target_root,name)
            restore_need(m.isfile() or m.isdir() or m.issym() or m.islnk(),'ordinary runtime member type')
            if m.isdir():
                restore_need(not target.is_symlink() and (not target.exists() or target.is_dir()),'ordinary runtime directory')
                continue
            # This pre-scan happens before any archive extraction. It never
            # admits a file that already exists in the original container.
            restore_need(not target.exists() and not target.is_symlink(),'unknown existing runtime file')
            if m.issym() or m.islnk():
                link=m.linkname
                if not link.startswith('/'):
                    link=posixpath.join(posixpath.dirname(name),link) if m.issym() else link
                link=posixpath.normpath('/'+link.lstrip('/'))
                restore_need(link.startswith(('/opt/cooptrack/','/work/')),'runtime link stays within original roots')
            row=restore_signature(archive,m);members[name]=row
            if m.isfile():payload+=m.size
            if name in all_members:
                old=all_members[name]
                restore_need(old['signature']==row,'different-content/type/permission/ownership overlap rejected')
                duplicates.append(dict(path=name,first_archive=old['archive'],later_archive=path.name,
                    content_identical=True,complete_member_metadata_identical=True,
                    first=old['signature'],later=row))
            else:all_members[name]=dict(archive=path.name,signature=row)
    return dict(member_count=len(seen),regular_payload_bytes=payload),members


def runtime_duplicate_digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_restored_member(root,name,expected):
    path=restore_target(root,name);s=path.lstat()
    restore_need((s.st_mode&0o7777,s.st_uid,s.st_gid)==(expected['mode'],expected['uid'],expected['gid']),'restored mode/ownership')
    kind=expected['kind']
    if kind=='symlink':
        restore_need(stat.S_ISLNK(s.st_mode) and os.readlink(path)==expected['linkname'],'exact restored symlink')
    elif kind=='hardlink':
        restore_need(stat.S_ISREG(s.st_mode),'restored hardlink is ordinary')
        target=root/expected['linkname'].lstrip('/')
        restore_need(target.stat().st_dev==s.st_dev and target.stat().st_ino==s.st_ino,'exact restored hardlink target')
    else:
        restore_need(stat.S_ISREG(s.st_mode) and s.st_size==expected['bytes'],'restored regular file')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024**2),b''):h.update(b)
        restore_need(h.hexdigest()==expected['sha256'],'full restored file SHA')


def restore_verified_archive(path,members,owned,target_root=Path('/')):
    for name,row in members.items():
        target=restore_target(target_root,name)
        if name in owned:
            restore_need(owned[name]['signature']==row,'only this attempt exact owned duplicates')
            s=target.lstat()
            restore_need((s.st_dev,s.st_ino)==owned[name]['identity'],'same file created by this attempt')
            verify_restored_member(target_root,name,row)
        else:restore_need(not target.exists() and not target.is_symlink(),'unknown existing destination rejected')
    # The original extraction order and tar metadata semantics are unchanged.
    # Any overwritable file was just proved to be created by this attempt with
    # exactly the declared bytes, type, mode and ownership.
    subprocess.run(['tar','-xzf',str(path),'-C',str(target_root)],check=True)
    for name,row in members.items():
        verify_restored_member(target_root,name,row)
        s=(target_root/name).lstat()
        owned[name]=dict(signature=row,identity=(s.st_dev,s.st_ino))
