import pathlib,json,hashlib,tarfile,zipfile,shutil,os,subprocess
stage=pathlib.Path(__file__).parent;b=json.loads((stage/'restore-input-binding.json').read_text());orig=b['original_native_binding']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024**2),b''):h.update(x)
 return h.hexdigest()
a=stage/'original-author-source.tar.gz';assert a.stat().st_size==b['archive']['archive_bytes'] and sha(a)==b['archive']['archive_sha256']
root=pathlib.Path(orig['original_feature_root']).parent;root.mkdir(exist_ok=False)
source=root/'author-source';source.mkdir()
with tarfile.open(a) as t:
 members=t.getmembers();assert len({m.name for m in members})==len(members)
 for m in members:
  assert not pathlib.PurePosixPath(m.name).is_absolute() and '..' not in pathlib.PurePosixPath(m.name).parts
  if m.issym():
   name=str(pathlib.PurePosixPath(m.name).relative_to('DMSTrack'));r=orig['original_source_files'][name];assert r['mode']=='120000' and hashlib.sha256(os.fsencode(m.linkname)).hexdigest()==r['sha256']
  else:assert m.isfile() or m.isdir()
 t.extractall(source,members=[m for m in members if not m.issym()],filter='data')
 for m in members:
  if m.issym():p=source/m.name;p.parent.mkdir(exist_ok=True,parents=True);p.symlink_to(m.linkname)
checkout=pathlib.Path(orig['author_source']);assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==orig['author_commit']
for name,r in orig['original_source_files'].items():
 p=checkout/name;h=hashlib.sha256(os.fsencode(os.readlink(p))).hexdigest() if r['mode']=='120000' else sha(p);assert h==r['sha256']
(stage/'restored-author-source-full-SHA-admission.json').write_text(json.dumps({'author_commit':orig['author_commit'],'all_original_source_files_SHA_match':True,'science_started':False}))
