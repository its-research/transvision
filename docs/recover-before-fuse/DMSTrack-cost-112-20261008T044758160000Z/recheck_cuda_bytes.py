import pathlib,json,hashlib,datetime,shutil
stage=pathlib.Path(__file__).parent;p=stage/'all-public-runtime-extracted-files-byte-readback.json';data=json.loads(p.read_text());assert data['all9775_members_exact'] and len(data['all_files'])==9775
for row in data['all_files']:
 f=pathlib.Path(row['path']);assert f.stat().st_size==row['bytes'];h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(8*1024**2),b''):h.update(b)
 assert h.hexdigest()==row['sha256'],str(f)
dest=pathlib.Path('/home/lbin/Desktop/rbf-native-public-methods/DMSTrack-original-Py37-CUDA113-runtime-prefix-suffix-20261007T081554487481Z');dest.mkdir(exist_ok=False);shutil.copyfile(p,dest/p.name)
(stage/'current-runtime-all9775-SHA-requalification.json').write_text(json.dumps({'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'all9775_current_files_SHA_match':True,'science_started':False}))
