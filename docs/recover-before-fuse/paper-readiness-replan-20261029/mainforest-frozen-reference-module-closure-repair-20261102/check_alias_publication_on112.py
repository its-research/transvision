from pathlib import Path
import importlib.util,json,hashlib,ast,io,copy,tempfile,os
root=Path(__file__).absolute().parent;source=root/'publish_alias_package_remote.py'
spec=importlib.util.spec_from_file_location('publication_worker',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
entry=m.sha(source);grant=dict(approved=True,scope='mainforest2027_reference_alias_package_publication_once',entry_SHA256=entry,bytes=m.SIZE,sha256=m.SHA,destination=m.HOST,maximum_attempts=1,automatic_retry=False,Mac_computation_allowed=False,experiment_execution_allowed=False,source_deletion_allowed=False)
m.authority(grant,entry);checks=['accept matching synthetic grant; no actual publication authorization']
for key,val in [('approved',False),('scope','other'),('entry_SHA256','0'*64),('bytes',1),('sha256','0'*64),('destination','http://other'),('maximum_attempts',True),('maximum_attempts',2),('automatic_retry',True),('Mac_computation_allowed',True),('experiment_execution_allowed',True),('source_deletion_allowed',True)]:
 bad=dict(grant);bad[key]=val
 try:m.authority(bad,entry)
 except AssertionError:checks.append('reject authority '+key+':'+str(val))
 else:raise AssertionError('bad grant accepted')
payload=m.PACKAGE.read_bytes();assert len(payload)==m.SIZE and hashlib.sha256(payload).hexdigest()==m.SHA;checks.append('actual frozen alias package complete SHA verified')
task='a'*32
for bad in ['','../escape','g'*32,'a'*31,'a'*33,'https://other']:
 try:m.object_path(bad)
 except AssertionError:checks.append('reject malformed Task path '+bad)
 else:raise AssertionError('bad object path accepted')
class Response:
 def __init__(self,data=payload,status=200,encoding='identity'):
  self.status_code=status;self.headers={'Content-Encoding':encoding};self.raw=io.BytesIO(data)
 def __enter__(self):return self
 def __exit__(self,*args):pass
for mode in ['valid','upload_error','upload_redirect','get_redirect','get_error','encoding','short','long','same_size_tamper','source_mutation']:
 calls=[]
 with tempfile.TemporaryDirectory(prefix='rbf-publication-fixture-') as directory:
  path=Path(directory)/'package';path.write_bytes(payload)
  def post(url,**kw):
   calls.append('POST');assert url==m.HOST and kw['allow_redirects'] is False and kw['timeout']==(15,120)
   files=kw['files'];key=m.object_path(task);assert set(files)=={key} and files[key][0]==key and files[key][2]=='application/gzip'
   assert files[key][1].read()==payload
   if mode=='source_mutation':os.utime(path,ns=(path.stat().st_atime_ns,path.stat().st_mtime_ns+1000000000))
   return Response(status=500 if mode=='upload_error' else 302 if mode=='upload_redirect' else 200)
  def get(url,**kw):
   calls.append('GET');assert url==m.HOST+'/'+m.object_path(task) and kw['stream'] is True and kw['allow_redirects'] is False and kw['headers']['Accept-Encoding']=='identity'
   data=payload
   if mode=='short':data=payload[:-1]
   if mode=='long':data=payload+b'x'
   if mode=='same_size_tamper':data=bytes([payload[0]^1])+payload[1:]
   return Response(data,status=302 if mode=='get_redirect' else 500 if mode=='get_error' else 200,encoding='gzip' if mode=='encoding' else 'identity')
  try:proof=m.publish(path,task,{'Authorization':'synthetic-test-token'},post,get)
  except AssertionError:
   assert mode!='valid';checks.append('reject mocked HTTP case '+mode)
   if mode in ('upload_error','upload_redirect'):assert calls==['POST']
  else:
   assert mode=='valid' and proof['full_byte_SHA_readback_passed'] is True and calls==['POST','GET'];checks.append('mocked exact multipart upload and complete readback passed')
controller=root/'publish_alias_package_once.py';tree=ast.parse(controller.read_bytes())
imports=[ast.unparse(n) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))]
assert not any(any(x in n for x in ['hashlib','tarfile','numpy','torch']) for n in imports);checks.append('Mac controller no SHA/archive/numerical library imports')
s=controller.read_text();assert s.index("pre=remote('preflight'")<s.index('Task.create(');checks.append('remote source/grant preflight precedes Task creation')
assert s.index("row['full_byte_SHA_readback_passed'] is True")<s.index('task._add_artifacts(');checks.append('complete remote SHA precedes artifact registration')
assert "task.upload_artifact" not in s and 'Task.enqueue' not in s and 'mark_stopped' not in s;checks.append('Mac no payload SDK upload, experiment enqueue or task stopping')
for f in (source,controller):compile(f.read_bytes(),str(f),'exec')
report=dict(checks=checks,count=len(checks),worker_bytes=source.stat().st_size,worker_SHA256=entry,controller_bytes=controller.stat().st_size,controller_SHA256=m.sha(controller),actual_HTTP_uploads=0,actual_HTTP_downloads=0,actual_Task_created=False,actual_publication_authorization_received=False,full46_numeric_acceptance=False)
(root/'software-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
