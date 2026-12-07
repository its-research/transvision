"""Exercise the actual relay HTTP-body AST with bounded in-memory responses."""
from pathlib import Path
import ast,hashlib,io,json,types,urllib.request
P=Path(__file__).resolve().parent
source=P/'relay_original_rank4_to_external_once.py';tree=ast.parse(source.read_text());remote=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id=='REMOTE' for z in n.targets)))
t=ast.parse(remote);start=next(i for i,n in enumerate(t.body) if isinstance(n,ast.ClassDef) and n.name=='NoRedirect');body=ast.Module(body=t.body[start:],type_ignores=[]);code=compile(body,'<unchanged-production-HTTP-body-AST>','exec')
payload=b'full original archive fixture\0\xff'*41;digest=hashlib.sha256(payload).hexdigest()
def run(data,status=200,length=None,encoding='identity',expected_sha=digest):
 class Response:
  def __init__(self):self.status=status;self.headers={'Content-Length':str(len(payload) if length is None else length),'Content-Encoding':encoding};self.body=io.BytesIO(data)
  def read(self,n):return self.body.read(n)
  def __enter__(self):return self
  def __exit__(self,*args):return False
 response=Response();output=io.BytesIO();errors=io.StringIO()
 request=types.SimpleNamespace(HTTPRedirectHandler=urllib.request.HTTPRedirectHandler,ProxyHandler=urllib.request.ProxyHandler,Request=lambda *a,**k:None,build_opener=lambda *a:types.SimpleNamespace(open=lambda *a,**k:response))
 ns={'urllib':types.SimpleNamespace(request=request),'p':{'url':'http://10.100.34.118:8081/fixture','headers':{'Authorization':'fixture-only'},'bytes':len(payload),'sha256':expected_sha},'hashlib':hashlib,'json':json,'sys':types.SimpleNamespace(stdout=types.SimpleNamespace(buffer=output),stderr=errors)}
 try:exec(code,ns);exitcode=0
 except SystemExit as e:exitcode=e.code
 rows=[json.loads(x) for x in errors.getvalue().splitlines()];return exitcode,output.getvalue(),rows
cases=[]
r=run(payload);assert r[0]==0 and r[1]==payload and r[2][-1]['phase']=='relay_original_archive_complete';cases.append('exact full byte SHA accepted')
for name,kwargs in [('truncated',{'data':payload[:-1]}),('extra bytes',{'data':payload+b'x'}),('same length corrupt',{'data':bytes([payload[0]^1])+payload[1:]}),('wrong registered SHA',{'data':payload,'expected_sha':'0'*64}),('wrong content length',{'data':payload,'length':len(payload)+1}),('non200',{'data':payload,'status':302}),('encoded body',{'data':payload,'encoding':'gzip'})]:
 r=run(**kwargs);assert r[0]==1 and r[2][-1]['phase']=='relay_failed_preserved' and not any(z['phase']=='relay_original_archive_complete' for z in r[2]);cases.append(name+' rejected')
record={'production_entry_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'actual_HTTP_body_AST_sha256':hashlib.sha256(ast.dump(body,include_attributes=False).encode()).hexdigest(),'checks_passed':len(cases),'checks':cases,'network_contacted':False,'original_archive_readback_proven':False,'scientific_acceptance':False}
out=P/'rank4-relay-integrity-control-checks.json';assert not out.exists();out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
