"""Experimental reference for positive-size fallback controls. No tracker or candidate imports."""
import numpy as np
def fit(x, A, y, B, w):
    # Minimise the weighted, whitened residuals in log-size coordinates.
    def whiten(mean,cov,weight):
        transformed=np.array(mean,dtype=float,copy=True)
        dims=transformed[3:6].copy();assert (dims>0).all()
        transformed[3:6]=np.log(dims)
        scale=np.r_[np.ones(3),1./dims,np.ones(3)]
        L=np.linalg.cholesky(np.multiply.outer(scale,scale)*cov)
        M=np.linalg.solve(L,np.eye(9))*np.sqrt(weight)
        return M,M@transformed
    U,b=whiten(x,A,w);V,c=whiten(y,B,1-w)
    Q,R=np.linalg.qr(np.vstack([U,V]),mode='reduced')
    m=np.linalg.solve(R,Q.T@np.r_[b,c])
    Rinv=np.linalg.solve(R,np.eye(9))
    m[3:6]=np.exp(m[3:6])
    J=np.diag(np.r_[np.ones(3),m[3:6],np.ones(3)])
    S=J@Rinv;cov=S@S.T
    return m,cov
def controls(inputs,claimed):
    x=np.array(inputs['left_mean']);y=np.array(inputs['right_mean']);w=inputs['weight'];A=np.array(inputs['left_covariance']);B=np.array(inputs['right_covariance']);y[6]=x[6]+(y[6]-x[6]+np.pi)%(2*np.pi)-np.pi
    m,S=fit(x,A,y,B,w);eig=np.linalg.eigvalsh(S).min()
    np.testing.assert_allclose(m[3:6],claimed['candidate_dimensions'],rtol=1e-8,atol=1e-8);np.testing.assert_allclose(eig,claimed['candidate_cov_min_eigenvalue'],rtol=1e-8,atol=1e-8)
    # Metres to centimetres for length/width/height with matching uncertainty units.
    D=np.diag([1,1,1,100,100,100,1,1,1])
    n,T=fit(D@x,D@A@D,D@y,D@B@D,w);np.testing.assert_allclose(n,D@m,atol=1e-8,rtol=1e-8);np.testing.assert_allclose(T,D@S@D,atol=1e-8,rtol=1e-8)
    n,T=fit(y,B,x,A,1-w);np.testing.assert_allclose(n,m,atol=1e-8,rtol=1e-8);np.testing.assert_allclose(T,S,atol=1e-8,rtol=1e-8)
    for t in (0.,.5,1.):
        n,T=fit(x,A,x,A,t);np.testing.assert_allclose(n,x,atol=1e-8,rtol=1e-8);np.testing.assert_allclose(T,A,atol=1e-8,rtol=1e-8)
    return dict(dimensions=m[3:6].tolist(),min_eigenvalue=float(eig),metre_centimetre_equivalent=True,swap_equivalent=True,equal_input_equivalent=True,formal_acceptance=False)

from pathlib import Path
import hashlib,json,tempfile,tarfile
import requests
from urllib.parse import urlsplit
from clearml import Task
from clearml.backend_api.session import Session
def download(i,k,out):
 a=Task.get_task(task_id=i).artifacts[k];assert urlsplit(a.url)[:2]==('http','10.100.34.118:8081')
 with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as res,out.open('xb') as f:
  res.raise_for_status();digest=hashlib.sha256()
  for b in res.iter_content(1048576):
   assert f.tell()+len(b)<=a.size;f.write(b);digest.update(b)
 assert out.stat().st_size==a.size and digest.hexdigest()==a.hash
 return a.hash
def run():
 t=Task.init();reports={}
 with tempfile.TemporaryDirectory(prefix='v2v-ci-independent-') as temp:
  d=Path(temp)
  for n in [34,43]:
   name='unit34-log-dimensions-sample' if n==34 else 'unit43-frozen-sample'
   claim=d/('%d-claim.json'%n);pin=download('67175ab3dbe149a59d77606a8b710e8e',name,claim);claimed=json.loads(claim.read_bytes())
   if n==34:
    p=d/'fusion-log';h=download('d3ccb6d76f2a4b5e892e910a334180d5','unit34-event47-fusion-log',p)
    assert h=='fbbc41d0f3ff9b7495cec1b375be7bf4a3250a1d7477c06077666ed14d5752e7'
    z=next(r['state_guard_fusion_inputs'] for r in map(json.loads,p.read_bytes().splitlines()) if 'state_guard_fusion_inputs' in r)
   else:
    p=d/'gpu-input.json';h=download('67175ab3dbe149a59d77606a8b710e8e','unit43-frozen-first-invalid-CI.json',p);z=json.loads(p.read_bytes())
   assert claimed['unit']==n and claimed['formal_acceptance'] is False and claimed['frozen_length']<0
   v=controls(z,claimed);reports[str(n)]={**v,'input_sha256':h,'claim_sha256':pin}
  import sqlite3
  from contextlib import closing
  src='67175ab3dbe149a59d77606a8b710e8e'
  arc=d/'event43.tar.gz';term=d/'event43.json'
  assert download(src,'unit43-candidate-event47',arc)=='ef85d8018bc61d93d55cc0bcdd72d7042415323f9f9e7853fe5e3be43431dac5'
  download(src,'unit43-candidate-terminal.json',term);info=json.loads(term.read_bytes())
  assert info['outcome']=='committed_event47' and info['previous_47_unchanged']
  db=d/'event43.sqlite'
  with tarfile.open(arc) as tar:
   m=tar.getmember('diagnostic-copy.sqlite');assert m.isfile()
   import shutil
   with tar.extractfile(m) as inp,db.open('xb') as out:shutil.copyfileobj(inp,out,1048576)
   preds=tar.extractfile(tar.getmember('prediction.json')).read();audit=tar.extractfile(tar.getmember('audit.json')).read()
  with db.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['database_copy_sha256']
  h=hashlib.sha256()
  with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as con:
   assert con.execute('pragma quick_check').fetchall()==[('ok',)]
   assert con.execute('select count(*),max(ordinal) from events').fetchone()==(48,47)
   for idx,(ordinal,event,req,pred,ab) in enumerate(con.execute('select ordinal,event_id,request,prediction,audit from events where ordinal <47 order by ordinal')):
    assert idx==ordinal
    for f in (event,req,pred,ab):
     blob=f.encode() if isinstance(f,str) else f
     h.update(len(blob).to_bytes(8,'big'));h.update(blob)
   assert h.hexdigest()=='72e67bb38df717d4bdb0b48ca9889b986ea3167cdcc41e05a6f516f2db659735'
   assert con.execute('select event_id,prediction,audit from events where ordinal=47').fetchone()==(info['event_id'],preds,audit)
  reports['43']['event47_checkpoint_independently_read_back']=True
  reports['43']['preceding_history_sha256']=h.hexdigest()
  r=d/'independent-ci-regressions.json';r.write_text(json.dumps(dict(reports=reports,mathematical_method='whitened weighted least squares with QR',formal_acceptance=False),indent=2))
  assert t.upload_artifact('unit34-43-independent-CI-controls',r,wait_on_upload=True);print(r.read_text(),flush=True)
if __name__=='__main__':run()

