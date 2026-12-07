"""Independent full-cache column-vector world-state and covariance audit."""
import json,hashlib,io,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from transvision.models.event_track_v2x.tracking_v2 import physical_world
ROOT=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
def pin(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;return b
results=[]
for split in ['train','official_test']:
 for seed in [1337,2027,3407]:
  root=ROOT/f'{split}-seed{seed}';receipt=json.loads((root/'cache-raw-bridge-receipt.json').read_bytes());m=json.loads(pin(root/'cache/manifest.json',receipt['cache_sha256']));count=0;maximum=0.;max_cov=0.
  for f in m['frames']:
   meta=json.loads(pin(root/'cache'/f['metadata']['path'],f['metadata']['sha256']))
   with np.load(io.BytesIO(pin(root/'cache'/f['arrays']['path'],f['arrays']['sha256'])),allow_pickle=False) as z:s=z['states'].copy();c=z['covariances'].copy()
   frame=SimpleNamespace(states=s,covariances=c,metadata=meta);n=len(s);R=np.asarray(meta['lidar_to_world_row_rotation'],float).T;t=np.array(meta['lidar_to_world_translation']);base=np.asarray(s,float).copy();base[:,3]=s[:,4];base[:,4]=s[:,3];angle=-s[:,6]-math.pi/2;direction=np.stack([np.cos(angle),np.sin(angle),np.zeros(n)],1);rot=(R@direction.T).T;base[:,:3]=(R@s[:,:3].T).T+t;base[:,6]=np.arctan2(rot[:,1],rot[:,0]);base[:,7:9]=(R[:2,:2]@s[:,7:9].T).T
   jac=np.broadcast_to(np.eye(9),(n,9,9)).copy();jac[:,:3,:3]=R;jac[:,3:5,3:5]=[[0,1],[1,0]];jac[:,7:9,7:9]=R[:2,:2]
   # Differentiate the atan2 heading map directly wrt original legacy yaw.
   deriv=(R@np.stack([np.sin(angle),-np.cos(angle),np.zeros(n)],1).T).T;jac[:,6,6]=(rot[:,0]*deriv[:,1]-rot[:,1]*deriv[:,0])/(rot[:,0]**2+rot[:,1]**2)
   cov=np.einsum('nij,njk,nlk->nil',jac,c,jac)
   for delta in [0.,.2]:
    expected=base.copy();expected[:,0]+=delta*base[:,7];expected[:,1]+=delta*base[:,8];F=np.eye(9);F[0,7]=delta;F[1,8]=delta;ec=F@cov@F.T+np.eye(9)*.1*abs(delta);actual,ac=physical_world(frame,np.arange(n),meta['box_reference_timestamp_us']+int(delta*1e6));assert np.allclose(actual,expected,atol=1e-4,rtol=1e-4) and np.allclose(ac,ec,atol=1e-4,rtol=1e-4)
    if n:maximum=max(maximum,float(np.max(np.abs(actual-expected))));max_cov=max(max_cov,float(np.max(np.abs(ac-ec))))
   count+=n
  assert count==m['detection_count'];v=dict(seed=seed,split=split,frames=len(m['frames']),detections=count,max_state_error=maximum,max_covariance_error=max_cov);results.append(v);print(json.dumps(v),flush=True)
out=Path(__file__).with_name('world-state-full-numeric-readback-20261012.json');assert not out.exists();out.write_text(json.dumps(dict(status='passed',cohorts=results,atol=1e-4,rtol=1e-4,propagation_seconds=[0,.2],scope='all cached states and covariance transformation using independent column-vector algebra; original detector and physical model correctness not established',tracking_accepted=False),indent=2)+'\n')
