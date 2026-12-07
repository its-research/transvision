import os
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import sqlite3,json,hashlib,tempfile
from pathlib import Path
import original_oracle as old
import optimized_fresh as new

def fixture(path,catalog=False,bad=None):
 db=sqlite3.connect(path);p='pc1_' if catalog else ''
 db.execute('CREATE TABLE meta(k,v)')
 config=dict(process_noise=.01,ci_weight=.5,survival_per_second=.9,birth_score=.1,prune_score=.01,max_age_us=10000000)
 db.executemany('INSERT INTO meta VALUES(?,?)',[('config',json.dumps({'state':config})),('sequence_id',json.dumps('fixture'))])
 if catalog:
  db.execute('CREATE TABLE component_catalog(component)');db.execute('INSERT INTO component_catalog VALUES(1)')
 for table,fields in [('observations','i,raw'),('prefixes','h,parent,depth,choice,root,previous_root'),('potentials','i,p'),('states','h,payload')]:db.execute(f'CREATE TABLE {p}{table}({fields})')
 row=dict(state_us=0,node=dict(source_id='s',node_id='n',frame_id='f',information_us=0,arrival_us=0),mean=[0.]*9,covariance=old.np.eye(9).tolist(),score=.8,features=[0.]*138+[1.,0.,0.])
 db.execute(f'INSERT INTO {p}observations VALUES(?,?)',(0,json.dumps(row)));db.execute(f'INSERT INTO {p}prefixes VALUES(?,?,?,?,?,?)',('h',None,1,-1,0,None));db.execute(f'INSERT INTO {p}potentials VALUES(?,?)',(0,-1))
 state=old.fresh_history([row],config);state={k:v.tolist() if hasattr(v,'tolist') else v for k,v in state.items()}
 if bad=='state':state['mean'][0]=10
 db.execute(f'INSERT INTO {p}states VALUES(?,?)',('h',json.dumps(state)))
 pred=old.Kernel(db,1 if catalog else None).outputs('h',0,config,'fixture',0)
 pred=[{k:v.tolist() if hasattr(v,'tolist') else v for k,v in r.items()} for r in pred]
 if bad=='output':pred[0]['mean'][0]=10
 db.execute('CREATE TABLE events(ordinal,prediction,audit)')
 audit=dict(components=[dict(component=1,nodes=1,output_handle='h',expired_output_only=False)]) if catalog else dict(observation_count=1,output_handle='h')
 db.execute('INSERT INTO events VALUES(?,?,?)',(0,json.dumps(dict(box_reference_timestamp_us=0,decision_timestamp_us=0,predictions=pred)),json.dumps(audit)))
 db.commit();db.close();return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 checks=[]
 with tempfile.TemporaryDirectory() as tmp:
  for catalog in (False,True):
   for bad in (None,'state','output'):
    p=Path(tmp)/f'{catalog}-{bad}.sqlite';sha=fixture(p,catalog,bad);results=[]
    for module in (old,new):
     try:results.append(module.verify_database(p,sha))
     except AssertionError:results.append('rejected')
    assert results[0]==results[1]
    assert (results[0]=='rejected')==bool(bad)
    checks.append(dict(catalog=catalog,corruption=bad,identical=True))
 print(json.dumps(dict(checks=checks,original_tolerance=[old.ATOL,old.RTOL],full0002_rerun=False)))
if __name__=='__main__':main()
