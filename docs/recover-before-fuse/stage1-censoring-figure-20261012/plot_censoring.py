from pathlib import Path
import json,hashlib,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
source=BASE.parent/'stage1-observed-error-censoring-contract-bound-readback-v2-20261012.json'
data=json.loads(source.read_bytes());rows=data['runs'];assert len(rows)==13
for r in rows:
 assert r['sealed_episode_byte_binding_verified'] is True
 assert r['right_censored_fraction']==r['right_censored']/r['episodes']
fig,ax=plt.subplots(figsize=(10,6.8),layout='constrained');y=list(range(len(rows)));values=[100*r['right_censored_fraction'] for r in rows]
colors=['#a24e3e' if not r['strict_replay_pass'] else '#376287' for r in rows]
ax.barh(y,values,color=colors,height=.65)
ax.set(yticks=y,yticklabels=[r['run_id']+(' *' if not r['strict_replay_pass'] else '') for r in rows],xlim=(0,110),xlabel='Right-censored episodes (%)',title='Observed error episodes: censoring prevents complete duration claims')
ax.invert_yaxis();ax.set_xticks([0,25,50,75,100]);ax.grid(axis='x',alpha=.2)
for i,r in enumerate(rows):ax.text(values[i]+.6,i,f"{r['right_censored']}/{r['episodes']}",va='center',fontsize=9)
fig.get_layout_engine().set(rect=(0,.065,1,.935))
fig.text(.5,.015,'* M3 seed 2027 retains its strict byte replay failure. These are observable episode records, not physical identity or causal recovery.',ha='center',fontsize=8)
for ext in ['png','pdf']:fig.savefig(BASE/f'censoring.{ext}',dpi=180)
record={'source_path':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'plot_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'python':sys.executable,'runs':len(rows),'minimum_censoring_fraction':min(r['right_censored_fraction'] for r in rows),'maximum_censoring_fraction':max(r['right_censored_fraction'] for r in rows),'figure_sha256':{ext:hashlib.sha256((BASE/f'censoring.{ext}').read_bytes()).hexdigest() for ext in ['png','pdf']},'caption':'Right censoring affects most observable error episodes in all thirteen configurations. Counts are shown individually by seed; M1 is deterministic. M3 seed2027 retains strict byte replay failure and is not promoted to accepted reproducibility. Complete error-duration distributions and physical causal recovery are not established.','E_complete':False,'K_complete':False,'visually_inspected':False}
(BASE/'figure-evidence.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
