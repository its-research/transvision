from pathlib import Path
import json,hashlib,argparse,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);args=parser.parse_args()
root=Path(__file__).resolve().parent.parent;p=root/'M3-seed2027-sealed-stream-difference-20261012.json';d=json.loads(p.read_text());q=root/'M3-seed2027-earliest-source-record-divergence-current.json';s=json.loads(q.read_text())
fig,axes=plt.subplots(2,1,figsize=(9,5.5),layout='constrained')
x=[r['line'] for r in d['different_frames']]
axes[0].scatter(x,[1]*len(x),s=8,color='#365b8c');axes[0].set(xlabel='Prediction stream row',yticks=[1],yticklabels=['Commit differs'],title='M3 seed 2027: 207 frame records differ in the commit chain')
axes[0].set_xlim(0,3317);axes[0].grid(axis='x',alpha=.2)
rows=s['source_record_differences'];axes[1].bar([str(r['raw_index']) for r in rows],[r['absolute_difference'] for r in rows],color='#b75c41');axes[1].set(xlabel='Vehicle source-record raw index (sequence 0003, frame 000870)',ylabel='Absolute yaw difference (rad)',title='Five first-frame source yaw differences: one floating-point step each')
fig.suptitle('Strict byte replay failure — historical runtime cause unproven',fontsize=12)
out=args.output or root/'M3-seed2027-case-figure-20261012';out.mkdir(exist_ok=True)
for ext in ['png','pdf']:fig.savefig(out/('case.'+ext),dpi=180)
record={'inputs':[{'path':str(f.resolve()),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in [p,q]],'total_frames':3316,'prediction_numeric_leaf_differences':2,'hash_chain_different_frames':207,'scope':'sealed-output reproducibility case; not tracking quality or causal recovery benefit','strict_replay_pass':False,'historical_runtime_cause_proven':False,'figure_files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.suffix in ['.png','.pdf']}}
e=root/'M3-seed2027-controlled-dispatch-revalidation-20261012.json'
record.update(plot_source={'path':str(Path(__file__).resolve()),'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},controlled_evidence={'path':str(e),'sha256':hashlib.sha256(e.read_bytes()).hexdigest()},reproduction_python=sys.executable,caption='M3 seed2027 fails strict byte replay. Across 3316 sealed prediction-frame records, two mean components differ, while commit differences propagate through 207 records. The first diagnostic frame has five vehicle-source yaw differences, each one representable floating-point step. A preserved controlled NumPy 1.26.4 probe reproduces first/replay yaw bytes with AVX512F enabled/disabled respectively. Original producer CPU dispatch was not recorded sufficiently to establish the historical trigger. No rounding, tolerance relaxation or failed-run replacement is used.',render_visually_inspected=False)
(out/'figure-evidence.json').write_text(json.dumps(record,indent=2)+'\n');print(out.resolve())
