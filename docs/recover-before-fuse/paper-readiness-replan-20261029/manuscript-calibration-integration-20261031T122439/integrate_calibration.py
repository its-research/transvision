from pathlib import Path
import json,hashlib,shutil,datetime
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');old=P/'manuscript-recovery-provenance-integration-20261031T112447';source=P/'existing-calibration-components-reconciled-20261031T121457';D=P/('manuscript-calibration-integration-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S'));D.mkdir();shutil.copy2(__file__,D/'integrate_calibration.py')
def ref(p):
 p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
index=json.loads((source/'complete-component-readback.json').read_bytes());assert index['all_six_current_frontend_calibration_parameters_SHA_match'] and not index['full_K_accepted'];table=json.loads((source/'existing-diagnostic-table.json').read_bytes())['rows'];assert len(table)==45
shutil.copytree(old/'review',D/'review');out=D/'review/evidence/calibration';out.mkdir()
for name in ['complete-component-readback.json','existing-diagnostic-table.json','existing-calibration-evidence.md']:shutil.copy2(source/name,out/name)
for d in index['datasets']:
 for key in ['original_analysis','independent_statistical_audit']:
  pin=d[key];assert ref(pin['path'])==pin;shutil.copy2(pin['path'],out/(d['dataset']+'-'+Path(pin['path']).name))
side={'both-sides':'Both','vehicle-side':'Vehicle','infrastructure-side':'Infrastructure'}

def tex_table(rows,caption,label):
 lines=[r'\begin{center}',r'\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.06}',r'\begin{tabular}{llrrr}',r'\toprule',r'Side / class & Metric & Raw mean $\pm s$ & Calibrated mean $\pm s$ & Paired $\Delta$ 95\% CI\\',r'\midrule']
 for r in rows:
  lo,hi=r['paired_sequence_cluster_95pct_CI'];scope=side[r['side']]+(' / '+r['class_scope'] if r['dataset']=='spd' else ' / vehicle');metric=r['metric'].upper()
  lines.append(f"{scope} & {metric} & ${r['raw_seed_mean']:.6f}\\pm{r['raw_seed_sample_std']:.6f}$ & ${r['calibrated_seed_mean']:.6f}\\pm{r['calibrated_seed_sample_std']:.6f}$ & $[{lo:.6f},{hi:.6f}]$"+r'\\')
 lines += [r'\bottomrule',r'\end{tabular}',r'\end{center}',r'\noindent\textbf{'+label+'.} '+caption,r'\par\medskip']
 return '\n'.join(lines)
spd=[r for r in table if r['dataset']=='spd'];v=[r for r in table if r['dataset']=='v2v4real']
fragment=r'''
\onecolumn
\section{Frozen Candidate-Existence Calibration Diagnostics}
\label{sec:existing-candidate-calibration}
\noindent\textbf{Scope.} These are existing binary candidate-existence diagnostics, not calibration of a joint identity posterior, a TV/recovery certificate, or native tracking metrics. Parameters are fitted on frozen train inputs and unchanged here. SPD val is seen and exploratory. V2V4Real official test has known train/test content overlap; these diagnostics do not establish independent generalization. The separate rigid-pose and native-metric admission gates remain unresolved and are not bypassed.

\noindent\textbf{Protocol.} Three seeds (1337, 2027, 3407); ten fixed equal-width probability bins. The reported mean and sample standard deviation $s$ are across seeds, not pooled candidates. Intervals are for calibrated minus raw scores using 10,000 paired sequence-cluster resamples with seed 1337 and the same sequence draws across seeds, sides and score types. Matching preserves frozen raw-score order, same class and strict XY distance below 2\,m with one-to-one matches per source frame. SPD retains original converted-GT order. Candidates follow the original raw-score threshold 0.05 and all-class top-64 policy. NLL uses natural logarithms. All subgroup rows and intervals crossing zero are retained; aggregate improvement is not claimed for every subgroup.

\noindent\textbf{Coverage and source.} SPD has 21 sequences and 7,189 source frames per seed, with 162,526 / 162,663 / 161,220 selected candidates. V2V4Real has all nine official-test sequences, 1,993 paired frames (3,986 source frames) per seed, and 695,319 candidates across three seeds. Original scalar/vector matching, probability checks and independent statistical aggregation audits are preserved. Current calibration-parameter bytes match the six current frontend registrations. This manuscript update copies the audited result scalars without refitting, rematching or rerunning bootstrap. Full-precision tables, original reports and SHA receipts are included in the review package; raw detector/GT corpora and offline arrays remain separately pinned external assets.

\small
'''
for metric in ['brier','nll']:
 fragment+=tex_table([r for r in spd if r['metric']==metric], 'SPD seen-val exploratory diagnostics; all sides and three original classes are retained. Lower values are better. Six decimal places are shown; the machine-readable table preserves original precision.', 'Table C'+('1' if metric=='brier' else '2'))+'\n'
fragment+=r'\clearpage'+'\n'
fragment+=tex_table([r for r in spd if r['metric']=='ece'],'SPD seen-val exploratory expected calibration error. These values describe candidate existence, not identity-posterior correctness.','Table C3')+'\n'
fragment+=tex_table(v,'V2V4Real official-test merged-vehicle diagnostics. Known train/test content overlap precludes an independent generalization claim. Lower values are better; the separate native evaluation gates are unchanged.','Table C4')+'\n'
fragment+=r'''\noindent\textbf{Claim boundary.} These rows can support a limited statement about the frozen binary-existence diagnostic. They do not close the A--K campaign, validate learned-priority training, identify a causal recovery gain, establish a joint-posterior quality bound, or substitute for the required complete-method, same-resource and native tracking comparisons. Calibration candidate/label definitions and subgroup coverage must stay attached whenever a row is reused.
\normalsize
'''
(D/'calibration-fragment.tex').write_text(fragment)
f=D/'review/latex/supplement.tex';text=f.read_text();assert text.count(r'\end{document}')==1;f.write_text(text.replace(r'\end{document}',fragment+'\n'+r'\end{document}'))
for name in ['main.tex','main.pdf']:
 assert ref(old/'review/latex'/name)['sha256']==ref(D/'review/latex'/name)['sha256']
write(D/'calibration-manuscript-source-binding.json',dict(kind='existing_calibration_manuscript_source_integration_v1',at=datetime.datetime.now().astimezone().isoformat(),previous_supplement=ref(old/'review/latex/supplement.tex'),current_supplement=ref(f),component_index=ref(source/'complete-component-readback.json'),full_precision_table=ref(source/'existing-diagnostic-table.json'),fragment=ref(D/'calibration-fragment.tex'),table_rows=45,main_tex_and_PDF_original_bytes_unchanged=True,old_supplement_preserved=True,new_numerical_execution=False,original_raw_corpora_and_npz_external_pins_only=True,full_A_K_complete=False))
(P/'current-calibration-manuscript-path.txt').write_text(str(D)+'\n')
print(json.dumps({'directory':str(D),'source':ref(f),'table_rows':45}))
