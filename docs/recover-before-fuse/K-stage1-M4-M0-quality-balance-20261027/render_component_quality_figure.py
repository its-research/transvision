"""Standalone source-bound scientific figure. No metrics or statistical estimates computed."""
from pathlib import Path
import datetime,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,StrMethodFormatter
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
D=P.parent
TABLE=D/'K-stage1-component-table-20261027/stage1-thirteen-config-bound-component-table.json'
READBACK=P/'source-and-quality-balance-full-readback.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 proof=json.loads(READBACK.read_bytes());balance=json.loads(Path(proof['report_path']).read_bytes());assert sha(proof['report_path'])==proof['report_sha256'];assert sha(TABLE)==balance['source_table']['sha256']
 table=json.loads(TABLE.read_bytes());rows={(r['method'],r['seed']):r for r in table['rows'] if r['method'] in ['M0','M4']};assert len(rows)==6
 for r in rows.values():assert r['strict_replay_pass'] and r['frames']==3316 and r['sequences']==21
 metrics=[('HOTA','HOTA (%) ↑',100),('AssA','AssA (%) ↑',100),('DetA','DetA (%) ↑',100),('IDF1','IDF1 (%) ↑',100),('AMOTA','AMOTA (%) ↑',100),('AMOTP_m','AMOTP (m) ↓',1),('nusc_FP','FP ↓',1),('nusc_FN','FN ↓',1),('nusc_IDS','IDS ↓',1),('nusc_Frag','Frag ↓',1)]
 colors={1337:'#286AA6',2027:'#B36B21',3407:'#6E7934'};markers={1337:'o',2027:'s',3407:'^'};seeds=[1337,2027,3407]
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelcolor':'#30343B','text.color':'#20242C','axes.edgecolor':'#A0A5AD','xtick.color':'#30343B','ytick.color':'#30343B','svg.fonttype':'none','savefig.facecolor':'white','axes.unicode_minus':True})
 fig,axes=plt.subplots(2,5,figsize=(16,7.8));fig.subplots_adjust(left=.055,right=.985,bottom=.22,top=.79,hspace=.43,wspace=.38)
 fig.text(.055,.955,'SPD validation: M0–M4 residual birth-score control',fontsize=20,weight='bold',ha='left')
 fig.text(.055,.908,'21 sequences · 3,316 frames per seed · all ten original metrics',fontsize=12,ha='left',color='#545C69')
 legend=[Line2D([0],[0],color=colors[s],marker=markers[s],lw=1.5,markersize=6,label=f'Seed {s}') for s in seeds];fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.048,.885),frameon=False,ncol=3,handlelength=2.2,columnspacing=2.4)
 chart_rows=[]
 for ax,(key,title,scale) in zip(axes.flat,metrics):
  values=[]
  for seed in seeds:
   raw=[rows[m,seed]['values_original_raw_units'][key] for m in ['M0','M4']];display=[v*scale for v in raw];values+=display
   line,=ax.plot([0,1],display,color=colors[seed],marker=markers[seed],lw=1.45,markersize=5.6,alpha=.95)
   assert list(line.get_ydata())==display
   for method,rv,dv in zip(['M0','M4'],raw,display):chart_rows.append({'metric':key,'seed':seed,'method':method,'original_value':rv,'display_value':dv,'scale':scale})
  spread=max(values)-min(values);pad=max(spread*.24,max(abs(v) for v in values)*.0002,1e-8);ax.set_ylim(min(values)-pad,max(values)+pad);ax.set_xlim(-.2,1.2);ax.set_xticks([0,1],['M0','M4']);ax.set_title(title,loc='left',pad=10,weight='bold');ax.yaxis.set_major_locator(MaxNLocator(nbins=4));ax.grid(axis='y',color='#E2E6EB',lw=.7);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False);ax.tick_params(axis='both',length=0,pad=6)
  ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}' if key.startswith('nusc_') else '{x:.4f}' if key=='AMOTP_m' else '{x:.1f}'))
 fig.text(.055,.14,'Scope: seen/exploratory SPD validation; complete-cohort results for the fixed residual birth-score contrast.',fontsize=10,color='#505864')
 fig.text(.055,.105,"FP/FN/IDS/Frag use each run’s original max-MOTA recall threshold; the thresholds differ across runs.",fontsize=10,color='#505864')
 fig.text(.055,.07,'Independent panel y-scales. Paired seed observations, no confidence intervals shown. Full A–K acceptance remains open.',fontsize=10,color='#505864')
 outputs=[]
 for extension in ['png','svg']:
  path=P/('SPD-M0-M4-ten-metric-component-comparison.'+extension);assert not path.exists();fig.savefig(path,dpi=180,metadata={'Creator':'source-bound Recover Before Fuse component figure'});outputs.append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)})
 plt.close(fig)
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'source_table_sha256':sha(TABLE),'source_quality_balance_readback_sha256':sha(READBACK),'matplotlib_version':matplotlib.__version__,'outputs':outputs,'all10_metrics_included':True,'plotted_rows':chart_rows,'plotted_values_equal_source_values_times_explicit_unit_scale':True,'seed_markers_and_colors_explicit':True,'native_metric_or_bootstrap_execution':False,'zero_based_magnitude_bars_used':False,'independent_panel_y_scales_disclosed':True,'scope_caveats_visible':True,'visual_QA_complete':False,'full_A_K_complete':False}
 with (P/'component-figure-source-manifest.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'outputs':outputs,'plotted_values':len(chart_rows),'metrics':10,'seeds':3,'metric_engine_executed':False}))
if __name__=='__main__':main()
