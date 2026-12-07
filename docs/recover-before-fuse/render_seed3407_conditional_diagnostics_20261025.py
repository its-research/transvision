"""Source-bound standalone scientific diagnostic. No model/replay execution."""
from pathlib import Path
import os,sys,json,hashlib,datetime
sys.dont_write_bytecode=True
B=Path('/Volumes/Data/test/recover-before-fuse')
ROOT=B/'seed3407-frozen-ROI235-conditional-diagnostics-20261025'
OUT=ROOT/'figure-v3'
os.environ['MPLCONFIGDIR']=str(ROOT/'matplotlib-render-cache')
sys.path.insert(0,str(B/'stage2-mechanism-diagnostics-20261025/plot-python'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def main():
 assert not sys.flags.optimize and not OUT.exists()
 source=ROOT/'joint-unmatched-count-diagnostic.json';summary=ROOT/'run-1/complete-conditional-diagnostic-summary.json'
 assert sha(source)=='2f33bc6ae8f00adb778c404cc348048c529b3c23bf80ac23265b577f65293993'
 assert sha(summary)=='e6c1e0cdf298f8ec60068d4e8b494fd1b5ef70e024ebfb56619d2e23187454d2'
 data=json.loads(source.read_bytes());matched=json.loads(summary.read_bytes())
 assert data['candidates']==235 and data['unique_sequence_events']==232
 A=[('More matched pairs',matched['match_count_effects']['more']),('Same matched pairs',matched['match_count_effects']['equal']),('Fewer matched pairs',matched['match_count_effects']['fewer'])]
 mapping=[('Both not higher;\nat least one lower','both_nonincreasing_at_least_one_decreases'),('Both unchanged','unchanged_unmatched_counts'),('Opposing changes','opposing_unmatched_count_changes'),('Both not lower;\nat least one higher','both_nondecreasing_at_least_one_increases')]
 C=[(label,data['category_counts'][key]) for label,key in mapping]
 assert [v for k,v in A]==[2,214,19] and [v for k,v in C]==[164,44,12,15]
 OUT.mkdir();(OUT/'renderer-source.py').write_bytes(Path(__file__).read_bytes())
 pins=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in [source,summary,ROOT/'complete-artifact-and-scope-review.json']];write(OUT/'source-pins.json',{'sources':pins})
 write(OUT/'plotted-values.json',{'panel_A':A,'panel_B':C,'unit':'candidate-component intervention','candidate_count':235,'unique_sequence_event_count':232,'control':'saved previous-output extension; other current-frame components held fixed','protocol':'car, XY ego ROI<50m, maximum cardinality then minimum XY distance with edges<2m','native_metrics_accepted':False,'overall_recovery_advantage_proven':False})
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#5B616A','axes.labelcolor':'#30343B','text.color':'#252930','xtick.color':'#4E5661','ytick.color':'#30343B','svg.fonttype':'none'})
 fig=plt.figure(figsize=(13.8,7.3),facecolor='white')
 fig.text(.035,.955,'Conditional recovery diagnostics: seed3407',fontsize=18,weight='bold')
 fig.text(.035,.903,'Supplied train cohort | 235 fixed candidate-component interventions across 232 sequence-events',fontsize=12)
 ax1=fig.add_axes([.155,.32,.275,.445]);ax2=fig.add_axes([.695,.32,.275,.445])
 colors=['#376A9C','#8B929B','#AF792C','#8C5D88'];hatches=['///','','xx','...'];bars=[]
 for ax,values,title in [(ax1,A,'A. Number of geometric matched pairs'),(ax2,C,'B. Joint unmatched prediction / GT counts')]:
  for i,(label,count) in enumerate(values):
   bar=ax.barh(i,count,height=.64,color=colors[i],edgecolor='#30343B',linewidth=.8,hatch=hatches[i])[0];bars.append(bar);ax.text(count+3,i,str(count),va='center',fontsize=12,weight='bold')
  ax.set_yticks(range(len(values)),[label for label,count in values]);ax.invert_yaxis();ax.set_xlim(0,240);ax.set_xticks([0,60,120,180,240]);ax.set_xlabel('Candidate-component interventions',labelpad=9);ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=15);ax.grid(axis='x',color='#E0E3E7',linewidth=.7);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0,pad=8)
 fig.text(.035,.20,'Counts compare the actual selected branch with its independently recomputed saved fallback.',fontsize=11)
 fig.text(.035,.155,'Car only; ego XY distance <50m; geometric assignment distance <2m. Other components are held fixed.',fontsize=10.5)
 fig.text(.035,.112,'The two unmatched counts are assessed separately; opposing changes describe a trade-off.',fontsize=10.5)
 fig.text(.035,.055,'Conditional diagnostics only: no alternate replay, official metrics, independent-sample statistics or overall benefit claim.',fontsize=10.2)
 fig.canvas.draw();renderer=fig.canvas.get_renderer();bbox=fig.bbox;escaped=[]
 for text in fig.findobj(matplotlib.text.Text):
  if not text.get_visible() or not text.get_text():continue
  box=text.get_window_extent(renderer)
  if box.x0 < bbox.x0-1 or box.x1>bbox.x1+1 or box.y0<bbox.y0-1 or box.y1>bbox.y1+1:escaped.append(text.get_text())
 assert not escaped,escaped
 for ext in ['png','svg']:fig.savefig(OUT/('conditional-recovery-joint-counts.'+ext),dpi=200,facecolor='white')
 for bar in bars:
  r,g,b,a=bar.get_facecolor();gray=.2126*r+.7152*g+.0722*b;bar.set_facecolor((gray,gray,gray,a))
 fig.savefig(OUT/'grayscale-inspection.png',dpi=150,facecolor='white');plt.close(fig)
 paths=[OUT/'conditional-recovery-joint-counts.png',OUT/'conditional-recovery-joint-counts.svg',OUT/'grayscale-inspection.png',OUT/'plotted-values.json',OUT/'source-pins.json',OUT/'renderer-source.py']
 write(OUT/'figure-manifest.json',dict(at=datetime.datetime.now().astimezone().isoformat(),matplotlib_version=matplotlib.__version__,artifacts=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in paths],automatic_text_bounds_passed=True,native_metrics_accepted=False,full_A_K_accepted=False))
 print(json.dumps({'PNG':str(paths[0]),'SVG':str(paths[1]),'text_bounds_passed':True,'matplotlib':matplotlib.__version__}))
if __name__=='__main__':main()
