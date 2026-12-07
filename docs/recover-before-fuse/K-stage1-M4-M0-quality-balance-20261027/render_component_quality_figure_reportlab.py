"""Standalone source-bound line plots using installed ReportLab charts; no metric execution."""
from pathlib import Path
import datetime,hashlib,json,math
from reportlab.graphics.shapes import Drawing,String,Line,Rect
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.graphics import renderSVG
from reportlab.lib.colors import HexColor,white
import reportlab
P=Path(__file__).resolve().parent;TABLE=P.parent/'K-stage1-component-table-20261027/stage1-thirteen-config-bound-component-table.json';READBACK=P/'source-and-quality-balance-full-readback.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 proof=json.loads(READBACK.read_bytes());balance=json.loads(Path(proof['report_path']).read_bytes());assert sha(proof['report_path'])==proof['report_sha256'] and sha(TABLE)==balance['source_table']['sha256'];table=json.loads(TABLE.read_bytes());rows={(r['method'],r['seed']):r for r in table['rows'] if r['method'] in ['M0','M4']};assert len(rows)==6
 for r in rows.values():assert r['strict_replay_pass'] and r['frames']==3316 and r['sequences']==21
 metrics=[('HOTA','HOTA (%) | higher',100),('AssA','AssA (%) | higher',100),('DetA','DetA (%) | higher',100),('IDF1','IDF1 (%) | higher',100),('AMOTA','AMOTA (%) | higher',100),('AMOTP_m','AMOTP (m) | lower',1),('nusc_FP','FP | lower',1),('nusc_FN','FN | lower',1),('nusc_IDS','IDS | lower',1),('nusc_Frag','Frag | lower',1)];seeds=[1337,2027,3407];colors={1337:'#286AA6',2027:'#B36B21',3407:'#6E7934'};markers={1337:'Circle',2027:'Square',3407:'Diamond'};dashes={1337:None,2027:[4,2],3407:[1,2]}
 d=Drawing(1200,590);d.add(Rect(0,0,1200,590,strokeColor=None,fillColor=white));d.add(String(48,552,'SPD validation: M0-M4 residual birth-score control',fontName='Helvetica-Bold',fontSize=21,fillColor=HexColor('#20242C')));d.add(String(48,524,'21 sequences / 3,316 frames per seed / all ten original metrics',fontName='Helvetica',fontSize=12,fillColor=HexColor('#505864')))
 for j,s in enumerate(seeds):
  x=48+j*145;d.add(Line(x,498,x+26,498,strokeColor=HexColor(colors[s]),strokeWidth=1.5,strokeDashArray=dashes[s]));marker=makeMarker(markers[s]);marker.x=x+13;marker.y=498;marker.size=5;marker.fillColor=HexColor(colors[s]);marker.strokeColor=HexColor(colors[s]);d.add(marker);d.add(String(x+34,494,f'Seed {s}',fontSize=10,fontName='Helvetica',fillColor=HexColor('#30343B')))
 chart_rows=[];scale_bounds=[]
 for pos,(key,title,scale) in enumerate(metrics):
  col=pos%5;row=pos//5;x=66+col*233;y=305-row*191
  d.add(String(x-18,y+144,title,fontName='Helvetica-Bold',fontSize=11,fillColor=HexColor('#20242C')))
  series=[];values=[]
  for seed in seeds:
   raw=[rows[m,seed]['values_original_raw_units'][key] for m in ['M0','M4']];scaled=[v*scale for v in raw];series.append([(0,scaled[0]),(1,scaled[1])]);values+=scaled
   for method,rv,dv in zip(['M0','M4'],raw,scaled):chart_rows.append({'metric':key,'seed':seed,'method':method,'original_value':rv,'display_value':dv,'scale':scale})
  spread=max(values)-min(values);pad=max(spread*.19,max(abs(v) for v in values)*.0002,1e-8);low,high=min(values)-pad,max(values)+pad;rough=(high-low)/3;power=10**math.floor(math.log10(rough));step=next(k*power for k in [1,2,2.5,5,10] if k*power>=rough);low=math.floor(low/step)*step;high=math.ceil(high/step)*step
  plot=LinePlot();plot.x=x;plot.y=y;plot.width=150;plot.height=125;plot.data=series;plot.xValueAxis.valueMin=-.2;plot.xValueAxis.valueMax=1.2;plot.xValueAxis.valueSteps=[0,1];plot.xValueAxis.labelTextFormat=lambda v:'M0' if v==0 else 'M4';plot.xValueAxis.labels.fontName='Helvetica';plot.xValueAxis.labels.fontSize=10;plot.xValueAxis.labels.dy=-5;plot.xValueAxis.strokeColor=HexColor('#A0A5AD');plot.xValueAxis.tickDown=0
  plot.yValueAxis.valueMin=low;plot.yValueAxis.valueMax=high;plot.yValueAxis.valueSteps=[low+i*step for i in range(round((high-low)/step)+1)];plot.yValueAxis.labels.fontName='Helvetica';plot.yValueAxis.labels.fontSize=9;plot.yValueAxis.labels.dx=-5;plot.yValueAxis.labelTextFormat=(lambda v:f'{v:,.0f}') if key.startswith('nusc_') else (lambda v:f'{v:.4f}') if key=='AMOTP_m' else (lambda v:f'{v:.1f}');plot.yValueAxis.visibleGrid=True;plot.yValueAxis.gridStrokeColor=HexColor('#E2E6EB');plot.yValueAxis.gridStrokeWidth=.5;plot.yValueAxis.strokeColor=HexColor('#A0A5AD');plot.yValueAxis.tickLeft=0
  for i,s in enumerate(seeds):
   plot.lines[i].strokeColor=HexColor(colors[s]);plot.lines[i].strokeWidth=1.3;plot.lines[i].strokeDashArray=dashes[s];m=makeMarker(markers[s]);m.size=5;m.fillColor=HexColor(colors[s]);m.strokeColor=HexColor(colors[s]);plot.lines[i].symbol=m
  assert plot.data==series;d.add(plot);scale_bounds.append({'metric':key,'independent_y_min':low,'independent_y_max':high})
 foot=['Scope: seen/exploratory SPD validation; fixed residual birth-score contrast, complete-cohort results.',"FP/FN/IDS/Frag: each run's original max-MOTA recall threshold; thresholds differ across runs.",'Independent panel y-scales. Paired seed points; no confidence intervals shown. Full A-K acceptance remains open.']
 for i,line in enumerate(foot):d.add(String(48,65-i*18,line,fontName='Helvetica',fontSize=10,fillColor=HexColor('#505864')))
 out=P/'SPD-M0-M4-ten-metric-component-comparison.svg';assert not out.exists();renderSVG.drawToFile(d,str(out))
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'source_table_sha256':sha(TABLE),'source_quality_balance_readback_sha256':sha(READBACK),'renderer':'ReportLab standard LinePlot charts','renderer_version':reportlab.Version,'outputs':[{'path':str(out),'bytes':out.stat().st_size,'sha256':sha(out)}],'plotted_rows':chart_rows,'metrics':10,'seeds':3,'plotted_values':60,'scale_bounds':scale_bounds,'all_values_equal_source_times_explicit_unit_scale':True,'independent_y_scales_disclosed':True,'seed_encodings':['color','marker','line style'],'metric_or_bootstrap_execution':False,'original_failed_matplotlib_import_preserved':True,'visual_QA_complete':False,'full_A_K_complete':False}
 with (P/'component-figure-source-manifest.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'figure':str(out),'bytes':out.stat().st_size,'plotted_values':60,'metrics':10,'metric_execution':False}))
if __name__=='__main__':main()
