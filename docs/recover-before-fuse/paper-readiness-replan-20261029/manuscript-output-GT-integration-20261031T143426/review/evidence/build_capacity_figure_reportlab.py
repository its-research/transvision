"""Export original committed-count trace and the separately rolled-back point.
No replay/model/oracle execution or budget/tolerance changes.
"""
from pathlib import Path
import csv,datetime,hashlib,json,sqlite3,io
import subprocess,sys
from reportlab.graphics.shapes import Drawing,String,Line
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics import renderPDF,renderSVG
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
P=Path(__file__).resolve().parent
ROOT=Path('/Volumes/Data/test/recover-before-fuse')
T=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/V2V-state-before-filter-optimization-20261027/unit5-qualified-overlay-preparation/four-card-route/failed-transaction-observer-20261029/committed-capacity-trajectory.json')
DIAG=ROOT/'V2V-unit5-single272-diagnostic-collection-20261030T1651'
A=DIAG/'single272-capacity-and-rollback-assessment.json'
R=DIAG/'all-registered-and-single-transaction-readback.json'
D=ROOT/'V2V-unit5-failed-partial-readonly-analysis-20261028T1350/original-committed-state.sqlite'

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def main():
 timeline=json.loads(T.read_bytes());a=json.loads(A.read_bytes());receipt=json.loads(R.read_bytes())
 assert receipt['complete_diagnostic'] and receipt['all_archived_files_full_SHA_readback'] and not receipt['independent_numeric_accepted']
 assert a['qualified_diagnostic_only'] and a['original_sources_and_database_byte_identity_preserved'] and not a['full_sequence_fixed']
 assert a['prefix_count']==1005180 and a['original_prefix_record_limit']==1000000 and a['prefix_excess_records']==5180
 assert a['live_prefix_rows']+a['archived_prefix_rows']==a['prefix_count']
 expected=timeline['timeline'];assert [r['ordinal'] for r in expected]==list(range(272))
 before=D.stat();assert before.st_size==1223376896
 db=sqlite3.connect(D.as_uri()+'?mode=ro&immutable=1',uri=True)
 actual=[]
 try:
  config=json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
  assert config['max_total_prefix_nodes']==a['original_prefix_record_limit']
  for ordinal,raw in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
   audit=json.loads(raw);row=expected[ordinal]
   live=sum(c['prefix_nodes'] for c in audit['components'])
   assert ordinal==row['ordinal'] and audit['event_id']==row['event_id']
   assert audit['total_prefix_nodes']==row['prefixes'] and live==row['live_prefixes']
   assert row['archived_prefixes']==row['prefixes']-live
   assert bool(row['merges'])==any(c['merge_restart'] for c in audit['components'])
   actual.append(dict(event_ordinal=ordinal,committed=True,total_prefix_records=row['prefixes'],live_prefix_records=live,archived_prefix_records=row['archived_prefixes'],event_contains_merge=bool(row['merges'])))
  total=0;archived=0
  for c,live in db.execute('SELECT component,live FROM component_catalog'):
   count=db.execute('SELECT count(*) FROM pc%d_prefixes'%c).fetchone()[0];total+=count
   if not live:archived+=count
  assert len(actual)==272 and total==970694 and archived==935361
 finally:db.close()
 after=D.stat();assert (before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino)
 failed=dict(event_ordinal=272,committed=False,total_prefix_records=a['prefix_count'],live_prefix_records=a['live_prefix_rows'],archived_prefix_records=a['archived_prefix_rows'],event_contains_merge=None)
 with io.StringIO(newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(actual[0]));w.writeheader();w.writerows(actual+[failed]);csv_bytes=f.getvalue().encode()
 csv_path=P/'capacity-trace-values.csv'
 if csv_path.exists():assert csv_path.read_bytes()==csv_bytes
 else:csv_path.write_bytes(csv_bytes)
 summary=dict(committed_events=272,last_committed_ordinal=271,last_committed_total=total,last_committed_archived=archived,last_committed_archived_fraction=archived/total,failed_transaction_ordinal=272,failed_transaction_total=a['prefix_count'],failed_transaction_excess_records=5180,original_prefix_record_limit=1000000,committed_events_containing_merges=sum(r['event_contains_merge'] for r in actual),increments_on_events_containing_merges=sum(timeline['timeline'][r['event_ordinal']]['prefix_increment'] for r in actual if r['event_contains_merge']),counts_are_records_not_bytes=True,archived_records_not_excluded=True,failed_event_not_committed=True,complete_sequence_or_A_K_accepted=False)
 assert summary['committed_events_containing_merges']==74 and summary['increments_on_events_containing_merges']==882761
 x=[r['event_ordinal'] for r in actual];y=[r['total_prefix_records'] for r in actual];arch=[r['archived_prefix_records'] for r in actual]
 d=Drawing(780,375)
 labels=[]
 def text(x,y,value,size=9,bold=False,color='#242830'):
  size*=1.4
  font='Helvetica-Bold' if bold else 'Helvetica'
  assert 8<=x and x+stringWidth(value,font,size)<=772,(value,x)
  assert 8<=y<=365
  d.add(String(x,y,value,fontName=font,fontSize=size,fillColor=HexColor(color)))
  labels.append(dict(text=value,x=x,y=y,size=size))
 text(25,349,'V2V unit 5: original prefix-record capacity',16,True)
 text(25,330,'272 committed events and one separately rolled-back cold-resume diagnostic',10,color='#656b73')
 blue,gold,red='#28618c','#8a6813','#a53652'
 panels=[]
 for i,(left,width,xlo,xhi,ylo,yhi,xticks,yticks) in enumerate([(62,290,-3,276,0,1070000,[0,50,100,150,200,250,272],[0,200000,400000,600000,800000,1000000]),(455,290,263.5,273,850000,1025000,[264,266,268,270,272],[850000,900000,950000,1000000])]):
  bottom,height=133,161
  text(left-18,307,'(a) Complete committed trace' if i==0 else '(b) Final events - focused vertical scale',11,True)
  rows=actual if i==0 else [r for r in actual if r['event_ordinal']>=264]
  plot=LinePlot();plot.x=left;plot.y=bottom;plot.width=width;plot.height=height
  data=[[(r['event_ordinal'],r['total_prefix_records']) for r in rows],[(r['event_ordinal'],r['archived_prefix_records']) for r in rows],[(xlo,1000000),(xhi,1000000)]]
  plot.data=data
  plot.xValueAxis.valueMin=xlo;plot.xValueAxis.valueMax=xhi;plot.xValueAxis.valueSteps=xticks;plot.xValueAxis.labelTextFormat=lambda v:str(int(v));plot.xValueAxis.labels.fontName='Helvetica';plot.xValueAxis.labels.fontSize=11.5;plot.xValueAxis.labels.dy=-4;plot.xValueAxis.tickDown=3
  plot.yValueAxis.valueMin=ylo;plot.yValueAxis.valueMax=yhi;plot.yValueAxis.valueSteps=yticks;plot.yValueAxis.labelTextFormat=lambda v:'%.2f'%(v/1e6);plot.yValueAxis.labels.fontName='Helvetica';plot.yValueAxis.labels.fontSize=11.5;plot.yValueAxis.labels.dx=-3;plot.yValueAxis.tickLeft=3;plot.yValueAxis.visibleGrid=True;plot.yValueAxis.gridStrokeColor=HexColor('#dedede');plot.yValueAxis.gridStrokeWidth=.5
  for j,c in enumerate([blue,gold,'#333333']):plot.lines[j].strokeColor=HexColor(c);plot.lines[j].strokeWidth=1.4 if j<2 else 1;plot.lines[j].strokeDashArray=None if j==0 else [5,3] if j==1 else [1.5,3]
  d.add(plot)
  fx=left+(272-xlo)/(xhi-xlo)*width;fy=bottom+(1005180-ylo)/(yhi-ylo)*height
  d.add(Line(fx-4,fy-4,fx+4,fy+4,strokeColor=HexColor(red),strokeWidth=1.6));d.add(Line(fx-4,fy+4,fx+4,fy-4,strokeColor=HexColor(red),strokeWidth=1.6))
  text(left,106,'Event ordinal (zero-based)',9)
  text(left,270 if i==0 else 284,'Prefix records (millions)',8.4,color='#656b73')
  panels.append(dict(plot_rect_points=[left,bottom,width,height],x_min=xlo,x_max=xhi,y_min=ylo,y_max=yhi,committed_points=len(rows),failed_point=dict(x=272,y=1005180)))
 text(471,257,'Uncommitted: 1,005,180',9,True,color=red)
 text(471,244,'Excess: 5,180 records',8.5,color=red)
 d.add(Line(637,259,707,276,strokeColor=HexColor(red),strokeWidth=.7))
 text(455,89,'Commit: 970,694 | archived: 935,361 (96.36%)',8.5)
 for x0,y0,label,c,dash in [(62,65,'All retained prefix records',blue,None),(455,65,'Archived component records',gold,[5,3]),(62,46,'Original limit: 1,000,000 records','#333333',[1.5,3])]:
  d.add(Line(x0,y0+3,x0+26,y0+3,strokeColor=HexColor(c),strokeWidth=1.3,strokeDashArray=dash));text(x0+34,y0,label,9)
 d.add(Line(455,45,463,53,strokeColor=HexColor(red),strokeWidth=1.4));d.add(Line(455,53,463,45,strokeColor=HexColor(red),strokeWidth=1.4));text(489,46,'Rolled-back event 272 (not committed)',9)
 text(25,16,'Production audit-count diagnostic; no repaired full-unit or new independent numerical acceptance.',8.5,color='#656b73')
 renderPDF.drawToFile(d,str(P/'capacity-diagnostic.pdf'));renderSVG.drawToFile(d,str(P/'capacity-diagnostic.svg'))
 subprocess.run(['/Users/lbin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-singlefile','-scale-to','2400','-png',str(P/'capacity-diagnostic.pdf'),str(P/'capacity-diagnostic')],check=True)
 caption='''\\begin{figure*}[t]
\\centering
\\includegraphics[width=\\textwidth]{capacity-diagnostic.pdf}
\\caption{Original prefix-record capacity diagnostic for V2V unit 5. Solid and dashed curves show the 272 already committed production audit records (event ordinals 0--271), including retained archived component histories. At the last commit, 935,361 of 970,694 prefix records (96.36\\%) belonged to archived components. The separate cross marks a cold-resume diagnostic of event 272: component initialization reached 1,005,180 records, exceeding the unchanged 1,000,000-record limit by 5,180. The transaction rolled back and the original database bytes were preserved. Panel (b) uses an explicitly focused vertical scale. Counts are records, not bytes; byte compression alone does not remove this logical guard. This diagnostic does not qualify the complete unit, independent numerical results, or a repaired full replay.}
\\label{fig:unit5-prefix-capacity-diagnostic}
\\end{figure*}
'''
 (P/'capacity-diagnostic-fragment.tex').write_text(caption)
 evidence=dict(kind='source_bound_V2V_committed_capacity_diagnostic_figure_v1',at=datetime.datetime.now().astimezone().isoformat(),scope='one failed unit; original production audit counts plus independently collected failed single transaction; no numeric oracle or replay',summary=summary,source_refs=[ref(T),ref(A),ref(R)],original_database=dict(path=str(D),bytes=before.st_size,sha256=timeline['database_sha256'],full_file_SHA_reread_this_export=False,prior_complete_SHA_receipt_reused=True),all272_source_audit_count_rows_cross_checked=True,final_original_SQL_prefix_and_archived_counts_cross_checked=True,source_DB_stat_unchanged=True,exports=[ref(P/n) for n in ['capacity-trace-values.csv','capacity-diagnostic.pdf','capacity-diagnostic.png','capacity-diagnostic.svg','capacity-diagnostic-fragment.tex']],builder=ref(__file__),renderer='ReportLab standard LinePlot',panel_scales=panels,label_bounds=labels,original_matplotlib_import_failure_preserved=True,original_manuscript_modified=False,visual_inspection_pending=True,scientific_coverage_increment=0)
 (P/'source-bound-figure-readback.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
