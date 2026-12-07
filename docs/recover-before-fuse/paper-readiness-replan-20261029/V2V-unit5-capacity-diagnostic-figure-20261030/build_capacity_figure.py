"""Export original committed-count trace and the separately rolled-back point.
No replay/model/oracle execution or budget/tolerance changes.
"""
from pathlib import Path
import csv,datetime,hashlib,json,sqlite3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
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
 with (P/'capacity-trace-values.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(actual[0]));w.writeheader();w.writerows(actual+[failed])
 summary=dict(committed_events=272,last_committed_ordinal=271,last_committed_total=total,last_committed_archived=archived,last_committed_archived_fraction=archived/total,failed_transaction_ordinal=272,failed_transaction_total=a['prefix_count'],failed_transaction_excess_records=5180,original_prefix_record_limit=1000000,committed_events_containing_merges=sum(r['event_contains_merge'] for r in actual),increments_on_events_containing_merges=sum(timeline['timeline'][r['event_ordinal']]['prefix_increment'] for r in actual if r['event_contains_merge']),counts_are_records_not_bytes=True,archived_records_not_excluded=True,failed_event_not_committed=True,complete_sequence_or_A_K_accepted=False)
 assert summary['committed_events_containing_merges']==74 and summary['increments_on_events_containing_merges']==882761
 x=[r['event_ordinal'] for r in actual];y=[r['total_prefix_records'] for r in actual];arch=[r['archived_prefix_records'] for r in actual]
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
 fig,ax=plt.subplots(1,2,figsize=(8.4,3.5),gridspec_kw={'width_ratios':[1.12,1]})
 total_color='#28618c';archive_color='#8a6813';fail_color='#a53652'
 for i,axis in enumerate(ax):
  axis.plot(x,y,color=total_color,lw=1.5,label='All retained prefix records')
  axis.plot(x,arch,color=archive_color,lw=1.4,ls='--',label='Archived component records')
  axis.axhline(1000000,color='#333333',ls=':',lw=1.3,label='Original record limit')
  axis.scatter([272],[1005180],s=58,marker='x',color=fail_color,zorder=6,label='Uncommitted diagnostic point')
  axis.set_xlabel('Event ordinal (zero-based)');axis.grid(axis='y',color='#dedede',lw=.6);axis.set_axisbelow(True)
  axis.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1e6:.2f}'))
  axis.set_ylabel('Retained prefix records (millions)')
 ax[0].set_title('(a) Complete committed trace',loc='left');ax[0].set_xlim(-3,276);ax[0].set_ylim(0,1070000);ax[0].set_xticks([0,50,100,150,200,250,272])
 ax[1].set_title('(b) Final events — focused vertical scale',loc='left');ax[1].set_xlim(263.5,273);ax[1].set_ylim(850000,1025000);ax[1].set_xticks([264,266,268,270,272])
 ax[1].annotate('1,005,180: limit exceeded by 5,180\nRolled back; not a committed output',xy=(272,1005180),xytext=(264.1,1016500),ha='left',va='bottom',fontsize=8,arrowprops=dict(arrowstyle='-',color=fail_color,lw=.8))
 ax[1].annotate('Last commit: 970,694\nArchived: 935,361 (96.36%)',xy=(271,970694),xytext=(264.1,875000),fontsize=8,ha='left',arrowprops=dict(arrowstyle='-',color='#666666',lw=.8))
 handles,labels=ax[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.005),ncol=2,frameon=False,fontsize=8)
 fig.subplots_adjust(left=.075,right=.985,top=.86,bottom=.28,wspace=.34)
 fig.suptitle('V2V unit 5: original prefix-record capacity diagnostic',x=.075,ha='left',fontsize=11)
 fig.savefig(P/'capacity-diagnostic.png',dpi=300,facecolor='white');fig.savefig(P/'capacity-diagnostic.svg',facecolor='white');plt.close(fig)
 caption='''\\begin{figure*}[t]
\\centering
\\includegraphics[width=\\textwidth]{capacity-diagnostic.png}
\\caption{Original prefix-record capacity diagnostic for V2V unit 5. Solid and dashed curves show the 272 already committed production audit records (event ordinals 0--271), including retained archived component histories. At the last commit, 935,361 of 970,694 prefix records (96.36\\%) belonged to archived components. The separate cross marks a cold-resume diagnostic of event 272: component initialization reached 1,005,180 records, exceeding the unchanged 1,000,000-record limit by 5,180. The transaction rolled back and the original database bytes were preserved. Panel (b) uses an explicitly focused vertical scale. Counts are records, not bytes; byte compression alone does not remove this logical guard. This diagnostic does not qualify the complete unit, independent numerical results, or a repaired full replay.}
\\label{fig:unit5-prefix-capacity-diagnostic}
\\end{figure*}
'''
 (P/'capacity-diagnostic-fragment.tex').write_text(caption)
 evidence=dict(kind='source_bound_V2V_committed_capacity_diagnostic_figure_v1',at=datetime.datetime.now().astimezone().isoformat(),scope='one failed unit; original production audit counts plus independently collected failed single transaction; no numeric oracle or replay',summary=summary,source_refs=[ref(T),ref(A),ref(R)],original_database=dict(path=str(D),bytes=before.st_size,sha256=timeline['database_sha256'],full_file_SHA_reread_this_export=False,prior_complete_SHA_receipt_reused=True),all272_source_audit_count_rows_cross_checked=True,final_original_SQL_prefix_and_archived_counts_cross_checked=True,source_DB_stat_unchanged=True,exports=[ref(P/n) for n in ['capacity-trace-values.csv','capacity-diagnostic.png','capacity-diagnostic.svg','capacity-diagnostic-fragment.tex']],builder=ref(__file__),original_manuscript_modified=False,visual_inspection_pending=True,scientific_coverage_increment=0)
 (P/'source-bound-figure-readback.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
