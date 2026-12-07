"""Separate the two identical 8-event progress counters without claiming acceptance."""
def summarize_pair(rows):
 measurements={}
 for row in sorted(rows,key=lambda r:r['timestamp']):
  value=row['data']
  if value.get('variant') in ('original','candidate') and value.get('event_count')==8 and 'wall_seconds' in value:
   measurements[value['variant']]=row
 progress=sorted([r for r in rows if r['data'].get('stage')=='paper_replay_events' and r['data'].get('total')==8],key=lambda r:r['timestamp'])
 summary={'measurements':measurements,'active_variant':None,'latest_active_progress':None,'paired_acceptance_verified':False,'full46_teacher_accepted':False}
 if 'candidate' in measurements:
  summary['phase']='both sides reported; independent parity and registered artifacts still required' if 'original' in measurements else 'candidate reported; original evidence absent from this log window'
 elif 'original' in measurements:
  later=[r for r in progress if r['timestamp']>measurements['original']['timestamp']]
  summary['phase']='candidate replay' if later else 'original complete; candidate replay not yet observed'
  if later:summary.update(active_variant='candidate',latest_active_progress=later[-1])
 else:
  # A truncated window without a variant marker cannot establish which side it is.
  summary['phase']='variant unproven in current log window'
  if progress:summary['latest_unattributed_progress']=progress[-1]
 if any(r['data'].get('phase')=='combined_storage_admission_passed_start_full46' for r in rows):
  summary['phase']='producer reports gate passed; full46 start marker observed; registered readback still required'
 return summary
