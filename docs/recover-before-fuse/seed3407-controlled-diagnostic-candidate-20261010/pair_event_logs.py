"""Pair observed diagnostic records; incomplete log coverage never proves a hang."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
s=json.loads(a.snapshot.read_text());records={};malformed=0
for e in s.get('logs',{}).get('events',[]):
 for line in e.get('msg','').splitlines():
  try:r=json.loads(line)
  except (ValueError,TypeError):
   if 'rbf_event_diagnostic_v1' in line:malformed+=1
   continue
  if not isinstance(r,dict) or r.get('kind')!='rbf_event_diagnostic_v1':continue
  key=(r.get('pid'),r.get('sequence_id'),r.get('event_index'),r.get('event_id'))
  row=records.setdefault(key,{'pid':key[0],'sequence':key[1],'event_index':key[2],'event_id':key[3],'phases':{}})
  row['phases'].setdefault(r['phase'],[]).append({'clearml_log_timestamp':e.get('timestamp'),'record':r})
rows=sorted(records.values(),key=lambda r:(str(r['pid']),r['event_index']))
for r in rows:r['begin_and_end_observed']=bool(r['phases'].get('event_begin') and r['phases'].get('event_end'))
result={'snapshot_checked_at':s.get('checked_at'),'events':rows,'target_event103_observed':[r for r in rows if r['sequence']=='0000' and r['event_index']==103],'malformed_diagnostic_lines':malformed,'coverage':'bounded fetched logs only; missing phase does not prove process stall','scientific_acceptance':False}
a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'observed_event_keys':len(rows),'paired_events':sum(r['begin_and_end_observed'] for r in rows),'target_observed':bool(result['target_event103_observed']),'malformed_diagnostic_lines':malformed}))
