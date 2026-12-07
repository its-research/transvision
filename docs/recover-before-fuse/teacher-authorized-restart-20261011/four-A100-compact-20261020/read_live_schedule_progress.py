"""Read teacher logs without inventing rank/sequence identity from counters."""
import datetime
import json
from pathlib import Path

from clearml import Task
from clearml.backend_api.session import Session


def parse_progress(events):
    progress={};completions=[]
    for event in sorted(events, key=lambda item: item['timestamp'], reverse=True):
        # Messages are newest-first; lines inside each message are oldest-first.
        for line_index, line in reversed(list(enumerate(event.get('msg','').splitlines()))):
            try:row=json.loads(line)
            except ValueError:continue
            if not isinstance(row,dict):continue
            if row.get('stage')=='paper_replay_events':
                context=row.get('context') or {}
                identity=context.get('sequence_ids') or context.get('sequence_id') or context.get('output_directory')
                # Current producer omits identity. A length bucket can show a
                # recent counter, but equal-length schedules may collide.
                key=json.dumps(identity,sort_keys=True) if identity else ('unknown-length-'+str(row.get('total')))
                if key not in progress:
                    progress[key]=dict(completed=row.get('completed'),total=row.get('total'),
                        timestamp=event.get('timestamp'),message_line_index=line_index,context=context,
                        identity_established=bool(identity),
                        scope='identified schedule' if identity else 'latest counter for this schedule length; no rank/sequence assignment')
            elif row.get('phase')=='coupled_forest_sequence_progress':
                completions.append(dict(row,timestamp=event.get('timestamp')))
    return progress, completions


def main():
    task=Task.get_task(task_id='2642a57055da45d19d817b131d84fac1')
    response=Session().send_request('events','get_task_log',json={
        'task':task.id,'batch_size':3000,'order':'desc'})
    response.raise_for_status()
    progress, completions = parse_progress(response.json()['data']['events'])
    report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task_id=task.id,
                status=str(task.status),last_worker=task.data.last_worker,last_update=str(task.data.last_update),
                progress=list(progress.values()),sequence_completion_logs=completions,artifacts=list(task.artifacts),
                do_not_sum_unidentified_schedule_counters=True,whole_package_ETA=None,scientific_acceptance=False)
    Path(__file__).with_name('latest-live-progress.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
