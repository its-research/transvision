import subprocess,json
r=subprocess.run(['journalctl','--since','2026-10-29 12:06:30 UTC','--until','2026-10-29 12:09:00 UTC','--no-pager','-n','150','-o','json','_SYSTEMD_UNIT=session-1757.scope'],capture_output=True,text=True,timeout=20)
rows=[]
for line in r.stdout.splitlines():
 try:d=json.loads(line);rows.append({k:d[k] for k in ('__REALTIME_TIMESTAMP','_SYSTEMD_UNIT','_PID','SYSLOG_IDENTIFIER','MESSAGE') if k in d})
 except ValueError:rows.append({'unparsed':line})
print(json.dumps({'returncode':r.returncode,'rows':rows,'stderr':r.stderr,'read_only':True}))
