import subprocess,json
c=['journalctl','--since','2026-10-29 09:52:20 UTC','--until','2026-10-29 09:53:00 UTC','--no-pager','-n','150','-o','json','-u','ssh.service']
r=subprocess.run(c,capture_output=True,text=True,timeout=20)
rows=[]
for line in r.stdout.splitlines():
 try:d=json.loads(line);rows.append({k:d[k] for k in ('__REALTIME_TIMESTAMP','_SYSTEMD_UNIT','_PID','SYSLOG_IDENTIFIER','MESSAGE') if k in d})
 except ValueError:rows.append({'unparsed':line})
print(json.dumps({'returncode':r.returncode,'rows':rows,'stderr':r.stderr,'read_only':True}))
