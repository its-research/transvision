import pathlib,subprocess,json,datetime
root=pathlib.Path(__file__).resolve().parent
for i in range(3):
 with (root/('pair-%d.log'%i)).open('x') as log:
  p=subprocess.Popen(['python3',str(root/'source/run_owned_DMSTrack_cost_pair_host.py'),str(root/('pair-%d.json'%i))],stdout=log,stderr=subprocess.STDOUT)
  (root/('pair-%d-process.json'%i)).write_text(json.dumps({'pid':p.pid,'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}))
  result=p.wait()
 (root/('pair-%d-exit.json'%i)).write_text(json.dumps({'returncode':result}))
 if result:raise SystemExit(result)
(root/'three-pairs-controller-completed.json').write_text(json.dumps({'complete':True,'independent_acceptance_pending':True}))
