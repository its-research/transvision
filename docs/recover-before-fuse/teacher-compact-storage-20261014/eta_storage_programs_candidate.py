"""Generate reviewable production-shaped programs; no deployment entrypoint."""
import launch_real_virtual_storage_clustered_sha_candidate_ssh112 as baseline


def replace_once(source, before, after):
    if source.count(before)!=1:
        raise ValueError('frozen production anchor changed')
    return source.replace(before,after,1)


def programs():
    job,supervisor,_=baseline.programs()
    job=replace_once(job,
        "def deadline(*args):raise TimeoutError('original four-hour storage qualification wall reached')\nsignal.signal(signal.SIGALRM,deadline);signal.alarm(14400)",
        "# Wall extension belongs to the admitted independent evidence guard.\n"
        "extension=c['eta_extension']\n"
        "assert extension['authority']=='112可以超过四小时，只要eta日志齐全'\n"
        "assert extension['attempt_id']==c['attempt_id']\n"
        "assert type(extension['max_log_bytes']) is int and extension['max_log_bytes']>0\n")
    job=replace_once(job,'from run_virtual_teacher_storage_clustered_sha_candidate import qualify',
        'from run_virtual_teacher_storage_eta_candidate import qualify\nfrom durable_eta_log_candidate import DurableETALog')
    job=replace_once(job,"def progress(value):\n value.update(observed_at=time.time(),memory_current_bytes=int((cg/'memory.current').read_text()))\n print(json.dumps(value),flush=True)",
        "eta_log=DurableETALog(out/'eta.jsonl',attempt_id=c['attempt_id'],max_bytes=extension['max_log_bytes'])\n"
        "def progress(value):\n"
        " value=dict(value)\n"
        " value.setdefault('observed_at',time.time())\n"
        " value['memory_current_bytes']=int((cg/'memory.current').read_text())\n"
        " if 'eta_method' in value:eta_log.emit(value)\n"
        " print(json.dumps(value,allow_nan=False),flush=True)")
    # Close/fsync has to succeed before declaring job completion. Failure path
    # retains whatever durable prefix exists; it never emits a success receipt.
    job=replace_once(job," terminal={'status':'completed'", " eta_log.close()\n terminal={'status':'completed'")
    job=replace_once(job,"else:\n (out/'job-terminal.json').write_text(json.dumps(terminal))", "else:\n (out/'job-terminal.json').write_text(json.dumps(terminal))\nfinally:\n eta_log.close()")
    supervisor=replace_once(supervisor,'from guard_first_container_supervisor_candidate import supervise',
        'from conditional_container_supervisor_candidate import supervise')
    supervisor=replace_once(supervisor,"'kind':'rbf_exact_existing_container_wall_guard_v1'",
        "'kind':'rbf_conditional_ETA_wall_guard_candidate_v1'")
    supervisor=replace_once(supervisor,"'wall_seconds':c['wall_seconds']}",
        "'wall_seconds':c['wall_seconds'],\n 'eta_extension':json.loads((root/'qualification-contract.json').read_bytes())['eta_extension']}")
    supervisor=replace_once(supervisor,"guard_path=root/'exact_container_wall_guard.py'",
        "guard_path=root/'conditional_container_wall_guard_candidate.py'")
    for label,source in [('job',job),('supervisor',supervisor)]:compile(source,label,'exec')
    return job,supervisor
