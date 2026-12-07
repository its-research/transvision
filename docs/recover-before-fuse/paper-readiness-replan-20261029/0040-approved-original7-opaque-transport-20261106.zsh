# Prepared only. Execute once after the original numerical success is verified.
# Mac performs metadata observations and opaque cat/SSH transport, never SHA.
set -euo pipefail
source_root=/Volumes/Data/test/recover-before-fuse/teacher1337-remaining23-rank4-source-once-20261028/original/0040
source_files=(
  "$source_root/audit.jsonl"
  "$source_root/plan.json"
  "$source_root/predictions.jsonl"
  "$source_root/receipt.json"
  "$source_root/resources.json"
  "$source_root/sequence-0.sqlite"
  "$source_root/timings.json"
)
for source_file in "${source_files[@]}"; do
  test -f "$source_file"
  source_ancestor=$source_file
  while [[ "$source_ancestor" != / ]]; do
    test ! -L "$source_ancestor"
    source_ancestor=${source_ancestor:h}
  done
done
before_metadata=$(/usr/bin/stat -f '%d:%i:%z:%m:%c' "${source_files[@]}")
# Read-only preconditions and a durable successful resource observation on112.
# This does not wait, signal, start or restart the original numerical container.
ssh -o BatchMode=yes -o ConnectTimeout=10 lbin@10.100.35.112 'python3 - <<'\''PY'\''
from pathlib import Path
import datetime, hashlib, json, shutil, subprocess
p=Path("/home/lbin/rbf-approved-teacher2027-cohort-and0040-source-checks-20261106-once")
assert json.loads((p/"checks-result.json").read_bytes())["all_passed"] is True
grant=json.loads((p/"actual-human-0040-source-stream-conditional-grant.json").read_bytes())
assert grant["approved"] is True and grant["maximum_attempts"]==1
assert grant["sequence"]=="0040" and grant["total_bytes"]==13572152775
assert grant["automatic_retry"] is False
script=p/"verify0040_original7_stream_candidate.py"
assert hashlib.sha256(script.read_bytes()).hexdigest()=="e32ef4361f74db21aca88d7d5c63659c911ec4047b038dc084476a3fada44268"
cid="e10debded922b03538693e17d849cbe595905282dcb097f06e56ca863d030908"
v=json.loads(subprocess.check_output(["docker","inspect",cid],timeout=10))[0]
assert v["Id"]==cid and v["State"]["Status"]=="exited" and v["State"]["ExitCode"]==0
assert not v["State"]["OOMKilled"]
root=Path("/home/lbin/rbf-original1337-first0040-cache-numeric-20261030")
t=json.loads((root/"output/verification/terminal.json").read_bytes())
assert t["status"]=="completed" and t["sequence_numeric_passed"] is True and t["verified_scratch_released"] is True
free=shutil.disk_usage(p).free
mem={s.split(":")[0]:int(s.split()[1])*1024 for s in Path("/proc/meminfo").read_text().splitlines()}
assert free>8*1024**3+32*1024**2 and mem["MemAvailable"]>8*1024**3
assert not (p/"0040-original7-stream-once").exists()
with (p/"0040-source-stream-fresh-admission.json").open("x") as f:
 json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),successful_numeric_container_id=cid,free_bytes=free,MemAvailable=mem["MemAvailable"],new_resource_limits=False,payload_saved=False),f,indent=2)
print("0040 successful terminal and fresh source-stream resources verified")
PY'
cat "${source_files[@]}" | ssh -o BatchMode=yes -o ConnectTimeout=10 -o Compression=no lbin@10.100.35.112 'python3 /home/lbin/rbf-approved-teacher2027-cohort-and0040-source-checks-20261106-once/verify0040_original7_stream_candidate.py /home/lbin/rbf-approved-teacher2027-cohort-and0040-source-checks-20261106-once/0040-original7-stream-once'
after_metadata=$(/usr/bin/stat -f '%d:%i:%z:%m:%c' "${source_files[@]}")
test "$before_metadata" = "$after_metadata"
print -r -- 'Opaque original7 transport exited successfully; Mac source metadata unchanged. Receiver SHA/EOF proof remains on112.'
