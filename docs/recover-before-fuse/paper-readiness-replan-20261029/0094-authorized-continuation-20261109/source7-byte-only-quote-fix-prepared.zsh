#!/bin/zsh
# Prepared only. Requires the specific 0094 source-transfer grant on 112.
# Mac performs file metadata observation and byte transport, never hashes.
set -euo pipefail
record_dir=${0:A:h}/source7-client-once
source_root=/Volumes/Data/test/recover-before-fuse/teacher1337-remaining23-rank5-source-once-20261028/original/0094
source_files=( "$source_root/audit.jsonl" "$source_root/plan.json"
  "$source_root/predictions.jsonl" "$source_root/receipt.json"
  "$source_root/resources.json" "$source_root/sequence-0.sqlite"
  "$source_root/timings.json" )
for source_file in "${source_files[@]}"; do
  test -f "$source_file"
  ancestor=$source_file
  while [[ "$ancestor" != / ]]; do
    test ! -L "$ancestor"
    ancestor=${ancestor:h}
  done
done
test ! -e "$record_dir"
# Actual grant, successful original attempt, fixed source and fresh resources.
# No signal, model call, new container, source rewrite or payload storage.
ssh -o BatchMode=yes -o ConnectTimeout=15 lbin@10.100.35.112 python3 - <<'PY'
from pathlib import Path
import datetime,hashlib,json,shutil,subprocess
r=Path("/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106")
t=Path("/home/lbin/rbf-original1337-first0094-cache-numeric-20261030")
g=json.loads((r/"actual-human-0094-source-stream-grant.json").read_bytes())
assert g["approved"] is True and g["explicit_user_reply"]
assert g["sequence"]=="0094" and g["total_bytes"]==14678159902
assert type(g["maximum_attempts"]) is int and g["maximum_attempts"]==1
assert g["automatic_retry"] is False and g["remote_payload_saved"] is False
assert g["source_directory"]=="/Volumes/Data/test/recover-before-fuse/teacher1337-remaining23-rank5-source-once-20261028/original/0094"
assert g["destination_host"]=="lbin@10.100.35.112"
reader=r/"verify0094_original7_stream_prepared.py"
assert hashlib.sha256(reader.read_bytes()).hexdigest()=="08df2eede758f52f2d4e8a5e5d5026f96b4cc4ed114c5af70892f643b529ff18"
assert hashlib.sha256((r/"source_preparation.json").read_bytes()).hexdigest()=="6e15c3d63328f11fe60e92c6d90e1befb5b3c05f998d6b877e3f6e8d852802e2"
cid="8abe032106a97911ef6fb04503e5000bbbf03e1e67394a8f01baf1c5ad206bd0"
d=json.loads(subprocess.check_output(["docker","inspect",cid]))[0]
assert d["Id"]==cid and d["State"]["Status"]=="exited" and d["State"]["ExitCode"]==0
assert not d["State"]["OOMKilled"]
end=json.loads((t/"output/verification/terminal.json").read_bytes())
assert end["status"]=="completed" and end["sequence_numeric_passed"] is True and end["verified_scratch_released"] is True
free=shutil.disk_usage(r).free
mem={line.split(":")[0]:int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()}
assert free>8*1024**3+32*1024**2 and mem["MemAvailable"]>8*1024**3
assert not (r/"source7-approved-once").exists()
with (r/"source7-fresh-admission-once.json").open("x") as f:
 json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),successful_numeric_container_id=cid,free_bytes=free,MemAvailable=mem["MemAvailable"],automatic_retry=False),f,indent=2)
PY
mkdir "$record_dir"
print -r -- 'sequence=0094 attempt_limit=1 automatic_retry=false Mac_SHA_or_numeric_computation=false' > "$record_dir/client-scope.txt"
/bin/date -u '+%Y-%m-%dT%H:%M:%SZ' > "$record_dir/client-start-UTC.txt"
/usr/bin/stat -f '%N|%d:%i:%z:%m:%c' "${source_files[@]}" > "$record_dir/source-before-metadata.txt"
trap 'print -r -- client_interrupted=true > "$record_dir/client-interrupted.txt"; exit 130' INT TERM HUP
set +e
cat "${source_files[@]}" | ssh -o BatchMode=yes -o ConnectTimeout=15 -o Compression=no lbin@10.100.35.112 \
  'python3 /home/lbin/rbf-approved0094-Linux-collection-preparation-20261106/verify0094_original7_stream_prepared.py /home/lbin/rbf-approved0094-Linux-collection-preparation-20261106/source7-approved-once 8abe032106a97911ef6fb04503e5000bbbf03e1e67394a8f01baf1c5ad206bd0' \
  > "$record_dir/receiver.stdout.log" 2> "$record_dir/receiver.stderr.log"
client_status=$?
set -e
print -r -- "$client_status" > "$record_dir/actual-client-exit-code.txt"
/bin/date -u '+%Y-%m-%dT%H:%M:%SZ' > "$record_dir/client-finished-UTC.txt"
trap - INT TERM HUP
if (( client_status != 0 )); then
  print -u2 -- 'Transfer failed; preserve this attempt and do not retry.'
  exit "$client_status"
fi
/usr/bin/stat -f '%N|%d:%i:%z:%m:%c' "${source_files[@]}" > "$record_dir/source-after-metadata.txt"
before_metadata=$(/bin/cat "$record_dir/source-before-metadata.txt")
after_metadata=$(/bin/cat "$record_dir/source-after-metadata.txt")
test "$before_metadata" = "$after_metadata"
print -r -- 'actual_client_exit_zero=true original_child_metadata_stability_check_passed=true receiver_full_SHA_EOF_still_required=true' > "$record_dir/client-success.txt"
# Calculate the completed receiver receipt SHA on 112 only.
source7_pin=$(ssh -o BatchMode=yes -o ConnectTimeout=15 lbin@10.100.35.112 \
  "python3 -c 'from pathlib import Path; import hashlib; print(hashlib.sha256(Path(\"/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106/source7-approved-once/complete-source-seven.json\").read_bytes()).hexdigest())'")
[[ ${#source7_pin} == 64 && "$source7_pin" != *[^0-9a-f]* ]]
names=(client-scope.txt client-start-UTC.txt client-finished-UTC.txt actual-client-exit-code.txt client-success.txt source-before-metadata.txt source-after-metadata.txt)
for name in "${names[@]}"; do
  [[ -f "$record_dir/$name" && ! -L "$record_dir/$name" ]]
  size=$(/usr/bin/stat -f '%z' "$record_dir/$name")
  (( size > 0 && size <= 65536 ))
done
{
  for name in "${names[@]}"; do
    size=$(/usr/bin/stat -f '%z' "$record_dir/$name")
    printf 'FILE %s %s\n' "$name" "$size"
    cat "$record_dir/$name"
  done
  printf 'END\n'
} | ssh -o BatchMode=yes -o ConnectTimeout=15 -o Compression=no lbin@10.100.35.112 \
  "python3 -c 'from pathlib import Path; import hashlib,runpy,sys; p=Path(\"/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106/receive0094_actual_client_metadata_once_prepared.py\"); assert hashlib.sha256(p.read_bytes()).hexdigest()==\"8f87c78002bed539821c280ae020129b78bd7fbac95906de18442e3f692966ef\"; sys.argv=[str(p),\"--expected-source7-SHA256\",\"$source7_pin\"]; runpy.run_path(str(p),run_name=\"__main__\")'" \
  > "$record_dir/client-closure.stdout.log" 2> "$record_dir/client-closure.stderr.log"
print -r -- 'Original7 SHA/EOF and actual client closure completed on112; collection has not been launched.'
