# Prepared only; no transfer occurs until this wrapper is explicitly executed.
# Mac performs opaque transport, text logging and file metadata observation only.
set -euo pipefail
entry_dir=${0:A:h}
entry="$entry_dir/0040-approved-original7-opaque-transport-20261106.zsh"
record_dir="$entry_dir/0040-original7-opaque-client-observed-once"
test -f "$entry" && test ! -L "$entry"
# Exclusive attempt directory. Preserve every failed or interrupted attempt.
mkdir "$record_dir"
print -r -- 'sequence=0040' 'attempt_limit=1' 'automatic_retry=false' \
  'Mac_SHA_or_numeric_computation=false' > "$record_dir/client-scope.txt"
/bin/date -u '+%Y-%m-%dT%H:%M:%SZ' > "$record_dir/client-start-UTC.txt"
source_root=/Volumes/Data/test/recover-before-fuse/teacher1337-remaining23-rank4-source-once-20261028/original/0040
source_files=( "$source_root/audit.jsonl" "$source_root/plan.json"
  "$source_root/predictions.jsonl" "$source_root/receipt.json"
  "$source_root/resources.json" "$source_root/sequence-0.sqlite"
  "$source_root/timings.json" )
/usr/bin/stat -f '%N|%d:%i:%z:%m:%c' "${source_files[@]}" > "$record_dir/source-before-metadata.txt"
record_interruption() {
  print -r -- 'client_interrupted=true' > "$record_dir/client-interrupted.txt"
  exit 130
}
trap record_interruption INT TERM HUP
set +e
/bin/zsh "$entry" > "$record_dir/client.stdout.log" 2> "$record_dir/client.stderr.log"
client_status=$?
set -e
print -r -- "$client_status" > "$record_dir/actual-client-exit-code.txt"
/bin/date -u '+%Y-%m-%dT%H:%M:%SZ' > "$record_dir/client-finished-UTC.txt"
trap - INT TERM HUP
if (( client_status != 0 )); then
  print -r -- 'Transport did not pass; preserve evidence and do not retry automatically.' >&2
  exit "$client_status"
fi
/usr/bin/stat -f '%N|%d:%i:%z:%m:%c' "${source_files[@]}" > "$record_dir/source-after-metadata.txt"
before_metadata=$(<"$record_dir/source-before-metadata.txt")
after_metadata=$(<"$record_dir/source-after-metadata.txt")
test "$before_metadata" = "$after_metadata"
# The original child uses pipefail and checks metadata before returning zero.
# Receiver SHA/EOF proof must still be checked independently on112.
print -r -- 'actual_client_exit_zero=true' \
  'original_child_metadata_stability_check_passed=true' \
  'receiver_full_SHA_EOF_still_required=true' > "$record_dir/client-success.txt"
print -r -- "Client evidence saved: $record_dir"
