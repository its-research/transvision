#!/bin/zsh
# Run only after the real saved external copy succeeded. SHA runs on112 only.
set -euo pipefail
[[ $# == 1 ]] || exit 2
manifest_pin="$1"
[[ ${#manifest_pin} == 64 && "$manifest_pin" != *[^0-9a-f]* ]] || exit 2
base='/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029'
saved="$base/0040-final-external-readback-20261106"
archive="$saved/collected-small-results.tar"
[[ -f "$saved/opaque-copy-finished.txt" && -f "$archive" && ! -L "$archive" ]] || exit 3
[[ ! -e "$saved/reverse-readback-start-UTC.txt" ]] || exit 3
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$saved/reverse-readback-start-UTC.txt"
stat -f '%N|%d:%i:%z:%m:%c' "$archive" > "$saved/reverse-before-metadata.txt"
cat "$archive" | ssh -o BatchMode=yes -o ConnectTimeout=10 -o Compression=no lbin@10.100.35.112 \
  "python3 -c 'from pathlib import Path; import hashlib,runpy,sys; p=Path(\"/home/lbin/rbf-approved0040-terminal-collection-preparation-20261106/preserve0040_small_outputs_prepared.py\"); assert hashlib.sha256(p.read_bytes()).hexdigest()==\"05db218c2c7e4c6c19d4e12a92ad4b4240d9fd3f0d8716933154df4bf9bd5525\"; sys.argv=[str(p),\"--stage\",\"verify-saved\",\"--expected-SHA256\",\"$manifest_pin\"]; runpy.run_path(str(p),run_name=\"__main__\")'" \
  > "$saved/reverse-readback.stdout.log" 2> "$saved/reverse-readback.stderr.log"
stat -f '%N|%d:%i:%z:%m:%c' "$archive" > "$saved/reverse-after-metadata.txt"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$saved/reverse-readback-finished-UTC.txt"
printf '%s\n' 'actual_reverse_pipeline_exit_zero=true saved_file_metadata_stability_and_remote_proof_still_require_review=true' > "$saved/reverse-pipeline-exit-zero.txt"
# Never automatically retry. No extraction, hashing, compression, or deletion on Mac.
