#!/bin/zsh
# Prepared only. Mac transports bytes/metadata; all SHA and closure checks run on112.
set -euo pipefail
if (( $# != 1 )); then
  print -u2 -- 'Require actual complete-source-seven.json SHA256 calculated on112.'
  exit 2
fi
source7_pin="$1"
if [[ ${#source7_pin} != 64 || "$source7_pin" == *[^0-9a-f]* ]]; then
  print -u2 -- 'Invalid source7 SHA256 argument.'
  exit 2
fi
record='/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/0040-original7-opaque-client-observed-once'
files=(client-scope.txt client-start-UTC.txt client-finished-UTC.txt actual-client-exit-code.txt client-success.txt source-before-metadata.txt source-after-metadata.txt)
# Do not invent missing success or exit records; receiver validates their exact bytes.
for name in "${files[@]}"; do
  [[ -f "$record/$name" && ! -L "$record/$name" ]] || exit 3
  size=$(stat -f '%z' "$record/$name")
  (( size > 0 && size <= 65536 )) || exit 3
done
{
  for name in "${files[@]}"; do
    size=$(stat -f '%z' "$record/$name")
    printf 'FILE %s %s\n' "$name" "$size"
    cat "$record/$name"
  done
  printf 'END\n'
} | ssh -o BatchMode=yes -o ConnectTimeout=10 -o Compression=no lbin@10.100.35.112 \
  "python3 -c 'from pathlib import Path; import hashlib,runpy,sys; p=Path(\"/home/lbin/rbf-approved0040-terminal-collection-preparation-20261106/receive0040_actual_client_metadata_once_prepared.py\"); assert hashlib.sha256(p.read_bytes()).hexdigest()==\"039d5d3e1c28c2753383f28829fec72cbde1d3fe6737d5309500829ef6fd4ba5\"; sys.argv=[str(p),\"--expected-source7-SHA256\",\"$source7_pin\"]; runpy.run_path(str(p),run_name=\"__main__\")'"
# Receiver's exclusive directory is the attempt claim. Never automatically retry.
