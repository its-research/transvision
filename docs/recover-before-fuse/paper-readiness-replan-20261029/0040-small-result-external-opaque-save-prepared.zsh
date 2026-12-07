#!/bin/zsh
# Prepared only; no Mac SHA, JSON parsing, extraction or numerical computation.
set -euo pipefail
base='/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029'
saved="$base/0040-final-external-readback-20261106"
remote='/home/lbin/rbf-approved0040-terminal-collection-preparation-20261106/external-preservation-once'
[[ $# == 1 && "$1" == 'save-existing-qualified-pack-once' ]] || exit 2
[[ -d /Volumes/Data/test/recover-before-fuse && ! -e "$saved" ]] || exit 3
# The actual prepared pack must already exist after successful collection.
# No automatic pack invocation or retry; partial destination is preserved.
ssh -o BatchMode=yes -o ConnectTimeout=10 lbin@10.100.35.112 \
  "test -f '$remote/prepared-archive.json' && test -f '$remote/archive-member-manifest.json' && test -f '$remote/collected-small-results.tar'"
mkdir "$saved"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$saved/opaque-copy-start-UTC.txt"
for name in prepared-archive.json archive-member-manifest.json collected-small-results.tar; do
  ssh -o BatchMode=yes -o ConnectTimeout=10 -o Compression=no lbin@10.100.35.112 "cat '$remote/$name'" > "$saved/$name"
done
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$saved/opaque-copy-finished-UTC.txt"
stat -f '%N|%d:%i:%z:%m:%c' "$saved/prepared-archive.json" "$saved/archive-member-manifest.json" "$saved/collected-small-results.tar" > "$saved/opaque-saved-file-metadata.txt"
printf '%s\n' 'opaque_copy_finished=true SHA_not_checked_on_Mac=true independent_reverse_readback_still_required=true' > "$saved/opaque-copy-finished.txt"
