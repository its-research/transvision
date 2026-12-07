# Candidate Linux controls

2026-11-04 13:45 +08:00. User authorized candidate validation on 112 without modifying live tasks or computing on Mac.

Ten synthetic Linux controls passed. Same-attempt identical duplicates succeed. Unknown existing equal-byte files fail during both pre-scan and extraction. A replacement inode with identical bytes is rejected; the candidate now records device/inode ownership after restoration. Changes to owned content, archive content, mode, or type fail. Traversal and existing symlink parents fail.

Final candidate SHA (computed on 112): a19ca9fa9ff1697eb13753f66c1a227ddc2f56e94ac44187453129dcd94dbe3e. Result report SHA: c64afa02276ec66cc166fe4b9cc9e011d2b3c63d0c019ed3188fc6ff26281010. Saved report was streamed back to 112 for full reverse SHA verification. No Mac SHA or tests ran.

This qualifies the tested ownership/conflict rules only. Original frozen archives were not restored, the final bootstrap is not yet integrated, and neither the software matrix nor model qualification was rerun. Original model, batch, input, budget and numerical tolerances remain unchanged. Same-attempt duplicates retain original tar ordering; this does permit a verified identical duplicate write and is not an absolute no-overwrite claim. It is not a defense against arbitrary concurrent privileged mutation.

0033 read-only observation at 13:43:51: running, wall elapsed 4h00m30s, process CPU cumulative 4h24m25s; actual trajectory milestone advanced from 75 to 100/189. At 13:45:15, a 5.00027-second sample showed +5.0 CPU seconds, cumulative 15,949.61 CPU seconds. CPU time is separate from wall time. Exact current event and ETA remain unknown. Original task remained running and unmodified.

Next: integrate into a separately pinned bootstrap and validate original archive manifests/order and upload interface before any software retry. No software retry was performed under this control-only validation.
