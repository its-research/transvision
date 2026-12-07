# SparseCoop original runtime overlap diagnostic

Verified 2026-11-04 13:38 +08:00. The specifically authorized single read-only diagnostic completed on 112 at 13:28, after starting at 13:27:29 (about 31 seconds).

All three original compressed archive SHA values passed. There are 985 cross-archive repeated non-directory paths; all have equal content and equal compared type, mode, UID/GID and link fields. No content conflicts were found. This comparison does not establish equality of mtime or all PAX metadata, and does not admit existing worker files.

The original bootstrap rejects every cross-archive repeated file, explaining its observed rejection while scanning the second archive. This is a restoration-entry defect; the software matrix and model qualification did not run.

Both diagnostic-result.json (14,891 bytes) and all-overlaps.json (642,687 bytes) were copied to this directory and streamed back to 112. Remote SHA computation confirmed the saved bytes against the original result SHA values. Mac performed byte transport only.

The candidate safe_owned_runtime_restoration.py exists but is not qualified or deployed. Proposed handling retains original archive extraction order and permits duplicate restoration only for exact, independently checked files created by that same attempt; unknown existing files and conflicts remain rejected. It still needs Linux controls and concrete publication/retry authorization. This diagnostic approval does not authorize a software-matrix retry.

Existing 0033 was checked read-only at 13:38:13 +08:00: running since 09:43:21, elapsed 3h54m52s, process CPU cumulative 4h18m47s. Latest trajectory milestone remains 75/189, with coarse logging every 25 events; current exact event and completion ETA are unknown. CPU growth alone does not prove useful progress. No task was stopped, restarted or modified.
