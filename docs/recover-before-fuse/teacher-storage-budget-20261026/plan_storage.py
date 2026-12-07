"""Read-only full-cohort storage accounting; never grants execution admission."""
import argparse, hashlib, json
from pathlib import Path

def read_bound(path, expected):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("source SHA mismatch")
    return json.loads(raw)

def budget(manifest, transport):
    rows=manifest["rows"]
    if len(rows)!=46 or len({r["sequence_id"] for r in rows})!=46:
        raise ValueError("complete distinct 46 sequences required")
    package=transport["remote_readback"]
    members=package["members"]
    runtime=sum(v["bytes"] for k,v in members.items() if k.startswith("runtime/"))
    references=sum(v["bytes"] for k,v in members.items() if k.startswith("references/"))
    shared=package["bytes"]+references
    details=[]
    for row in rows:
        archive=row["archive_bytes"]
        expanded=sum(m["bytes"] for m in row["storage"]["members"])
        if archive<=0 or expanded<=0:
            raise ValueError("positive input sizes required")
        details.append(dict(sequence_id=row["sequence_id"], archive_bytes=archive,
                            expanded_bytes=expanded, per_sequence_runtime_bytes=runtime,
                            remote_known_bytes=shared+archive+expanded+runtime))
    total_archives=sum(r["archive_bytes"] for r in details)
    peak=max(details,key=lambda r:r["remote_known_bytes"])
    return dict(kind="input_storage_lower_bound_not_execution_admission", sequences=details,
        canonical_external_archives_bytes=total_archives,
        shared_remote_package_and_references_bytes=shared,
        peak_sequence=peak["sequence_id"], remote_known_peak_bytes=peak["remote_known_bytes"],
        external_canonical_plus_remote_known_peak_bytes=total_archives+peak["remote_known_bytes"],
        full_retention_input_bytes=sum(r["archive_bytes"]+r["expanded_bytes"] for r in details),
        unknown_additional_bytes=["SQLite temporary sorting and oracle peak", "reports and logs",
          "transfer staging overlap", "filesystem allocation overhead", "host and concurrent-job reserve",
          "existing retained datasets and failed results"],
        assumes_previous_disposable_staging_released_after_verified_return=True,
        staging_release_implemented=False, execution_admitted=False, cleanup_performed=False)

def main():
    p=argparse.ArgumentParser()
    for n in ("manifest","manifest-sha","transport","transport-sha","output"):
        p.add_argument("--"+n,required=True)
    a=p.parse_args()
    result=budget(read_bound(a.manifest,a.manifest_sha),read_bound(a.transport,a.transport_sha))
    result["source_SHA"]={a.manifest:a.manifest_sha,a.transport:a.transport_sha}
    with Path(a.output).open("x") as f:
        json.dump(result,f,indent=2);f.write("\n")
if __name__=="__main__":main()
