"""Package exact independent CPU reader sources; never launch verification.

Original absolute namespaces are recorded, not rewritten. Input/cache assets,
archive member indexes and real CPU/shared-storage admission remain separate.
"""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
EVIDENCE=Path('/Volumes/Data/test/recover-before-fuse')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    output=HERE/'cpu-reader-source-package-v3-20261021'
    assert not output.exists()
    opened=set()
    def audit(event,args):
        if event=='open' and isinstance(args[0],str):
            path=Path(args[0]).absolute()
            if ((path.is_relative_to(EVIDENCE) or path.is_relative_to(REPO))
                    and path.suffix!='.pyc' and path.is_file()):
                opened.add(path)
    sys.addaudithook(audit)
    sys.path.insert(0,str(HERE))
    from load_recovery_off_oracles import load
    loaded=load()
    assert len(loaded['oracles'])==5
    files={p for p in opened if p.is_relative_to(EVIDENCE/'source-freezes') or p.is_relative_to(REPO)}
    # Source gates also read software qualification evidence outside freezes.
    # Record those exact bytes too, without replay/cache or model reconstruction.
    files.update(opened)
    for name in ('verify_full_outputs.py','verify_semantic_outputs.py','verify_semantic_sequence.py',
                 'bind_semantic_database.py','join_semantic_reports.py','load_recovery_off_oracles.py',
                 'verify_indexed_archive.py','inspect_terminal_storage.py',
                 'full-submission.json','submitted-verification-plan.json',
                 'streamed_CPU_pipeline.py','factor_rows.py','restore_CPU_inputs.py',
                 'preflight_CPU_runtime.py'):
        files.add(HERE/name)
    files.add(REPO/'docs/recover-before-fuse/seed2027-rerun-acceptance-20261008/semantic_sequence_adapter_candidate.py')
    rows=[]
    for path in sorted(files):
        assert not any(p.is_symlink() for p in (path,*path.parents))
        if path.is_relative_to(REPO):
            name='repo/'+str(path.relative_to(REPO))
        else:
            assert path.is_relative_to(EVIDENCE)
            name='evidence/'+str(path.relative_to(EVIDENCE))
        rows.append(dict(original_path=str(path),member=name,bytes=path.stat().st_size,sha256=sha(path)))
    assert rows and len({r['member'] for r in rows})==len(rows)
    output.mkdir()
    archive=output/'sources.tar.gz'
    with tarfile.open(archive,'x:gz',compresslevel=6) as target:
        for row in rows:
            raw=Path(row['original_path']).read_bytes()
            assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
            member=tarfile.TarInfo(row['member']);member.size=len(raw);member.mtime=0
            target.addfile(member,io.BytesIO(raw))
    with tarfile.open(archive,'r|gz') as target:
        seen=set()
        for member in target:
            expected=next(r for r in rows if r['member']==member.name)
            assert member.isfile() and member.name not in seen
            seen.add(member.name)
            raw=target.extractfile(member).read()
            assert len(raw)==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256']
        assert seen=={r['member'] for r in rows}
    assert all(sha(row['original_path'])==row['sha256'] for row in rows)
    report=dict(files=rows,bytes=sum(r['bytes'] for r in rows),archive_bytes=archive.stat().st_size,
                archive_sha256=sha(archive),builder_sha256=sha(Path(__file__)),
                oracle_software=loaded['software'],all_five_oracles_source_gate_passed=True,
                complete_source_member_byte_readback=True,original_absolute_namespaces_preserved=True,
                raw_cache_and_input_assets_included=False,remote_environment_admitted=False,
                scientific_acceptance=False)
    (output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','oracle_software')}))


if __name__=='__main__':main()
