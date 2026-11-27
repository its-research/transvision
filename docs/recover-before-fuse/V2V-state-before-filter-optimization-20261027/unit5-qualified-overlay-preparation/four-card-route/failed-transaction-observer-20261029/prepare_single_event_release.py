"""Seal a reviewable source-only candidate. Never calls ClearML or runs a real event."""
import ast
import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from single_event_common import record, require, sha

HERE=Path(__file__).resolve().parent


def main():
    test=subprocess.run([sys.executable,'-B',str(HERE/'test_single_event_contract.py')],capture_output=True,text=True)
    require(test.returncode==0,'single-event software controls failed: '+test.stderr[-1000:])
    lines=test.stderr.splitlines()
    count=int(next(x.split()[1] for x in lines if x.startswith('Ran ')))
    controls=dict(at=datetime.datetime.now().astimezone().isoformat(),test_count=count,all_passed=True,
                  production_runtime_imported=False,real_event_executed=False,stdout=test.stdout,stderr=test.stderr,
                  source=record(HERE/'test_single_event_contract.py'))
    with (HERE/'single-event-software-controls.json').open('x') as stream:
        json.dump(controls,stream,indent=2);stream.write('\n')
    paths={name:HERE/name for name in ('capacity_observer.py','single_event_common.py','run_single_event.py',
                 'diagnostic_clearml_entry.py','single-event-contract.json','collect_single_event.py')}
    paths['unit5-qualified-output-prefilter-bootstrap.py']=HERE.parent/'unit5-qualified-output-prefilter-bootstrap.py'
    members={name:record(path) for name,path in paths.items()}
    package=HERE/'single-event-candidate.tar.gz'
    with package.open('xb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as tar:
        for name in sorted(paths):
            data=paths[name].read_bytes();info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o444;info.mtime=0
            tar.addfile(info,io.BytesIO(data))
    seen=set()
    with tarfile.open(package,'r:gz') as tar:
        for member in tar:
            require(member.isfile() and member.name in members and member.name not in seen,'candidate inventory differs')
            data=tar.extractfile(member).read();pin=members[member.name]
            require(len(data)==pin['bytes'] and hashlib.sha256(data).hexdigest()==pin['sha256'],'candidate member readback differs')
            seen.add(member.name)
    require(seen==set(members),'candidate members missing')
    pin=record(package);contract=record(HERE/'single-event-contract.json')
    loader=(f'PACKAGE_BYTES={pin["bytes"]}\nPACKAGE_SHA={pin["sha256"]!r}\nCONTRACT_SHA={contract["sha256"]!r}\nMEMBERS={members!r}\n'+
            (HERE/'remote_loader_template.py').read_text())
    ast.parse(loader)
    with (HERE/'single-event-remote-loader.py').open('x') as stream:stream.write(loader)
    helpers={name:record(HERE/name) for name in ('single-event-remote-loader.py','release_single_event_once.py','collect_single_event.py','single_event_common.py')}
    for path in HERE.glob('*.py'):ast.parse(path.read_text())
    result=dict(at=datetime.datetime.now().astimezone().isoformat(),scope='one original failed unit5 transaction272 on a fresh copy; not complete replay',
                contract=contract,package=pin,package_members=members,helpers=helpers,
                source_and_input_readback=record(HERE/'single-event-input-readback.json'),
                original_admission_prefix=record(HERE/'single-event-admission-prefix-proof.json'),
                observer_software_controls=18,single_event_software_controls=count,
                software_controls=record(HERE/'single-event-software-controls.json'),
                package_complete_member_SHA_readback=True,concrete_entry_and_collector_ready=True,
                original_failed_task='d730774aadd849879a2f3e8244f87f2b',
                publication_destination='http://10.100.34.118:8081',
                physical_route='one empty ubuntu26-2 four-card worker; both halves and whole8 must be freshly idle; original GPU/resource/numeric admission retained',
                source_database_modified=False,teacher_modified=False,publication_started=False,execution_started=False,
                publication_and_new_failed_diagnostic_specific_authority_required=True,
                scientific_acceptance=False,automatic_retry=False,goal_complete=False)
    with (HERE/'single-event-release-readiness.json').open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('package_members','helpers')}))


if __name__=='__main__':main()
