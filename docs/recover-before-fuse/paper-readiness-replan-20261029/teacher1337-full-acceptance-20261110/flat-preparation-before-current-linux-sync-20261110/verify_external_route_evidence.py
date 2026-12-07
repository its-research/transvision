"""Linux-only full readback of externally saved registered small artifacts."""
from pathlib import Path
import datetime
import hashlib
import json
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize and len(sys.argv) == 3
    profile, external = sys.argv[1:]
    assert profile in ('5090','2080ti')
    assert Path(external).is_absolute()
    path = ROOT/('four-gpu-route-readback-'+profile+'-once/readback-proof.json')
    proof = json.loads(path.read_bytes())
    assert proof['all_registered_artifacts_full_SHA_read_back_on112'] is True
    checked = {}
    for name,pin in sorted(proof['files'].items()):
        assert Path(name).name == name and name not in ('.','..')
        assert type(pin['bytes']) is int and 0 <= pin['bytes'] < 1024**2
        raw = sys.stdin.buffer.read(pin['bytes'])
        assert len(raw) == pin['bytes'] and hashlib.sha256(raw).hexdigest() == pin['sha256'],name
        checked[name] = pin
    assert sys.stdin.buffer.read(1) == b''
    result = dict(at=datetime.datetime.now().astimezone().isoformat(),profile=profile,
                  task_id=proof['task_id'],external_directory=external,files=checked,exact_EOF=True,
                  all_external_saved_files_match_registered_complete_SHA_on112=True,
                  Mac_SHA_or_numeric_computation=False,actual_client_exit_observation_separate=True)
    with (ROOT/('four-gpu-route-external-readback-'+profile+'.json')).open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps(dict(profile=profile,task_id=proof['task_id'],verified_files=len(checked),
                          all_external_saved_files_match_registered_complete_SHA_on112=True,exact_EOF=True)))


if __name__ == '__main__':
    main()
