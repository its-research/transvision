"""Linux-only preparation of a small synthetic A100 probe; no dispatch."""
from pathlib import Path
import base64
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
EXPECTED = {'restrict_numerical_child.py': '52ca1b43018141e084d56a2f9508f7e9ef23c7b0c9947492c5a3539aa349edd1',
            'probe_child_restrictions.py': '32be8a51e368b662c20449915a1a1fe353139feff66f585919ba3ae73f668107'}


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    sources = {}
    for name, pin in EXPECTED.items():
        raw = (ROOT / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin
        compile(raw, name, 'exec')
        sources[name] = dict(bytes=len(raw), sha256=pin, base64=base64.b64encode(raw).decode())
    t = json.loads((ROOT / 'child-isolation-probe-terminal.json').read_bytes())
    assert t['state']['ExitCode'] == 0 and not t['state']['OOMKilled']
    raw = (ROOT / 'a100_child_isolation_entry.template.py').read_text()
    assert raw.count('__SOURCES_JSON__') == 1
    entry = raw.replace('__SOURCES_JSON__', repr(sources)).encode()
    compile(entry, 'a100_child_isolation_entry.py', 'exec')
    with (ROOT / 'a100_child_isolation_entry.py').open('xb') as f:
        f.write(entry)
    plan = dict(entry_bytes=len(entry), entry_SHA256=hashlib.sha256(entry).hexdigest(),
                entry='a100_child_isolation_entry.py',
                image='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb',
                queue='9350f33af13a448da8339eb7bea52fdf', API='http://10.100.35.118:8008',
                destination='http://10.100.34.118:8081', synthetic_only=True,
                teacher_data_opened=False, numerical_execution=False,
                extra_privileges=False, host_policy_modified=False, existing_tasks_modified=False,
                Task_created=False, automatic_retry=False,
                actual_user_instruction='继续完成teacher1337的全部验收，先收口0094并更新合格索引，再推进剩余22个序列。',
                scope='preparatory synthetic isolation check; real remaining22 execution awaits index24')
    with (ROOT / 'a100-child-isolation-plan.json').open('x') as f:
        json.dump(plan, f, indent=2)
    print(json.dumps(plan))


if __name__ == '__main__':
    main()
