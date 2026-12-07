"""Container entry; only declared input bytes enter the exclusive bundle."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from receive_input_bundle_candidate import receive


def main():
    root, output = Path('/job'), Path('/output')
    contract = json.loads((root/'qualification-contract.json').read_bytes())
    resources = contract['resource_contract']
    assert os.sched_getaffinity(0) == set(resources['CPU_affinity'])
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['NVIDIA_VISIBLE_DEVICES'] == 'void'
    cg = Path('/sys/fs/cgroup')
    assert int((cg/'memory.max').read_text()) == resources['RAM_bytes']
    assert int((cg/'memory.swap.max').read_text()) == resources['swap_bytes'] == 0
    quota, period = map(int, (cg/'cpu.max').read_text().split())
    assert quota == period
    resource.setrlimit(resource.RLIMIT_AS, (resources['RAM_bytes'],)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (contract['max_input_bytes'],)*2)
    manifest_raw = (root/'manifest.json').read_bytes()
    pin = hashlib.sha256(manifest_raw).hexdigest()
    assert pin == contract['manifest_sha256']
    manifest = json.loads(manifest_raw)
    stream = sys.stdin.buffer
    request_raw = stream.readline(1024**2+1)
    assert len(request_raw) <= 1024**2 and request_raw.endswith(b'\n')
    request = json.loads(request_raw)
    assert request['manifest_sha256'] == pin
    assert request['payload_bytes'] == manifest['total_bytes'] == contract['expected_bytes']
    assert len(manifest['files']) == contract['expected_files']
    result = {'status': 'failed', 'scientific_acceptance': False}
    try:
        proof = receive(stream, output/'bundle', manifest, max_bytes=contract['max_input_bytes'])
        result.update(proof, status='completed', manifest_sha256=pin,
                      memory_peak_bytes=int((cg/'memory.peak').read_text()))
    except BaseException as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        with (output/'terminal.json').open('x') as dst:
            json.dump(result, dst, indent=2)
            dst.flush()
            os.fsync(dst.fileno())


if __name__ == '__main__':
    main()
