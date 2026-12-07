"""Container entry; only declared input bytes enter the exclusive bundle."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from receive_semantic_input_bundle_candidate import receive
from receive_pinned_manifest_frame_candidate import receive_manifest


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
    resource.setrlimit(resource.RLIMIT_FSIZE, (max(contract['max_input_bytes'], contract['manifest_frame_bytes']),)*2)
    stream = sys.stdin.buffer
    request_raw = stream.readline(1024**2+1)
    assert len(request_raw) <= 1024**2 and request_raw.endswith(b'\n')
    request = json.loads(request_raw)
    pin = contract['manifest_sha256']
    assert request['manifest_sha256'] == pin
    assert request['payload_bytes'] == contract['expected_bytes'] + contract['manifest_frame_bytes']
    receive_manifest(stream, output/'manifest.json',
                     expected_bytes=contract['manifest_frame_bytes'], expected_sha256=pin)
    manifest = json.loads((output/'manifest.json').read_bytes())
    assert manifest['total_bytes'] == contract['expected_bytes']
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
