"""Run on112 only: software protocol checks, not SparseCoop qualification."""
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
from fetch_heap_release import FetchThenRelease, bind_glibc_trim, install_child_fetch_release


def main():
    checks = []
    calls = []
    value = {'payload': bytearray(range(64))}

    def original(*args, **kwargs):
        calls.append(('fetch', args, kwargs))
        return value

    def trim():
        calls.append(('trim',))
        return 1

    def receipt(row):
        calls.append(('receipt', row))

    wrapped = FetchThenRelease(original, trim, receipt)
    assert wrapped(3, flag=True) is value
    assert calls == [('fetch', (3,), {'flag': True}), ('trim',),
                     ('receipt', {'fetch_calls': 1, 'trim_result': 1})]
    assert value['payload'] == bytearray(range(64))
    checks.append('original args kwargs identity data and callback order retained')
    assert wrapped(3, flag=True) is value and wrapped.calls == 2
    assert len([r for r in calls if r[0] == 'fetch']) == 2
    checks.append('no fetch-result cache or deduplication')
    for exception in [ValueError('original'), StopIteration('original')]:
        calls.clear()
        def broken():
            raise exception
        try:
            FetchThenRelease(broken, trim, receipt)()
        except BaseException as actual:
            assert actual is exception and not calls
        else:
            raise AssertionError('original exception swallowed')
        checks.append('original exception identity with no later trim ' + type(exception).__name__)
    for returned in [False, True, -1, 2, None]:
        try:
            FetchThenRelease(original, lambda: returned)()
        except RuntimeError:
            pass
        else:
            raise AssertionError('invalid release value accepted')
        checks.append('reject invalid trim return ' + repr(returned))
    for returned in [0, 1]:
        assert FetchThenRelease(original, lambda: returned)() is value
        checks.append('valid trim return ' + str(returned))

    class Kind:
        @staticmethod
        def create_fetcher(*args, **kwargs):
            calls.append(('factory', args, kwargs))
            return SimpleNamespace(fetch=original)

    before_factory = Kind.create_fetcher
    for info, parent in [(None, os.getppid()),
                         (SimpleNamespace(id=0, num_workers=23), os.getppid()),
                         (SimpleNamespace(id=24, num_workers=24), os.getppid()),
                         (SimpleNamespace(id=True, num_workers=24), os.getppid()),
                         (SimpleNamespace(id=0, num_workers=24), os.getpid()),
                         (SimpleNamespace(id=0, num_workers=24), -1)]:
        try:
            install_child_fetch_release(Kind, info, parent, trim)
        except RuntimeError:
            pass
        else:
            raise AssertionError('invalid worker ownership accepted')
        assert Kind.create_fetcher is before_factory
        checks.append('reject invalid worker or parent context without mutation')
    # A real fork proves the patch is confined to the child, using mock fetchers.
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            calls.clear()
            proof = install_child_fetch_release(Kind, SimpleNamespace(id=0, num_workers=24),
                                                 os.getppid(), trim, receipt)
            fetcher = Kind.create_fetcher('map', arg=2)
            assert fetcher.fetch(11) is value
            assert calls[0] == ('factory', ('map',), {'arg': 2})
            assert calls[1][0] == 'fetch' and calls[2] == ('trim',)
            try:
                install_child_fetch_release(Kind, SimpleNamespace(id=0, num_workers=24),
                                           os.getppid(), trim)
            except RuntimeError:
                pass
            else:
                raise AssertionError('double installation accepted')
            os.write(write_fd, json.dumps(proof).encode())
        except BaseException as exc:
            os.write(write_fd, json.dumps({'error': repr(exc)}).encode())
            os._exit(1)
        os._exit(0)
    os.close(write_fd)
    raw = os.read(read_fd, 65536)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, raw
    child = json.loads(raw)
    assert child['pid'] == pid and child['parent_pid'] == os.getpid()
    assert Kind.create_fetcher is before_factory and not hasattr(Kind, '_rbf_heap_release_owner')
    checks.append('real fork child wraps factory; parent remains unchanged')
    checks.append('original factory and bound fetch forwarded exactly')
    checks.append('second child installation rejected')
    state = random.getstate()
    release = bind_glibc_trim()
    for _ in range(4):
        assert release() in (0, 1)
    assert random.getstate() == state and value['payload'] == bytearray(range(64))
    checks.append('actual glibc trim binds and preserves Python RNG and live payload')
    result = dict(checks=checks, control_count=len(checks), child_software_proof=child,
                  candidate_sha256=hashlib.sha256(Path('fetch_heap_release.py').read_bytes()).hexdigest(),
                  actual_SparseCoop_pipeline_executed=False, original_PyTorch_worker_factory_not_yet_verified=True,
                  full_batch_layout_RNG_control_still_required=True, memory_benefit_proven=False,
                  native_eight_rank_qualified=False, model_executed=False, Mac_computation=False)
    Path('software-controls.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
