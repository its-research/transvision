"""Build a new source-only control tree on112. Never launch numerical work.

Retains old controls/results and writes a distinct manifest. Exact reversible
transformations retain the original ordered selection and all driver gates.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys

OLD = Path('/home/lbin/rbf-full0087-optimized-pair-20261109-once/control')
CACHE = Path('/home/lbin/rbf-witness-cache-controls-once-20261109')
WORKER = Path('/home/lbin/rbf-cached-worker-timing-controls-once-20261109')
OUT = Path('/home/lbin/rbf-cached-full-driver-preparation-once-20261109')
POOL_SHA = '31617282a9439c93d955ca36c29cebdb186b3e7c52665a97809c6a1e6ab1c867'
PINS = {
    'source_bound_witness_cache_candidate.py': (CACHE, '91ac4f6bfbb1989038cc9438dcdea92a5a9cddacee64f7c15b5a57582f4c28d0'),
    'cached_teacher_worker_prepared.py': (WORKER, '6f06e949833c01623a68b574a0fdd210455ea09c7b1e3c0208bec69efd4e43e8'),
    'teacher_call_timing_prepared.py': (WORKER, 'ff935646d0576d888a3a9ae448b021ca771e81b51408f54153d9b808eaa9909a'),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def replace_once(text, before, after):
    require(text.count(before) == 1, 'exact single patch site')
    result = text.replace(before, after, 1)
    require(result.replace(after, before, 1) == text, 'exact patch restoration')
    return result


def main():
    require(sys.platform == 'linux' and __debug__, 'assertions-enabled Linux only')
    require(not OUT.exists(), 'one new preparation directory only')
    OUT.mkdir()
    try:
        manifest_raw = (OLD/'source-manifest.json').read_bytes()
        manifest = json.loads(manifest_raw)
        originals = {}
        for name, pin in manifest['files'].items():
            require(Path(name).name == name, 'ordinary control filename')
            path = OLD/name
            require(not path.is_symlink(), 'ordinary source')
            b = path.read_bytes()
            require(len(b) == pin['bytes'] and sha(b) == pin['sha256'], 'old control manifest binding: '+name)
            originals[name] = b
        require(sha(originals['ordered_teacher_candidate_pool.py']) == POOL_SHA, 'original pool')
        files = dict(originals)
        for name, (root, expected) in PINS.items():
            b = (root/name).read_bytes()
            require(sha(b) == expected, 'qualified helper source: '+name)
            files[name] = b
        files['original_teacher_pool.py'] = originals['ordered_teacher_candidate_pool.py']
        old_pool = files['original_teacher_pool.py'].decode()
        tree = ast.parse(old_pool)
        function = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_one']
        require(len(function) == 1, 'one original worker function')
        lines = old_pool.splitlines(keepends=True)
        node = function[0]
        before = ''.join(lines[node.lineno-1:node.end_lineno])
        after = ('def verify_one(job):\n'
                 '    from cached_teacher_worker_prepared import verify_one as cached_verify\n'
                 '    return cached_verify(job)\n')
        candidate = replace_once(old_pool, before, after)
        initializer_before = 'initializer=initialize_worker,initargs=('
        initializer_after = ('initializer=initialize_cached_worker,initargs=(')
        candidate = replace_once(candidate, initializer_before, initializer_after)
        prefix = ('def initialize_cached_worker(*args):\n'
                  '    from cached_teacher_worker_prepared import initialize_worker as cached_init\n'
                  '    cached_init("original_teacher_pool", "source_bound_witness_cache_candidate",\n'
                  '                128 * 1024**2, *args)\n\n')
        candidate = replace_once(candidate, 'class CandidateVerifierPool:', prefix+'class CandidateVerifierPool:')
        restored = candidate.replace(prefix, '', 1).replace(initializer_after, initializer_before, 1).replace(after, before, 1)
        require(restored == old_pool, 'entire original pool restored exactly')
        files['ordered_teacher_candidate_pool.py'] = candidate.encode()
        new_sha = sha(files['ordered_teacher_candidate_pool.py'])
        driver_name = 'ordered_teacher_complete_driver_control.py'
        original_driver = originals[driver_name].decode()
        new_driver = replace_once(original_driver, "POOL_SHA = '"+POOL_SHA+"'", "POOL_SHA = '"+new_sha+"'")
        files[driver_name] = new_driver.encode()
        # Compare complete class syntax: selection, order, cancellation and
        # returned-schema checks must remain identical, not merely test green.
        old_classes = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(old_pool).body if isinstance(n, ast.ClassDef)}
        new_classes = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(candidate).body if isinstance(n, ast.ClassDef)}
        require(old_classes['OrderedSelection'] == new_classes['OrderedSelection'], 'original ordered selection preserved')
        for name, b in files.items():
            if name.endswith('.py'):
                ast.parse(b); compile(b, name, 'exec')
            with (OUT/name).open('xb') as f:
                f.write(b)
        pins = {name: {'bytes': len(b), 'sha256': sha(b)} for name, b in files.items()}
        (OUT/'source-manifest.json').write_text(json.dumps({'files': pins}, indent=2)+'\n')
        report = dict(original_manifest_SHA256=sha(manifest_raw), candidate_pool_SHA256=new_sha,
                      original_pool_exact_roundtrip=True, original_ordered_selection_AST_equal=True,
                      driver_only_pool_source_pin_changed=True, original_input_factor_postconditions_retained=True,
                      per_worker_cache_bytes=128*1024**2, CPU_RAM_thread_limits_added=False,
                      original_results_preserved=True, control_sources=pins,
                      execution_contract_created=False, numerical_oracle_imported=False,
                      database_read=False, process_pool_started=False, speedup_proven=False,
                      automatic_retry=False)
        (OUT/'preparation.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k != 'control_sources'}))
    except BaseException as error:
        (OUT/'failure.json').write_text(json.dumps({'type': type(error).__name__, 'error': str(error), 'automatic_retry': False})+'\n')
        raise


if __name__ == '__main__':
    main()
