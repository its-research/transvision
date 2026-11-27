"""Build a separately identified candidate; never replace or execute the frozen engine."""
import hashlib
import json
from pathlib import Path
import sys

ORIGINAL_SHA = '66125a0d2aca959101433349f3059e3b08cbc85b2179283cd7568479d243e17c'


def build(source):
    if hashlib.sha256(source).hexdigest() != ORIGINAL_SHA:
        raise ValueError('original parallel engine differs')
    text = source.decode('utf-8')
    replacements = [
        ('    module = load_frozen_oracle(oracle_path, oracle_sha256)',
         '    module = load_memory_bounded_oracle(oracle_path, oracle_sha256)'),
        ('                blas_inspector_sha256=file_sha256(inspector.__file__))',
         '                component_cache_counters=module.component_cache_counters,\n'
         '                blas_inspector_sha256=file_sha256(inspector.__file__))'),
        ('kind="V2V_fresh_state_multicore_execution_candidate_v1"',
         'kind="V2V_fresh_state_bounded_component_candidate_v1"'),
    ]
    original = text
    for old, new in replacements:
        if text.count(old) != 1 or new in text:
            raise ValueError('unique integration site differs')
        text = text.replace(old, new)
    # Append an import after the module body. No verification function runs at import.
    addition = '\nfrom bounded_kernel_oracle import load_memory_bounded_oracle\n'
    text += addition
    reverse = text[:-len(addition)]
    for old, new in reversed(replacements):
        reverse = reverse.replace(new, old)
    if reverse != original:
        raise ValueError('integration does not restore exact original source bytes')
    compile(text, 'parallel_bounded_candidate.py', 'exec')
    return text.encode('utf-8')


def main():
    if sys.platform != 'linux':
        raise RuntimeError('build and checks must run remotely on 216')
    source, output = map(Path, sys.argv[1:3])
    candidate = build(source.read_bytes())
    with output.open('xb') as stream:
        stream.write(candidate)
    print(json.dumps(dict(bytes=len(candidate), sha256=hashlib.sha256(candidate).hexdigest(),
                         original_source_sha256=ORIGINAL_SHA,
                         complete_reverse_source_binding=True,
                         numeric_execution=False, qualification_pending=True)))


if __name__ == '__main__':
    main()
