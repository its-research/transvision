"""Mock process launch controls only; never run a producer or remote task."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch


def main():
    original = Path(__file__).resolve().parent
    checked = []
    for producer_rc, verifier_rc in ((7, 0), (0, 1), (0, 0)):
        with tempfile.TemporaryDirectory(prefix='M3-supervisor-controls-') as tmp:
            root = Path(tmp)
            for name in ('supervisor.py', 'run_M3_2027_preserved_plan_candidate.py',
                         'verify_M3_2027_preserved_plan_candidate.py'):
                shutil.copyfile(original / name, root / name)
            plan = json.loads((original / 'launch.json').read_bytes())
            plan['command'][2] = str(root / 'run_M3_2027_preserved_plan_candidate.py')
            (root / 'launch.json').write_text(json.dumps(plan))
            spec = importlib.util.spec_from_file_location('subject', root / 'supervisor.py')
            subject = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(subject)
            class Process:
                pid = 12345
                def wait(self):
                    return producer_rc
            with patch.object(subject.subprocess, 'Popen', return_value=Process()) as launch, \
                 patch.object(subject.subprocess, 'call', return_value=verifier_rc) as verify:
                assert subject.main() == (producer_rc or verifier_rc)
                launch.assert_called_once()
                assert verify.call_count == (0 if producer_rc else 1)
                env = launch.call_args.kwargs['env']
                assert all(env[k] == '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
                assert env['CUDA_VISIBLE_DEVICES'] == '' and 'NPY_DISABLE_CPU_FEATURES' not in env
                before = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
                try:
                    subject.main()
                except FileExistsError:
                    pass
                else:
                    raise AssertionError('duplicate attempt allowed')
                launch.assert_called_once()
                assert before == {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
            checked.append(dict(producer_exit=producer_rc, verifier_exit=verifier_rc,
                                duplicate_rejected_without_overwrite=True))
    print(json.dumps(dict(mocked_process_controls=checked, real_experiment_started=False), indent=2))


if __name__ == '__main__':
    main()
