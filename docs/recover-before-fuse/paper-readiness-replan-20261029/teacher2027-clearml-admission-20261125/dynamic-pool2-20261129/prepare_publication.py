"""Text-only packaging on operator host; syntax/tests/hashes run on Linux."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PLAN=ROOT.parent.parent
QUARTET=ROOT.parent/'ubuntu26-2-quartets'


def source():
    paths={name:ROOT/name for name in ('dynamic_slots.py','parallel_sequence.py',
            'build_parallel_numeric.py','check_dynamic_pool2.py')}
    paths['ordered_teacher_candidate_pool.py']=PLAN/'teacher-end-to-end-optimization-20261109/ordered_teacher_candidate_pool.py'
    for name in ('ordered_teacher_trajectory_adapter.py','ordered_teacher_complete_result_stream.py',
                 'ordered_teacher_result_recording_adapters.py'):
        paths[name]=PLAN/name
    paths['compact_teacher_reader.py']=Path('/Volumes/Data/transvision/tools/event_track_v2x/compact_teacher_reader.py')
    for name in ('quartet.py','bind_selected_context.py','selected_factors.py'):
        paths[name]=QUARTET/name
    paths['frozen_numeric.txt']=ROOT.parent/'a100-process-offline/full-run/numeric.py'
    paths['frozen_context.txt']=ROOT.parent/'prepared/run_teacher2027_low_disk.py'
    paths['frozen_trajectory.txt']=Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py')
    template=(ROOT/'software_admission.py').read_text()
    if template.count('FILES = None')!=1:
        raise ValueError('unexpected template')
    return template.replace('FILES = None','FILES = '+repr({k:p.read_text() for k,p in paths.items()}))


if __name__=='__main__':
    target=ROOT/'software_admission_entry.py'
    with target.open('x') as stream:
        stream.write(source())
    print(str(target))
