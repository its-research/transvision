"""Run the geometric baseline on a hash-bound V2V official-test cohort."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType

from transvision.models.event_track_v2x import exclusive_paper_runtime, forest_tracking, persistent_forest
from transvision.models.event_track_v2x.detection_cache_v2 import sha_file
from transvision.models.event_track_v2x.forest_potentials import GeometryForestScorer
from transvision.models.event_track_v2x.paper_evaluation_policy import require_vehicle_binding, vehicle_binding
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
from transvision.models.event_track_v2x.paper_nominal_admission import validate
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol
from transvision.models.event_track_v2x.tracking_v2 import v2v_positive_size_ci


@contextmanager
def native_ci():
    """Bind both prediction and persisted replay CI in this isolated worker process."""
    counters = {'calls': 0, 'fallbacks': 0}

    def fuse(left, left_cov, right, right_cov, weight):
        mean, cov, fallback = v2v_positive_size_ci(left,left_cov,right,right_cov,weight)
        counters['calls'] += 1
        counters['fallbacks'] += int(fallback)
        return mean,cov

    forest_ci, persistent_ci = forest_tracking.ci,persistent_forest.ci
    forest_tracking.ci = persistent_forest.ci = fuse
    try:
        yield counters
    finally:
        forest_tracking.ci, persistent_forest.ci = forest_ci,persistent_ci


def make_geometry_backend(path, sequence, configuration, *, allocation_policy=None):
    if (configuration['method'] != 'geometry'
            or configuration['backend'] != exclusive_paper_runtime.BACKEND
            or configuration['allocation'] != 'bound'
            or allocation_policy is not None):
        raise ValueError('geometry requires the exclusive bound tracker')
    # The sealed factory uses the method label as an admission gate. Its
    # bound tracker depends on the state and limits, not the scorer type.
    return exclusive_paper_runtime.make_backend(
        path, sequence, dict(configuration, method='rbf'))


def geometry_replay(cache, events, output, *, protocol, configuration, scorer,
                    model_binding, fixture=False):
    # Give this replay a private factory binding. The sealed replay still
    # receives and records the original geometry configuration and scorer.
    source = exclusive_paper_runtime.replay
    replay = FunctionType(
        source.__code__, dict(source.__globals__, make_backend=make_geometry_backend),
        source.__name__, source.__defaults__, source.__closure__)
    return replay(cache, events, output, protocol=protocol,
                  configuration=configuration, scorer=scorer,
                  model_binding=model_binding, allocation_policy=None, fixture=fixture)


def prepare_case(group, root):
    spec = json.loads((root/'inputs.json').read_bytes())[group]
    audit_path = root/'native-baseline-input-audit.json'
    audit = json.loads(audit_path.read_bytes())
    seed = (1337,2027,3407)[group//3]
    delay = (0,100000,200000)[group%3]
    row, = [r for r in audit['groups'] if r['seed']==seed and r['delay_us']==delay]
    assert spec['cache_sha256']==row['cache_manifest_sha256']
    schedule = root/spec['schedule']
    assert sha_file(schedule)==spec['schedule_sha256']==row['schedule_sha256']
    events = [json.loads(line) for line in schedule.open()]
    assert len(events)==row['events']==1993
    configuration = row['geometry_configuration']
    assert configuration['method']=='geometry' and configuration['state']['ci_weight']==.5
    cache = NativePaperCache(root/spec['cache'],spec['cache_sha256'])
    require_vehicle_binding(json.loads(cache.manifest_json)['producer'])
    admission = json.loads((root/f'nominal-admission-{seed}.json').read_bytes())
    for record in admission.values():
        record['path'] = str(root/record['path'])
    with TemporaryDirectory() as temp:
        schedule_pass = Path(temp)/'nominal-admission.json'
        schedule_pass.write_text(json.dumps(admission,sort_keys=True))
        nominal = validate(cache,events,configuration,schedule_pass,sha_file(schedule_pass))
    expected = row['relocated_nominal_binding']
    assert all(nominal[k]==v for k,v in expected.items() if k!='admission_sha256')
    reference = root/'project-acceptance-reference.json'
    assert sha_file(reference)==audit['reference_sha256']
    binding = dict(vehicle_binding(),nominal_schedule_binding=nominal,cohort=group,
                   geometry_input_audit_sha256=sha_file(audit_path),
                   reference_sha256=sha_file(reference),runner_sha256=sha_file(Path(__file__)))
    return cache,events,configuration,binding,seed,delay


def run_case(group, root):
    cache,events,configuration,binding,seed,delay = prepare_case(group, root)
    print('NATIVE_GEOMETRY_INPUT_READY',group,seed,delay,len(events),flush=True)
    output = root/f'output-{group}'
    with native_ci() as counters:
        result = geometry_replay(cache,events,output,protocol=PaperProtocol('v2v4real','official_test',evaluation_class='vehicle'),
                        configuration=configuration,scorer=GeometryForestScorer(
                            process_noise=configuration['state']['process_noise']),model_binding=binding)
    assert result['completed_events']==1993 and len(result['completed_sequences'])==9
    (output/'native-geometry-ci-receipt.json').write_text(json.dumps(dict(
        cohort=group,seed=seed,delay_us=delay,reference_sha256=binding['reference_sha256'],
        geometry_replay_receipt_sha256=sha_file(output/'receipt.json'),**counters),indent=2)+'\n')
    print('NATIVE_GEOMETRY_COMPLETE',group,result['completed_events'],counters,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',type=int,choices=range(9))
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    run_case(args.group,args.root)
