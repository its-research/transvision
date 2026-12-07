"""Paper-protocol adapters for the actual frozen learned+CI and M0--M4 code.

These are clean-link paired-frame controls, not recoverable forest aliases. The original numerical steps are reused via instance-local feature hooks.
"""
import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import FunctionType, MethodType

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .detection_cache_v2 import canonical, contained_file, sha_file
from .forest_training_data import frozen_cache_identity
from .paper_calibration import ExistenceCalibration
from .paper_evaluation_policy import require_vehicle_binding, vehicle_binding
from .paper_protocol import PAPER, SEEDS, PaperProtocol
from .predicted_association_v2 import PredictedAssociation, association_hypotheses, k_best_assignments
from .prediction_features import encode_features
from .tracking_birth_score_v2 import BirthScoreDiagnosticTrackerV2
from .tracking_mechanisms_v2 import MechanismDiagnosticTrackerV2
from .tracking_v2 import LearnedPairTrackerV2, TrackingConfigV2, v2v_positive_size_ci

METHODS = ('learned-ci', 'M0', 'M1', 'M2', 'M3', 'M4')
FEATURE_RECIPE = 'rbf-all-class-pair-203-v1'
NATIVE_SCORE_ULPS = 24
NATIVE_SCORE_ABSOLUTE = 4 * np.finfo(np.float64).eps


class NoPairing(torch.nn.Module):
    """M1 is defined to never evaluate an association model."""

    def __init__(self):
        super().__init__()
        self.eval()

    def forward(self, *inputs):
        raise AssertionError('M1 must use the explicit all-unmatched hypothesis')


def load_assets(checkpoint, checkpoint_sha256, calibration_path, calibration_sha256, *, cache, protocol, fixture, method, calibration_receipt=None, calibration_receipt_sha256=None):
    if sha_file(calibration_path) != calibration_sha256:
        raise ValueError('pair calibration changed')
    calibration = json.loads(Path(calibration_path).read_bytes())
    producer = frozen_cache_identity(cache)
    if type(fixture) is not bool:
        raise ValueError('explicit fixture status required')
    native = protocol.dataset == 'v2v4real' and protocol.evaluation_class == 'vehicle'
    binding = dict(dataset=protocol.dataset, candidate_protocol=PAPER, feature_recipe=FEATURE_RECIPE,
                   fit_split='train', calibration_sha256=calibration_sha256, frozen_cache_identity=producer,
                   seed=None, deterministic=method == 'M1', fixture=fixture)
    if native:
        if calibration_receipt is None or sha_file(calibration_receipt) != calibration_receipt_sha256:
            raise ValueError('native vehicle calibration receipt missing or changed')
        proof = json.loads(Path(calibration_receipt).read_bytes())
        cache_manifest = json.loads(cache.manifest_json)
        manifest_producer = cache_manifest['producer']
        fit = ExistenceCalibration(**calibration)
        require_vehicle_binding(proof.get('evaluation_class_binding'))
        require_vehicle_binding(manifest_producer)
        if (cache_manifest.get('split') != protocol.split or cache_manifest.get('fixture') is not fixture
                or proof.get('kind') != 'v2v4real_native_vehicle_existence_calibration_v1'
                or proof.get('fit_split') != 'train' or proof.get('official_test_used') is not False
                or proof.get('calibration_sha256') != producer['calibration_sha256']
                or producer['calibration_sha256'] != calibration_sha256
                or proof.get('fit_groups') != list(fit.fit_groups)
                or set(producer['detector_checkpoint_sha256'].values()) != {proof.get('checkpoint_sha256')}
                or manifest_producer.get('calibration_receipt_sha256') != calibration_receipt_sha256):
            raise ValueError('native calibration, detector and cache lineage differ')
        binding.update(vehicle_binding(), native_vehicle_calibration=True, native_calibration_parameters=calibration,
                       calibration_receipt_sha256=calibration_receipt_sha256)
        calibration = {'sides': {'vehicle-side': {}, 'infrastructure-side': {}}}
    else:
        if calibration_receipt is not None or calibration_receipt_sha256 is not None:
            raise ValueError('native calibration receipt requires the vehicle protocol')
        if (type(calibration.get('fixture')) is not bool
                or calibration.get('kind') not in {'rbf_pair_calibration_v1', 'eventtrack_train_calibration_v1'}
                or calibration.get('fit_split') != 'train' or calibration.get('dataset') != protocol.dataset
                or calibration.get('candidate_protocol') != PAPER or calibration.get('fixture') != fixture
                or producer['calibration_sha256'] != calibration_sha256):
            raise ValueError('pair calibration dataset/train/protocol/cache binding differs')
        for side in ('vehicle-side', 'infrastructure-side'):
            for category in ('car', 'bicycle', 'pedestrian'):
                score = calibration['sides'][side][category]['score']
                if (not all(np.isfinite(score[k]) for k in ('slope', 'intercept', 'logit_clip'))
                        or score['slope'] < 0 or not 0 < score['logit_clip'] < .5):
                    raise ValueError('invalid frozen class score calibration')
    if method == 'M1':
        if checkpoint is not None or checkpoint_sha256 is not None:
            raise ValueError('M1 has no learned model or training-seed selection')
        return NoPairing(), calibration, binding
    if checkpoint is None or checkpoint_sha256 is None:
        raise ValueError('pair checkpoint required; identity-forest weights are not interchangeable')
    checkpoint = Path(checkpoint)
    if sha_file(checkpoint) != checkpoint_sha256:
        raise ValueError('pair checkpoint manifest changed')
    manifest = json.loads(checkpoint.read_bytes())
    if (manifest.get('kind') != 'rbf_pair_checkpoint_v1' or manifest.get('dataset') != protocol.dataset or manifest.get('fit_split') != 'train'
            or manifest.get('candidate_protocol') != PAPER or manifest.get('feature_recipe') != FEATURE_RECIPE or manifest.get('seed') not in SEEDS
            or manifest.get('calibration_sha256') != calibration_sha256 or manifest.get('frozen_cache_identity') != producer or type(manifest.get('fixture')) is not bool
            or manifest.get('fixture') != fixture):
        raise ValueError('pair checkpoint training/protocol/producer binding differs')
    training = manifest['training_receipt']
    training_path = contained_file(checkpoint.parent, training['path'])
    if sha_file(training_path) != training['sha256']:
        raise ValueError('pair training evidence changed')
    training_record = json.loads(training_path.read_bytes())
    if (training_record.get('fit_split') != 'train' or training_record.get('dataset') != protocol.dataset or training_record.get('candidate_protocol') != PAPER
            or training_record.get('fixture') != fixture or training_record.get('seed') != manifest['seed']
            or training_record.get('weights_sha256') != manifest['weights']['sha256']):
        raise ValueError('pair training receipt does not bind the frozen weights')
    if native:
        trained = training_record.get('training_input', {})
        if (training_record.get('kind') != 'v2v4real_native_pair_candidate_training_v1'
                or training_record.get('official_test_read') is not False
                or trained.get('seed') != manifest['seed'] or proof.get('checkpoint_seed') != manifest['seed']
                or trained.get('frozen_cache_identity') != producer
                or trained.get('calibration_receipt_sha256') != calibration_receipt_sha256):
            raise ValueError('native pair training inputs do not bind the inference producer')
    weights = contained_file(checkpoint.parent, manifest['weights']['path'])
    if sha_file(weights) != manifest['weights']['sha256']:
        raise ValueError('pair weights changed')
    state = torch.load(weights, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or any(not isinstance(v, torch.Tensor) or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('finite tensor-only pair checkpoint required')
    model = PredictedAssociation(**manifest['architecture'])
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()
    if sha_file(weights) != manifest['weights']['sha256']:
        raise ValueError('pair weights changed during load')
    binding.update(seed=manifest['seed'], checkpoint_sha256=checkpoint_sha256, training_receipt_sha256=training['sha256'], weights_sha256=manifest['weights']['sha256'])
    return model, calibration, binding


def _instance_function(function, overrides):
    """Bind reviewed dependencies without editing source or module globals.

    Reuses the exact original code object. No source text, eval, user-defined code, or process-wide monkeypatch is involved; each tracker owns its map.
    """
    if not set(overrides) <= set(function.__globals__):
        raise ValueError('sealed function dependency names changed')
    namespace = dict(function.__globals__, **overrides)
    result = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = copy.copy(function.__kwdefaults__)
    return result


def _native_diagnostic_step(tracker, method, dependencies):
    paired = MethodType(_instance_function(type(tracker).step, dependencies), tracker)
    unpaired = MethodType(_instance_function(MechanismDiagnosticTrackerV2.step, dependencies), tracker)

    def step(vehicle, infrastructure):
        if infrastructure is not None or tracker.last_reference_us is not None:
            return paired(vehicle, infrastructure)
        # With no road observations, no pair, CI, residual or road birth
        # intervention can fire. Reuse the frozen all-unmatched lifecycle.
        original_mode = tracker.mode
        tracker.mode = 'M1'
        try:
            prediction, association, diagnostic = unpaired(vehicle, None)
        finally:
            tracker.mode = original_mode
        association['posterior_interpretation'] = 'normalized_truncated_joint_energy_with_all_unmatched'
        diagnostic['mode'] = method
        diagnostic['association_frame_sha256'] = hashlib.sha256(canonical(association)).hexdigest()
        if method == 'M4':
            diagnostic['kind'] = 'tracking_birth_score_v2_frame'
            diagnostic['intervention'] = 'road residual birth threshold and initial score only; common node score unchanged'
            for node in diagnostic['nodes']:
                node['birth_effective_score'] = node['score']
            for event in diagnostic['events']:
                if event['event'] in ('birth', 'birth_rejected_score'):
                    event.update(node_score=event['score'], birth_effective_score=event['score'])
        diagnostic.pop('diagnostic_commit_sha256')
        tracker.diagnostic_commit_hash = hashlib.sha256(canonical(diagnostic)).hexdigest()
        diagnostic['diagnostic_commit_sha256'] = tracker.diagnostic_commit_hash
        return prediction, association, diagnostic

    return step


def make_tracker(method, model, calibration, sequence_id, origin_us, *, protocol, binding, config=None, counters=None):
    if method not in METHODS or type(protocol) is not PaperProtocol or protocol.candidates != PAPER:
        raise ValueError('explicit paper pair method/protocol required')
    if protocol.evaluation_class == 'vehicle':
        require_vehicle_binding(binding)
    if (binding.get('dataset') != protocol.dataset or binding.get('candidate_protocol') != PAPER or binding.get('fit_split') != 'train'):
        raise ValueError('pair model is not bound to this dataset/protocol')
    config = config or TrackingConfigV2()
    if (type(config) is not TrackingConfigV2 or config.deadline_us != 100_000 or type(config.top_h) is not int or not 1 <= config.top_h <= 64
            or not all(np.isfinite(v) for v in asdict(config).values()) or not 0 <= config.prune_score <= config.birth_score <= 1 or not 0 < config.survival_per_second <= 1
            or not 0 <= config.missed_factor <= 1 or config.max_age_seconds < 0 or config.process_noise_per_second < 0 or not 0 < config.gate_probability < 1
            or config.unmatched_cost < 0 or not 0 < config.ci_weight < 1):
        raise ValueError('invalid frozen clean-link tracking configuration')
    costs = counters if counters is not None else {}

    native_calibration = (ExistenceCalibration(**binding['native_calibration_parameters'])
                          if binding.get('native_vehicle_calibration') else None)

    def features(frame, reference, origin, delta, side_calibration):
        if (frame.metadata['dataset_split'] != protocol.split or frame.metadata['calibration_sha256'] != binding['calibration_sha256']):
            raise ValueError('frame split or pair calibration differs')
        indices = protocol.select(frame.raw_scores, frame.class_indices)
        if native_calibration is not None:
            if np.any(frame.class_indices != 0):
                raise ValueError('native vehicle channel must be class zero')
            expected = native_calibration.apply(frame.raw_scores)
            error = np.abs(expected - frame.scores)
            if frame.scores.dtype != np.float64 or np.any(error > NATIVE_SCORE_ULPS * np.spacing(expected)) or np.any(error > NATIVE_SCORE_ABSOLUTE):
                raise ValueError('native score calibration exceeds float64 readback bound')
            if method == 'M1':
                return indices, np.zeros((len(indices), 203), np.float32)
        arrays = dict(scores=frame.raw_scores, class_indices=frame.class_indices, appearance_128=frame.appearance, appearance_valid=frame.appearance_valid)
        values = encode_features(frame.states, frame.covariances, arrays, indices, frame.metadata, reference, delta, origin, side_calibration,
                                 calibrated_scores=frame.scores if native_calibration is not None else None)
        costs['encoded_detections'] = costs.get('encoded_detections', 0) + len(indices)
        return indices, values

    def solve(matrix):
        costs['temporal_assignment_solves'] = costs.get('temporal_assignment_solves', 0) + 1
        return linear_sum_assignment(matrix)

    def cross_solve(matrix):
        costs['cross_assignment_solves'] = costs.get('cross_assignment_solves', 0) + 1
        return linear_sum_assignment(matrix)

    best = _instance_function(k_best_assignments, {'linear_sum_assignment': cross_solve})
    hypotheses = _instance_function(association_hypotheses, {'k_best_assignments': best})
    if method == 'learned-ci':
        tracker = LearnedPairTrackerV2(model, calibration, sequence_id, origin_us, config,
                                       allow_vehicle_only_start=native_calibration is not None)
    elif method == 'M4':
        tracker = BirthScoreDiagnosticTrackerV2(model, calibration, sequence_id, origin_us, config)
    else:
        tracker = MechanismDiagnosticTrackerV2(model, calibration, sequence_id, origin_us, config, mode=method)
    dependencies = dict(frame_features=features, association_hypotheses=hypotheses, linear_sum_assignment=solve)
    if native_calibration is not None and method != 'M1':
        if config.ci_weight != .5:
            raise ValueError('native V2V learned+CI requires the project CI weight 0.5')

        def native_ci(mean, covariance, peer, peer_covariance, weight):
            result, uncertainty, fallback = v2v_positive_size_ci(mean, covariance, peer, peer_covariance, weight)
            costs['ci_size_fallbacks'] = costs.get('ci_size_fallbacks', 0) + int(fallback)
            return result, uncertainty

        dependencies['ci'] = native_ci
    if native_calibration is not None and method in ('M0', 'M2', 'M3', 'M4'):
        tracker.step = _native_diagnostic_step(tracker, method, dependencies)
    else:
        tracker.step = MethodType(_instance_function(type(tracker).step, dependencies), tracker)
    tracker.paper_binding = copy.deepcopy(dict(protocol=asdict(protocol), model=binding, method=method, config=asdict(config)))
    return tracker


def snapshot(tracker):
    tracks = [{k: v.tolist() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in t.items()} for _, t in sorted(tracker.tracks.items())]
    return dict(
        kind='rbf_pair_state_v1',
        binding=copy.deepcopy(tracker.paper_binding),
        sequence_id=tracker.sequence_id,
        origin_us=tracker.origin_us,
        tracks=tracks,
        next_id=tracker.next_id,
        last_reference_us=tracker.last_reference_us,
        commit_hash=tracker.commit_hash,
        diagnostic_commit_hash=getattr(tracker, 'diagnostic_commit_hash', None),
        seen=sorted(tracker.seen, key=lambda pair: (pair[0], pair[1] or '')))


def restore(tracker, path, expected_sha256):
    if tracker.tracks or tracker.last_reference_us is not None:
        raise ValueError('restore only into an unused tracker')
    if sha_file(path) != expected_sha256:
        raise ValueError('pair state changed')
    state = json.loads(Path(path).read_bytes())
    if (state['kind'] != 'rbf_pair_state_v1' or state['binding'] != tracker.paper_binding or state['sequence_id'] != tracker.sequence_id
            or state['origin_us'] != tracker.origin_us):
        raise ValueError('pair state binding differs')
    tracks = {}
    for raw in state['tracks']:
        track = dict(raw, mean=np.asarray(raw['mean'], float), cov=np.asarray(raw['cov'], float))
        if (track['track_id'] in tracks or track['mean'].shape != (9, ) or track['cov'].shape != (9, 9) or not np.isfinite(track['mean']).all()
                or not np.isfinite(track['cov']).all()):
            raise ValueError('invalid persisted pair track')
        np.linalg.cholesky(track['cov'])
        tracks[track['track_id']] = track
    tracker.tracks, tracker.next_id = tracks, state['next_id']
    tracker.last_reference_us, tracker.commit_hash = state['last_reference_us'], state['commit_hash']
    tracker.seen = {tuple(x) for x in state['seen']}
    if state['diagnostic_commit_hash'] is not None:
        tracker.diagnostic_commit_hash = state['diagnostic_commit_hash']
    return tracker
