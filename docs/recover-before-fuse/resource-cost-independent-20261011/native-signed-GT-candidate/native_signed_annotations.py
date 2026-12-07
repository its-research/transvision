from __future__ import annotations
from typing import Any
import numpy as np
from transvision.models.event_track_v2x.v2v4real_inputs import NativeAnnotation, V2V4RealInputError, _identity, _vector

def read_native_signed_annotations(metadata: dict[Any, Any]) -> tuple[NativeAnnotation, ...]:
    """Evaluator/preparation API only; preserve all raw labels without mapping.

    No ROI, class merge, deduplication, or default category is applied. Such
    choices belong to the separately frozen native evaluation protocol.
    """
    objects = metadata.get('vehicles')
    if not isinstance(objects, dict):
        raise V2V4RealInputError('raw frame is missing the vehicles annotation mapping')
    result = []
    seen = set()
    for object_id, item in objects.items():
        identity = _identity(object_id, 'object_id')
        if identity in seen:
            raise V2V4RealInputError('object IDs collide after string normalization')
        seen.add(identity)
        if not isinstance(item, dict) or not isinstance(item.get('obj_type'), str) or (not item['obj_type']):
            raise V2V4RealInputError(f'object {identity} has no explicit obj_type')
        location = _vector(item.get('location'), 3, 'location')
        center = _vector(item.get('center'), 3, 'center')
        angle = _vector(item.get('angle'), 3, 'angle')
        extent = _vector(item.get('extent'), 3, 'extent')
        with np.errstate(over='ignore', invalid='ignore'):
            world_center = location + center
        if not np.isfinite(world_center).all():
            raise V2V4RealInputError('annotation world center is non-finite')
        result.append(NativeAnnotation(identity, _identity(item.get('ass_id', object_id), 'ass_id'), item['obj_type'], tuple(world_center), tuple(angle), tuple(extent)))
    return tuple(result)
