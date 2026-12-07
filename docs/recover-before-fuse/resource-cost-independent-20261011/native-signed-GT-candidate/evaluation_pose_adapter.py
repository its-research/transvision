"""Versioned original-matrix ROI adapter; no orthogonalization or metric changes."""
import numpy as np

MATRIX_RIGID_ATOL = 1e-5

def bind_original_pose(source_to_world):
    t = np.asarray(source_to_world, dtype=np.float64)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError('finite original 4x4 pose required')
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError('invalid homogeneous pose')
    r = t[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=MATRIX_RIGID_ATOL, rtol=0) or not np.isclose(np.linalg.det(r), 1, atol=MATRIX_RIGID_ATOL, rtol=0):
        raise ValueError('original rigid matrix contract failed')
    return np.linalg.inv(t)

def within_original_ego_rectangle(world_center, source_to_world, bounds_xy):
    p = np.asarray(world_center, dtype=np.float64)
    b = np.asarray(bounds_xy, dtype=np.float64)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('finite world center required')
    if b.shape != (4,) or not np.isfinite(b).all() or not (b[0] < b[2] and b[1] < b[3]):
        raise ValueError('finite ordered rectangular bounds required')
    inverse = bind_original_pose(source_to_world)
    ego = inverse[:3, :3] @ p + inverse[:3, 3]
    return bool(b[0] <= ego[0] <= b[2] and b[1] <= ego[1] <= b[3])
