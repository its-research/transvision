"""Independently compare native SQLite potentials with admitted raw forward rows."""

from contextlib import closing
from itertools import zip_longest
import json
import math
from pathlib import Path
import sqlite3


ATOL = RTOL = 1e-4


def verify_factor_rows(database: Path, reference_rows, origin_us: int) -> dict:
    """Compare every row and edge in one readback-verified sequence database."""
    maximum_error = 0.0
    row_count = 0
    edge_count = 0
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        observations = connection.execute('SELECT i, node_id, raw FROM observations ORDER BY i')
        for observation, reference in zip_longest(observations, reference_rows):
            if observation is None or reference is None:
                raise ValueError('Observed and reference row counts differ')
            index, node, raw = observation
            if index != row_count or (index, node) != (reference['row'], reference['node_id']):
                raise ValueError(f'Observation identity differs at row {row_count}')
            payload = json.loads(raw)
            if payload['features'][141] != (payload['state_us'] - origin_us) / 1e8:
                raise ValueError(f'Training clock differs at row {index}')

            logits = reference['logits']
            if not logits or not all(math.isfinite(x) for x in logits):
                raise ValueError(f'Invalid reference logits at row {index}')
            peak = max(logits)
            normalizer = peak + math.log(math.fsum(math.exp(x - peak) for x in logits))
            parents = [-1, *reference['context_indices'][:-1]]
            edges = connection.execute('SELECT p, w FROM potentials WHERE i=? ORDER BY p', (index,))
            for parent, logit, edge in zip_longest(parents, logits, edges):
                if parent is None or logit is None or edge is None or edge[0] != parent:
                    raise ValueError(f'Parent support differs at row {index}')
                actual = edge[1]
                expected = logit - normalizer
                if not math.isfinite(actual) or abs(actual - expected) > ATOL + RTOL * abs(expected):
                    raise ValueError(f'Potential differs at row {index}, parent {parent}')
                maximum_error = max(maximum_error, abs(actual - expected))
                edge_count += 1
            row_count += 1
        stored_edges, = connection.execute('SELECT count(*) FROM potentials').fetchone()
        if stored_edges != edge_count:
            raise ValueError('Database contains potentials outside the observed rows')

    return {
        'rows': row_count,
        'edges': edge_count,
        'max_abs_error': maximum_error,
        'atol': ATOL,
        'rtol': RTOL,
        'full_original_factor_row_numeric_parity': True,
    }
