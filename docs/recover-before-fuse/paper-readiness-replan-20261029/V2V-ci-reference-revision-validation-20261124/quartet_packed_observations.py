"""Keep the frozen oracle's numeric inputs in compact, reusable arrays."""
import json
import numpy as np


class ClassFeatures:
    """Serve the frozen classifier slice directly, with full indexed access on demand."""
    __slots__ = ('classes', 'db', 'query', 'index')

    def __init__(self, features, db, query, index):
        self.classes = features[138:141]
        self.db = db
        self.query = query
        self.index = index

    def __getitem__(self, key):
        if key == slice(138, 141):
            return self.classes
        raw, = self.db.execute(self.query, (self.index,)).fetchone()
        return json.loads(raw)['features'][key]


class PackedObservations(dict):
    def __init__(self, db, table):
        super().__init__()
        self.slots = {}
        query = f'SELECT raw FROM {table} WHERE i=?'
        for index, raw in db.execute(f'SELECT i,raw FROM {table}'):
            row = json.loads(raw)
            node = row['node']
            self.slots[index] = (node['source_id'], node['frame_id'])
            self[index] = dict(node=node, state_us=row['state_us'], score=row['score'],
                               mean=np.asarray(row['mean']), covariance=np.asarray(row['covariance']),
                               features=ClassFeatures(row['features'], db, query, index))
