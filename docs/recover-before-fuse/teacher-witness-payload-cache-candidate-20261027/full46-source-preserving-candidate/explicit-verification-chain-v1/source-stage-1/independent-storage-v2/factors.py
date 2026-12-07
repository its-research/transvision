"""Unchanged original final-model factor arithmetic; no producer imports."""
import hashlib,json,math,sqlite3

def verify_factors(database, expected, origin):
    """Independently bind stored factors to already accepted final-model logits."""
    connection = sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
    count = 0; maximum = 0.
    try:
        for i,node,raw,digest in connection.execute('SELECT i,node_id,raw,sha FROM observations ORDER BY i'):
            assert i == count and hashlib.sha256(raw).hexdigest() == digest
            assert i < len(expected)
            reference = expected[i]; observation = json.loads(raw)
            assert reference['row'] == i and reference['node_id'] == node
            assert observation['features'][141] == (observation['state_us']-origin)/1e8
            values = [float(v) for v in reference['logits']]
            assert values and all(math.isfinite(v) for v in values)
            largest = max(values); denominator = largest+math.log(sum(math.exp(v-largest) for v in values))
            expected_values = [v-denominator for v in values]
            potentials = connection.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p',(i,)).fetchall()
            assert [p for p,w in potentials] == [-1]+reference['context_indices'][:-1]
            assert len(potentials) == len(values)
            for (_,actual),value in zip(potentials,expected_values,strict=True):
                assert math.isfinite(actual) and abs(actual-value) <= 1e-4+1e-4*abs(value)
                maximum = max(maximum,abs(actual-value))
            count += 1
        assert count == len(expected)
        return dict(rows=count,max_abs_error=maximum,atol=1e-4,rtol=1e-4)
    finally: connection.close()
