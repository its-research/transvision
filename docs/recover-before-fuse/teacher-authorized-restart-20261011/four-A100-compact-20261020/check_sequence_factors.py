"""Frozen float64 factor checks and adversarial row/coverage controls."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile

from sequence_factors import ROOT, canonical, sha, verify_sequence

checks = {}
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    original = root / "original.sqlite"
    expected = [dict(sequence_id="fixture", row=0, node_id="n0", logits=[10000.0], context_indices=[0]),
                dict(sequence_id="fixture", row=1, node_id="n1", logits=[10000.0, 9998.0], context_indices=[0,1])]
    with sqlite3.connect(original) as db:
        db.executescript("CREATE TABLE observations(i INTEGER,node_id TEXT,raw BLOB,sha TEXT);"
                         "CREATE TABLE potentials(i INTEGER,p INTEGER,w REAL)")
        for r in expected:
            raw = canonical(dict(features=[0.0]*141+[0.00001],state_us=1000))
            db.execute("INSERT INTO observations VALUES(?,?,?,?)",(r["row"],r["node_id"],raw,hashlib.sha256(raw).hexdigest()))
            largest=max(r["logits"]);normalizer=largest+math.log(sum(math.exp(v-largest) for v in r["logits"]))
            for p,v in zip([-1]+r["context_indices"][:-1],r["logits"]):
                db.execute("INSERT INTO potentials VALUES(?,?,?)",(r["row"],p,v-normalizer))
    references = dict(expected={"fixture":expected},origins={"fixture":0},
                      binding={"per_sequence_rows":{"fixture":2}})
    def run(path, refs=references):
        return verify_sequence(path,dict(bytes=path.stat().st_size,sha256=sha(path)),
                               sequence="fixture",references=refs)
    result=run(original)
    assert result["rows"]==2 and result["max_abs_error"]==0.0
    assert result["atol"]==result["rtol"]==1e-4
    checks["actual_frozen_arithmetic_with_extreme_logits"] = True
    mutations = {
        "wrong_node":"UPDATE observations SET node_id='other' WHERE i=1",
        "raw_sha_corruption":"UPDATE observations SET sha='bad' WHERE i=1",
        "wrong_parent":"UPDATE potentials SET p=1 WHERE i=1 AND p=0",
        "changed_factor":"UPDATE potentials SET w=w+0.1 WHERE i=1 AND p=0",
        "missing_factor":"DELETE FROM potentials WHERE i=1 AND p=0",
        "extra_observation":"INSERT INTO observations SELECT 2,node_id,raw,sha FROM observations WHERE i=1",
        "orphan_factor":"INSERT INTO potentials VALUES(7,-1,0.0)",
    }
    for label,statement in mutations.items():
        path=root/(label+".sqlite");path.write_bytes(original.read_bytes())
        with sqlite3.connect(path) as db:db.execute(statement)
        try:run(path)
        except AssertionError:checks[label]=True
        else:raise AssertionError(label)
    wrong_clock=copy.deepcopy(references);wrong_clock["origins"]["fixture"]=1
    try:run(original,wrong_clock)
    except AssertionError:checks["training_clock_origin_mismatch"]=True
    else:raise AssertionError("training_clock_origin_mismatch")
    missing=copy.deepcopy(references);missing["expected"]["fixture"].pop()
    try:run(original,missing)
    except AssertionError:checks["incomplete_reference_rows"]=True
    else:raise AssertionError("incomplete_reference_rows")
    assert run(original)==result
report=dict(passed=True,checks=checks,entry_sha256=sha(ROOT/"sequence_factors.py"),
            scope="Finite original arithmetic and coverage controls; no real teacher output checked",
            real_teacher_factor_reports=0,scientific_acceptance=False)
(ROOT/"sequence-factor-check.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
