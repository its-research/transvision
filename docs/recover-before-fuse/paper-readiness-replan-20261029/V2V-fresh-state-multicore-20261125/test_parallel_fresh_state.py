"""Synthetic-only checks. These do not qualify a real dataset or Linux runtime."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel_fresh_state import (
    FROZEN_ORACLE_SHA256, SQLiteShardProxy, aggregate_shards, expected_coverage,
    file_sha256, load_frozen_oracle, partition_query, verify_parallel,
    _prediction_counts,
)


ORACLE = Path(__file__).resolve().parents[2] / "V2V-fresh-state-query-cache-candidate-20261027/oracle_query_cache_candidate.py"


def inspect_numpy_blas(numpy):
    """Explicit test double, never a Linux BLAS qualification measurement."""
    if any(os.environ.get(name) != "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise AssertionError("Synthetic worker did not set all three thread variables")
    return [dict(synthetic_inspector=True, interfaces=[dict(symbol="synthetic_only", threads=1)])]


def synthetic_parallel(*args, **kwargs):
    return verify_parallel(*args, **kwargs, blas_inspector_module="test_parallel_fresh_state")


def encoded(value):
    return json.dumps(value, default=lambda item: item.tolist(), allow_nan=False)


def make_synthetic_database(path, catalog=True):
    oracle = load_frozen_oracle(ORACLE)
    config = dict(process_noise=0.1, ci_weight=0.5, survival_per_second=0.99,
                  birth_score=0.1, prune_score=0.01, max_age_us=10_000_000)
    components = [3, 8] if catalog else [None]
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE meta(k TEXT PRIMARY KEY,v TEXT NOT NULL)")
        db.executemany("INSERT INTO meta VALUES (?,?)", [
            ("config", encoded({"state": config})), ("sequence_id", encoded("synthetic-only"))])
        db.execute("CREATE TABLE events(ordinal INTEGER PRIMARY KEY,prediction TEXT,audit TEXT)")
        if catalog:
            db.execute("CREATE TABLE component_catalog(component INTEGER PRIMARY KEY)")
            db.executemany("INSERT INTO component_catalog VALUES (?)", [(c,) for c in components])
        for component in components:
            prefix = "" if component is None else "pc%d_" % component
            db.execute("CREATE TABLE %sobservations(i INTEGER PRIMARY KEY,raw TEXT)" % prefix)
            db.execute("CREATE TABLE %sprefixes(h INTEGER PRIMARY KEY,parent INTEGER,depth INTEGER,choice INTEGER,root INTEGER,previous_root INTEGER)" % prefix)
            db.execute("CREATE TABLE %spotentials(i INTEGER,p INTEGER,PRIMARY KEY(i,p))" % prefix)
            db.execute("CREATE TABLE %sstates(h INTEGER PRIMARY KEY,payload TEXT)" % prefix)
            observations = []
            for i in range(4):
                features = [0.0] * 203
                features[138] = 1.0
                mean = [float(i) / 10, 0.0, 0.0, 4.0, 2.0, 1.5, 0.1, 0.2, 0.0]
                covariance = [[float(a == b) for b in range(9)] for a in range(9)]
                row = dict(mean=mean, covariance=covariance, score=0.9, state_us=i*1_000_000,
                           features=features, node=dict(source_id="sensor", frame_id=str(i),
                           node_id="c%s-node%d" % (component, i), information_us=i*1_000_000,
                           arrival_us=i*1_000_000))
                observations.append(row)
                db.execute("INSERT INTO %sobservations VALUES (?,?)" % prefix, (i, encoded(row)))
                choice = -1 if i == 0 else 0
                db.execute("INSERT INTO %sprefixes VALUES (?,?,?,?,?,?)" % prefix,
                           (i+1, i, i+1, choice, 0, None if i == 0 else i))
                db.execute("INSERT INTO %spotentials VALUES (?,?)" % prefix, (i, choice))
                state = oracle.fresh_history(observations, config)
                db.execute("INSERT INTO %sstates VALUES (?,?)" % prefix, (i+1, encoded(state)))
        for ordinal in range(4):
            reference = ordinal * 1_000_000
            predictions = []
            summaries = []
            for component in components:
                kernel = oracle.Kernel(db, component)
                predictions.extend(kernel.outputs(ordinal+1, reference, config, "synthetic-only", reference))
                summaries.append(dict(component=component, nodes=ordinal+1,
                                      output_handle=ordinal+1, expired_output_only=False))
            prediction = dict(predictions=predictions, box_reference_timestamp_us=reference,
                              decision_timestamp_us=reference)
            audit = dict(components=summaries) if catalog else dict(
                observation_count=ordinal+1, output_handle=ordinal+1)
            db.execute("INSERT INTO events VALUES (?,?,?)", (ordinal, encoded(prediction), encoded(audit)))
        db.commit()
    finally:
        db.close()


def sample_shards():
    expected = dict(sequence="synthetic", states=6, events=4, predictions=8,
                    states_by_rank=[2,4], events_by_rank=[2,2], predictions_by_rank=[3,5])
    records = []
    for rank in range(2):
        result = dict(sequence="synthetic", database_sha256="a"*64,
                      states=expected["states_by_rank"][rank], events=2,
                      predictions=expected["predictions_by_rank"][rank], max_abs_error=rank*1e-13,
                      atol=1e-8, rtol=1e-8, stored_states_and_chosen_outputs_checked=True,
                      identity_search_and_partition_bound_acceptance=False, paper_performance_complete=False)
        records.append(dict(rank=rank, workers=2, shard_only=True, result=result))
    return expected, records


class PartitionTests(unittest.TestCase):
    def test_only_frozen_row_streams_change(self):
        unchanged = [
            ("SELECT i,raw FROM pc3_observations", ()),
            ("SELECT h,parent,depth,choice,root,previous_root FROM pc3_prefixes WHERE h=?", (19,)),
            ("SELECT 1 FROM pc3_potentials WHERE i=? AND p=?", (3, 0)),
            ("SELECT component FROM component_catalog ORDER BY component", ()),
            ("PRAGMA integrity_check", ()),
        ]
        for sql, args in unchanged:
            self.assertEqual(partition_query(sql, args, 1, 4), (sql, args))
        self.assertEqual(partition_query("SELECT h,payload FROM states ORDER BY h", (), 0, 1),
                         ("SELECT h,payload FROM states ORDER BY h", ()))

    def test_sparse_handles_and_events_are_covered_once(self):
        original_connect = sqlite3.connect
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.sqlite"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE pc7_states(h INTEGER PRIMARY KEY,payload TEXT)")
            db.execute("CREATE TABLE events(ordinal INTEGER PRIMARY KEY,prediction TEXT,audit TEXT)")
            handles = [0,1,2,7,8,22]
            ordinals = [0,1,5,7,12]
            db.executemany("INSERT INTO pc7_states VALUES (?,?)", [(h,str(h)) for h in handles])
            db.executemany("INSERT INTO events VALUES (?,?,?)", [(n,str(n),str(n)) for n in ordinals])
            db.commit(); db.close()
            seen_states, seen_events = [], []
            for rank in range(3):
                conn = SQLiteShardProxy(rank,3).connect(path.as_uri()+"?mode=ro", uri=True)
                seen_states.extend(row[0] for row in conn.execute("SELECT h,payload FROM pc7_states ORDER BY h"))
                seen_events.extend(int(row[0]) for row in conn.execute("SELECT prediction,audit FROM events ORDER BY ordinal"))
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM pc7_states").fetchone()[0], len(handles))
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute("DELETE FROM pc7_states")
                conn.close()
            self.assertEqual(Counter(seen_states), Counter(handles))
            self.assertEqual(Counter(seen_events), Counter(ordinals))
            self.assertIs(sqlite3.connect, original_connect)

    def test_json1_absence_falls_back_but_other_errors_do_not(self):
        class MissingJSON1:
            def execute(self, sql):
                if "json_array_length" in sql:
                    raise sqlite3.OperationalError("no such function: json_array_length")
                return [(0, '{"predictions":[]}'), (1, '{"predictions":[{},{}]}')]
        self.assertEqual(_prediction_counts(MissingJSON1()), [(0,0),(1,2)])
        class BrokenDatabase:
            def execute(self, sql):
                raise sqlite3.OperationalError("database disk image is malformed")
        with self.assertRaises(sqlite3.OperationalError):
            _prediction_counts(BrokenDatabase())


class AggregationTests(unittest.TestCase):
    def test_aggregation_matches_every_partition(self):
        expected, records = sample_shards()
        result = aggregate_shards(list(reversed(records)), expected, 2, "a"*64)
        self.assertEqual((result["states"],result["events"],result["predictions"]), (6,4,8))
        self.assertEqual(result["max_abs_error"], 1e-13)

    def test_missing_duplicate_or_wrong_rank_is_rejected(self):
        expected, records = sample_shards()
        for bad in (records[:1], [records[0],records[0]], [dict(records[0],rank=2),records[1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                aggregate_shards(bad, expected, 2, "a"*64)

    def test_identity_flags_tolerances_and_counts_must_match(self):
        expected, records = sample_shards()
        changes = dict(sequence="different", database_sha256="b"*64, atol=1e-7, rtol=1e-7,
                       stored_states_and_chosen_outputs_checked=False,
                       identity_search_and_partition_bound_acceptance=True,
                       paper_performance_complete=True, states=3, events=1, predictions=2,
                       max_abs_error=float("nan"))
        for field, value in changes.items():
            bad = deepcopy(records); bad[0]["result"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                aggregate_shards(bad, expected, 2, "a"*64)
        bad = deepcopy(records)
        bad[0]["result"]["states"], bad[1]["result"]["states"] = 4,2
        with self.assertRaises(ValueError):
            aggregate_shards(bad, expected, 2, "a"*64)


class SyntheticOracleTests(unittest.TestCase):
    def test_original_and_two_process_results_match(self):
        for catalog in (False, True):
            with self.subTest(catalog=catalog), TemporaryDirectory() as folder:
                path = Path(folder) / "synthetic.sqlite"
                make_synthetic_database(path, catalog=catalog)
                digest = file_sha256(path)
                progress = []
                baseline, baseline_evidence = synthetic_parallel(path, digest, ORACLE, workers=1)
                parallel, evidence = synthetic_parallel(path, digest, ORACLE, workers=2, progress=progress.append)
                self.assertEqual(parallel, baseline)
                self.assertEqual(file_sha256(path), digest)
                self.assertEqual(evidence["oracle_sha256"], FROZEN_ORACLE_SHA256)
                self.assertEqual({r["rank"] for r in evidence["shards"]}, {0,1})
                self.assertTrue(all(r["shard_only"] for r in evidence["shards"]))
                self.assertTrue(all(set(r["thread_environment"].values()) == {"1"} for r in evidence["shards"]))
                self.assertEqual({e["rank"] for e in progress if e["kind"] == "fresh_state_shard_started"}, {0,1})
                self.assertTrue(any(e["kind"] == "fresh_state_shard_progress" for e in progress))
                self.assertTrue(evidence["rank_coverage_complete"])
                self.assertEqual(baseline_evidence["workers"], 1)

    def test_worker_numerical_failure_does_not_return_a_pass(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.sqlite"
            make_synthetic_database(path)
            db = sqlite3.connect(path)
            payload = json.loads(db.execute("SELECT payload FROM pc3_states WHERE h=2").fetchone()[0])
            payload["mean"][0] += 1.0
            db.execute("UPDATE pc3_states SET payload=? WHERE h=2", (encoded(payload),))
            db.commit(); db.close()
            before = {p.pid for p in multiprocessing.active_children()}
            with self.assertRaises(AssertionError):
                synthetic_parallel(path, file_sha256(path), ORACLE, workers=2)
            self.assertEqual({p.pid for p in multiprocessing.active_children()}, before)

    def test_empty_or_negative_partitions_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.sqlite"
            make_synthetic_database(path)
            with self.assertRaises(ValueError):
                expected_coverage(path, 8)
            db = sqlite3.connect(path)
            db.execute("UPDATE pc3_states SET h=-2 WHERE h=2"); db.commit(); db.close()
            with self.assertRaises(ValueError):
                expected_coverage(path, 2)

    def test_wrong_source_or_database_digest_fails_before_execution(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.sqlite"
            make_synthetic_database(path)
            with self.assertRaises(ValueError):
                verify_parallel(path, "0"*64, ORACLE, workers=2)
            with self.assertRaises(ValueError):
                verify_parallel(path, file_sha256(path), ORACLE, oracle_sha256="0"*64, workers=2)

    def test_optimized_python_cannot_disable_acceptance_assertions(self):
        script = "from parallel_fresh_state import verify_parallel; verify_parallel('/nonexistent', '0'*64, '/nonexistent')"
        completed = subprocess.run([sys.executable, "-B", "-O", "-c", script],
                                   cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Frozen oracle assertions must remain enabled", completed.stderr)


if __name__ == "__main__":
    unittest.main()
