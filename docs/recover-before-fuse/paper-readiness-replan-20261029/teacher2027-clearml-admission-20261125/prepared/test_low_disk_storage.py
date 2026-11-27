"""Synthetic filesystem/process controls; no experiment payloads or real API."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import low_disk_storage as storage

TASK, READER, MODEL = "a" * 32, "b" * 32, "d" * 64
READER_SOURCE = "# synthetic independent reader fixture\n"
READER_SHA = hashlib.sha256(READER_SOURCE.encode()).hexdigest()


def write(path, value):
    path.write_bytes(storage.canonical(value) + b"\n")


def file_spec(path):
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def complete_coverage():
    result = {sid: {name: {"bytes": 1, "sha256": "0" * 64} for name in storage.ORIGINAL_NAMES} for sid in storage.SEQUENCES}
    for i, sid in enumerate(storage.SEQUENCES):
        result[sid]["sequence-0.sqlite"]["bytes"] += (i + 1) * 10000
    payload = sum(row[n]["bytes"] for row in result.values() for n in storage.DERIVED_TO_ORIGINAL.values())
    result["0000"]["sequence-0.sqlite"]["bytes"] += storage.PAYLOAD_TOTAL - payload
    native = sum(spec["bytes"] for row in result.values() for spec in row.values())
    result["0000"]["plan.json"]["bytes"] += storage.NATIVE_TOTAL - native
    return result


class CapacityTests(unittest.TestCase):
    def plan(self, **kwargs):
        return storage.make_capacity_plan(complete_coverage(), reserve_bytes=storage.MIN_RESERVE, **kwargs)

    def test_exact_serial_and_top_four(self):
        one, four = self.plan(), self.plan(concurrency=4)
        values = sorted(one["payload_bytes_by_sequence"].values(), reverse=True)
        self.assertEqual(one["peak_payload_bytes"], values[0])
        self.assertEqual(four["peak_payload_bytes"], sum(values[:4]))
        self.assertEqual(one["required_additional_bytes"], storage.ORACLE_TOTAL + values[0] + storage.MIN_RESERVE)

    def test_concrete_groups_and_over_limit(self):
        groups = [list(storage.SEQUENCES[i:i+4]) for i in range(0,46,4)]
        plan = self.plan(concurrency=4, groups=groups)
        self.assertEqual(plan["peak_payload_bytes"], max(sum(plan["payload_bytes_by_sequence"][s] for s in g) for g in groups))
        with self.assertRaises(storage.StorageRejected):
            storage.check_launch_capacity(plan, sequences=storage.SEQUENCES[:5], free_bytes=10**15)
        with self.assertRaises(storage.StorageRejected):
            storage.check_launch_capacity(plan, sequences=["0000","0094"], free_bytes=10**15)
        with self.assertRaises(storage.StorageRejected):
            storage.check_launch_capacity(plan, sequences=["0000"], active_sequences=["0000"], free_bytes=10**15)

    def test_missing_scope_bad_hash_size_or_totals(self):
        for change in (lambda x:x.pop("0094"),
                       lambda x:x["0000"]["plan.json"].update(sha256="bad"),
                       lambda x:x["0000"]["plan.json"].update(bytes=True),
                       lambda x:x["0000"]["plan.json"].update(bytes=0)):
            data = complete_coverage(); change(data)
            with self.assertRaises(storage.StorageRejected):
                storage.make_capacity_plan(data, reserve_bytes=storage.MIN_RESERVE)

    def test_lower_expected_or_unbounded_reserve_rejected(self):
        with self.assertRaises(storage.StorageRejected):
            self.plan(expected_payload_bytes=storage.PAYLOAD_TOTAL-1)
        for reserve in (0, storage.MIN_RESERVE-1, storage.MAX_RESERVE+1):
            with self.assertRaises(storage.StorageRejected):
                storage.make_capacity_plan(complete_coverage(), reserve_bytes=reserve)

    def test_existing_oracle_not_counted_twice_requires_proof(self):
        with self.assertRaises(storage.StorageRejected):
            self.plan(oracle_pending_bytes=0)
        existing = {name: {"bytes": size, "filesystem_device": 23,
                          "verified_staging_receipt_sha256": "c"*64,
                          "allocated_on_target_filesystem": True, "full_size_SHA_verified": True}
                    for name,size in (("archive",storage.ORACLE_ARCHIVE),("expanded",storage.ORACLE_EXPANDED))}
        plan = self.plan(oracle_pending_bytes=0, existing_oracle=existing)
        self.assertEqual(plan["required_additional_bytes"], plan["peak_payload_bytes"]+storage.MIN_RESERVE)
        with self.assertRaises(storage.StorageRejected):
            storage.check_launch_capacity(plan,sequences=["0000"],free_bytes=1)


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="teacher2027-synthetic-storage-")
        self.base = Path(self.temp.name).resolve()
        self.root, self.native = self.base/"attempt", self.base/"protected-original"
        self.root.mkdir(mode=0o700); self.native.mkdir(mode=0o700)
        self.seq = self.root/"0000"; self.seq.mkdir()
        for name in storage.ORIGINAL_NAMES:
            (self.native/name).write_bytes(("synthetic original " + name + "\n").encode())
        self.native_files = {p.name:file_spec(p) for p in self.native.iterdir()}
        for dst,src in storage.DERIVED_TO_ORIGINAL.items():
            shutil.copyfile(self.native/src,self.seq/dst)
        for name in storage.SMALL_REQUIRED:
            write(self.seq/name,{"synthetic":True})
        dbsha=self.native_files["sequence-0.sqlite"]["sha256"]
        collected={"status":"software_replay_completed","completed_sequences":["0000"],"completed_events":1,
                   "databases":{"0000":{"path":"sequence-00.sqlite","sha256":dbsha}},
                   "files":{name:file_spec(self.seq/name)["sha256"] for name in storage.DERIVED_TO_ORIGINAL}}
        write(self.seq/"receipt.json",collected)
        write(self.seq/"collection-binding.json",{"labels":1,"new_events_inferred_or_completed":False,"original_native_receipts_preserved":True})
        stages={name:{"events":1} for name in storage.STAGES}
        stages.update(database_sha256=dbsha)
        stages["runtime_raw_cache203_context"].update(rows=1,final_model_sha256=MODEL)
        stages["action"]["capacity_undecided_counted_as_optimal"]=False
        stages["targets"].update(dict.fromkeys(storage.TARGET_FLAGS,True),labels=1)
        report={"sequence_id":"0000","factor_report":{"rows":1,"atol":1e-4,"rtol":1e-4},
                "native_database_sha256":dbsha,"collected_database_sha256":dbsha,"independent_report":stages}
        self.report=self.root/"0000-independent.json";write(self.report,report)
        (self.seq/"numeric.stdout").write_bytes(b"synthetic stdout\n")
        (self.seq/"numeric.stderr").write_bytes(b"")
        self.proc=None

    def tearDown(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill();self.proc.wait()
        self.temp.cleanup()

    def child(self, exit_code=0):
        self.proc=subprocess.Popen([sys.executable,"-c",f"import time,sys;time.sleep(0.15);sys.exit({exit_code})"],start_new_session=True)
        storage.track_child(self.proc,task_id=TASK,sequence_id="0000")
        self.proc.wait()

    def prepare(self, **replace):
        kwargs=dict(task_id=TASK,sequence_id="0000",attempt_root=self.root,sequence_dir=self.seq,
                    native_dir=self.native,native_files=self.native_files,process=self.proc,
                    report_path=self.report,expected_events=1,expected_factors=1,expected_model_sha256=MODEL,evidence_files=[])
        kwargs.update(replace)
        return storage.prepare_cleanup_plan(**kwargs)

    def ack(self, descriptor):
        artifact={"producer_task_id":TASK,"key":"synthetic-sequence-evidence","uri":"http://10.100.34.118:8081/synthetic-evidence.tar",
                  "bytes":100,"sha256":"e"*64}
        ack={"schema":"teacher2027-evidence-readback-ack-v1","producer_task_id":TASK,"sequence_id":"0000",
             "reader_task_id":READER,"reader_entry_sha256":READER_SHA,"reader_exit_code":0,
             "cleanup_plan_sha256":descriptor["plan_sha256"],"evidence_manifest_sha256":descriptor["evidence_manifest_sha256"],
             "artifact":artifact,"complete_eof":True,"registered_sha256_verified":True,"all_members_sha256_verified":True,
             "sequence_validation_passed":True,"members":descriptor["required_archive_members"]}
        path=self.root/"reader-ACK.json";write(path,ack)
        return path,artifact

    def authority(self, ackpath, artifact):
        """Exercise the real authority flow with mock independent API/byte peer."""
        raw=ackpath.read_bytes();spec=file_spec(ackpath)
        registered_ack=types.SimpleNamespace(size=spec["bytes"],hash=spec["sha256"],url="http://10.100.34.118:8081/synthetic-ACK.json")
        reader=types.SimpleNamespace(status="completed",data=types.SimpleNamespace(last_worker="synthetic-reader",script=types.SimpleNamespace(diff=READER_SOURCE)),
                                     artifacts={"ack":registered_ack},reload=lambda:None)
        producer=types.SimpleNamespace(status="in_progress",artifacts={artifact["key"]:types.SimpleNamespace(size=artifact["bytes"],hash=artifact["sha256"],url=artifact["uri"])},reload=lambda:None)
        fake_task=types.SimpleNamespace(get_task=lambda task_id: {READER:reader,TASK:producer}[task_id])
        class Session:
            @staticmethod
            def get_files_server_host():return "http://10.100.34.118:8081"
            def add_auth_headers(self,headers):return headers
        class Response:
            status_code=200
            def __init__(self):self.raw=io.BytesIO(raw)
            def __enter__(self):return self
            def __exit__(self,*args):return None
        modules={"clearml":types.SimpleNamespace(Task=fake_task),"clearml.backend_api":types.ModuleType("clearml.backend_api"),
                 "clearml.backend_api.session":types.SimpleNamespace(Session=Session),"requests":types.SimpleNamespace(get=lambda *a,**k:Response())}
        with patch.dict(sys.modules,modules):
            return storage.verify_clearml_ack_authority(ack_path=ackpath,expected_reader_task_id=READER,
                       expected_reader_entry_sha256=READER_SHA,ack_artifact_key="ack",expected_producer_task_id=TASK)

    def cleanup(self, descriptor, ackpath, artifact, authority):
        return storage.cleanup_after_ack(descriptor["plan_path"],ackpath,expected_reader_task_id=READER,
                  expected_ack_sha256=authority.ack_sha256 if authority else file_spec(ackpath)["sha256"],
                  expected_reader_entry_sha256=READER_SHA,registered_evidence=artifact,process=self.proc,
                  registration_authority=authority)

    def assert_payloads_preserved(self):
        self.assertTrue(all((self.seq/name).exists() for name in storage.DERIVED_TO_ORIGINAL))
        self.assertEqual({p.name:file_spec(p) for p in self.native.iterdir()},self.native_files)

    def test_effective_success_only_removes_three_new_duplicates(self):
        self.child();desc=self.prepare();ack,artifact=self.ack(desc);cap=self.authority(ack,artifact)
        result=self.cleanup(desc,ack,artifact,cap)
        self.assertEqual(set(result["removed"]),set(storage.DERIVED_TO_ORIGINAL))
        self.assertTrue(all(not(self.seq/name).exists() for name in storage.DERIVED_TO_ORIGINAL))
        self.assertEqual({p.name:file_spec(p) for p in self.native.iterdir()},self.native_files)
        self.assertTrue(self.report.exists() and (self.seq/"receipt.json").exists() and (self.seq/"cleanup-ledger.jsonl").exists())

    def test_plain_forged_JSON_no_live_authority_rejected(self):
        self.child();desc=self.prepare();ack,artifact=self.ack(desc)
        with self.assertRaises(storage.StorageRejected):self.cleanup(desc,ack,artifact,None)
        self.assert_payloads_preserved()

    def test_missing_ack_and_changed_ack_SHA_rejected(self):
        self.child();desc=self.prepare();ack,artifact=self.ack(desc);cap=self.authority(ack,artifact)
        original=ack.read_bytes();ack.unlink()
        with self.assertRaises((storage.StorageRejected,FileNotFoundError)):
            self.cleanup(desc,ack,artifact,cap)
        ack.write_bytes(original+b" ")
        with self.assertRaises(storage.StorageRejected):self.cleanup(desc,ack,artifact,cap)
        self.assert_payloads_preserved()

    def test_wrong_sequence_or_member_ACK_rejected(self):
        self.child();desc=self.prepare();ack,artifact=self.ack(desc)
        value=json.loads(ack.read_bytes());value["sequence_id"]="0001";write(ack,value);cap=self.authority(ack,artifact)
        with self.assertRaises(storage.StorageRejected):self.cleanup(desc,ack,artifact,cap)
        value["sequence_id"]="0000";value["members"].pop();write(ack,value);cap=self.authority(ack,artifact)
        with self.assertRaises(storage.StorageRejected):self.cleanup(desc,ack,artifact,cap)
        self.assert_payloads_preserved()

    def test_failed_exit_retains_all(self):
        self.child(7)
        with self.assertRaises(storage.StorageRejected):self.prepare()
        self.assert_payloads_preserved()

    def test_symlink_outside_scope_and_wrong_body_refused(self):
        self.child();target=self.seq/"audit.jsonl";target.unlink();target.symlink_to(self.native/"audit.jsonl")
        with self.assertRaises(storage.StorageRejected):self.prepare()
        target.unlink();shutil.copyfile(self.native/"audit.jsonl",target)
        with self.assertRaises(storage.StorageRejected):self.prepare(sequence_dir=self.native)
        target.write_bytes(b"different body")
        with self.assertRaises(storage.StorageRejected):self.prepare()
        self.assertTrue(target.exists())

    def test_hardlink_original_refused(self):
        self.child();target=self.seq/"sequence-00.sqlite";target.unlink();os.link(self.native/"sequence-0.sqlite",target)
        with self.assertRaises(storage.StorageRejected):self.prepare()
        self.assert_payloads_preserved()

    def test_missing_target_flag_or_nonzero_reader_exit_refused(self):
        self.child();value=json.loads(self.report.read_bytes());value["independent_report"]["targets"][storage.TARGET_FLAGS[0]]=False;write(self.report,value)
        with self.assertRaises(storage.StorageRejected):self.prepare()
        self.assert_payloads_preserved()

    def test_open_payload_reader_refused(self):
        self.child()
        with (self.seq/"sequence-00.sqlite").open("rb"):
            with self.assertRaises(storage.StorageRejected):self.prepare()
        self.assert_payloads_preserved()

    def test_payload_replaced_after_readback_refused(self):
        self.child();desc=self.prepare();ack,artifact=self.ack(desc);cap=self.authority(ack,artifact)
        target=self.seq/"audit.jsonl";target.unlink();shutil.copyfile(self.native/"audit.jsonl",target)
        with self.assertRaises(storage.StorageRejected):self.cleanup(desc,ack,artifact,cap)
        self.assert_payloads_preserved()


if __name__ == "__main__":
    unittest.main(verbosity=2)
