"""Bind this chat's scoped instruction and invoke the sealed dispatcher once."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import runpy
import sys

assert sys.platform == "linux"
R = Path("/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109")
dispatcher = R / "dispatch_unit9_scientific_stages_prepared_20261110.py"
assert hashlib.sha256(dispatcher.read_bytes()).hexdigest() == "bd645ab14faface2f2700c314733a5f267ad32cd3b94e98b27a279645202c2af"
assert not (R / "unit9-production-dispatch.once.json").exists()
assert not (R / "unit9-production-submission.json").exists()
grant = dict(
    approved=True,
    explicit_user_reply="推进V2V",
    subsequent_user_replies=["同意", "同意"],
    authorization_source="Current Codex chat and approval of this exact scoped execution command",
    at=datetime.datetime.now().astimezone().isoformat(),
    scope="V2V-unit9-first-production-and-six-checks-once",
    unit_index=9,
    seed=1337,
    sequence_id="testoutput_CAV_data_2022-03-15-09-54-40_0",
    delay_us=100000,
    events=147,
    factor_rows=12189,
    production_entry_SHA256="301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd",
    independent_entry_SHA256="b110ade9d7460cdda2f02be35b740d3dade7b8561727dcd0a8587b492da9537c",
    package_SHA256="8bcf47657718e3d323146e8694acef6724e7c215c46bd86b4696caec2e1ae60d",
    semantic_ATOL_RTOL=[1e-8, 1e-8],
    factor_ATOL_RTOL=[1e-4, 1e-4],
    original_work_cap=65536,
    production_attempts=1,
    independent_attempts=1,
    automatic_retry=False,
    physical_GPUs=4,
    hardware="ubuntu26-2 / GPU4-2080ti",
    source_data_deletion_authorized=False,
    other_tasks_modified=False,
    independent_requires_producer_success_and_fresh_resources=True,
)
path = R / "unit9-human-scientific-grant-20261110.json"
with path.open("x") as stream:
    json.dump(grant, stream, indent=2, ensure_ascii=False)
    stream.write("\n")
digest = hashlib.sha256(path.read_bytes()).hexdigest()
os.environ["CLEARML_API_HOST"] = "http://10.100.35.118:8008"
os.environ["CLEARML_FILES_HOST"] = "http://10.100.34.118:8081"
sys.argv = [str(dispatcher), "--stage", "production", "--grant", str(path), "--grant-SHA256", digest]
runpy.run_path(str(dispatcher), run_name="__main__")
