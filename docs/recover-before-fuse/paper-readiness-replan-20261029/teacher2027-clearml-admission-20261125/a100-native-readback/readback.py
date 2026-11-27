import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from clearml import Task

# Source sizes, rank membership and historical rank manifest hashes injected before registration.
CONFIG = {'name': 'teacher2027 A100 native322 independent byte readback once', 'producer': 'ee2b5167a542488e91292b7c68c47b8c', 'worker': '10.100.34.18-A100:gpu4,5,6,7', 'sizes': {'0000': {'audit.jsonl': 1149133638, 'plan.json': 18646, 'predictions.jsonl': 113594401, 'receipt.json': 843, 'resources.json': 37654, 'sequence-0.sqlite': 29381529600, 'timings.json': 8162}, '0005': {'audit.jsonl': 1208117818, 'plan.json': 18646, 'predictions.jsonl': 176564304, 'receipt.json': 843, 'resources.json': 57052, 'sequence-0.sqlite': 15937351680, 'timings.json': 8508}, '0018': {'audit.jsonl': 674848548, 'plan.json': 18646, 'predictions.jsonl': 13841002, 'receipt.json': 843, 'resources.json': 40627, 'sequence-0.sqlite': 13519953920, 'timings.json': 6201}, '0029': {'audit.jsonl': 1126550578, 'plan.json': 18646, 'predictions.jsonl': 27157980, 'receipt.json': 843, 'resources.json': 23765, 'sequence-0.sqlite': 8661618688, 'timings.json': 7432}, '0034': {'audit.jsonl': 798734569, 'plan.json': 18646, 'predictions.jsonl': 11597731, 'receipt.json': 843, 'resources.json': 19352, 'sequence-0.sqlite': 6560288768, 'timings.json': 6200}, '0040': {'audit.jsonl': 1716197340, 'plan.json': 18646, 'predictions.jsonl': 16200844, 'receipt.json': 843, 'resources.json': 33671, 'sequence-0.sqlite': 11318607872, 'timings.json': 8060}, '0049': {'audit.jsonl': 1372391255, 'plan.json': 18646, 'predictions.jsonl': 31283597, 'receipt.json': 843, 'resources.json': 31452, 'sequence-0.sqlite': 9498910720, 'timings.json': 7873}, '0056': {'audit.jsonl': 999200973, 'plan.json': 18646, 'predictions.jsonl': 24155705, 'receipt.json': 843, 'resources.json': 45554, 'sequence-0.sqlite': 7584415744, 'timings.json': 7832}, '0066': {'audit.jsonl': 836377949, 'plan.json': 18646, 'predictions.jsonl': 183321223, 'receipt.json': 843, 'resources.json': 47319, 'sequence-0.sqlite': 8590598144, 'timings.json': 8230}, '0077': {'audit.jsonl': 402407176, 'plan.json': 18645, 'predictions.jsonl': 12204098, 'receipt.json': 842, 'resources.json': 17890, 'sequence-0.sqlite': 5442924544, 'timings.json': 3713}, '0081': {'audit.jsonl': 312777807, 'plan.json': 18645, 'predictions.jsonl': 9956509, 'receipt.json': 842, 'resources.json': 30703, 'sequence-0.sqlite': 3945701376, 'timings.json': 3299}, '0093': {'audit.jsonl': 959735982, 'plan.json': 18646, 'predictions.jsonl': 90188514, 'receipt.json': 843, 'resources.json': 53453, 'sequence-0.sqlite': 19772260352, 'timings.json': 7466}, '0001': {'audit.jsonl': 1064644990, 'plan.json': 18646, 'predictions.jsonl': 53973573, 'receipt.json': 843, 'resources.json': 58150, 'sequence-0.sqlite': 28110520320, 'timings.json': 7639}, '0008': {'audit.jsonl': 1051785436, 'plan.json': 18646, 'predictions.jsonl': 126719234, 'receipt.json': 843, 'resources.json': 39901, 'sequence-0.sqlite': 15207088128, 'timings.json': 8218}, '0022': {'audit.jsonl': 568260739, 'plan.json': 18646, 'predictions.jsonl': 10086470, 'receipt.json': 843, 'resources.json': 22665, 'sequence-0.sqlite': 6498271232, 'timings.json': 5187}, '0030': {'audit.jsonl': 928978472, 'plan.json': 18646, 'predictions.jsonl': 10632036, 'receipt.json': 843, 'resources.json': 30035, 'sequence-0.sqlite': 8093364224, 'timings.json': 6153}, '0035': {'audit.jsonl': 666098599, 'plan.json': 18646, 'predictions.jsonl': 13480753, 'receipt.json': 843, 'resources.json': 14954, 'sequence-0.sqlite': 6834839552, 'timings.json': 4845}, '0041': {'audit.jsonl': 920960390, 'plan.json': 18646, 'predictions.jsonl': 13189219, 'receipt.json': 843, 'resources.json': 30352, 'sequence-0.sqlite': 8270348288, 'timings.json': 7059}, '0050': {'audit.jsonl': 826079625, 'plan.json': 18646, 'predictions.jsonl': 17085788, 'receipt.json': 843, 'resources.json': 32184, 'sequence-0.sqlite': 8667160576, 'timings.json': 7041}, '0057': {'audit.jsonl': 1460462869, 'plan.json': 18646, 'predictions.jsonl': 33848464, 'receipt.json': 843, 'resources.json': 40299, 'sequence-0.sqlite': 8816373760, 'timings.json': 7657}, '0068': {'audit.jsonl': 750513720, 'plan.json': 18646, 'predictions.jsonl': 75605417, 'receipt.json': 843, 'resources.json': 28204, 'sequence-0.sqlite': 11342483456, 'timings.json': 6331}, '0078': {'audit.jsonl': 117860665, 'plan.json': 18645, 'predictions.jsonl': 4830878, 'receipt.json': 842, 'resources.json': 12318, 'sequence-0.sqlite': 1220747264, 'timings.json': 1640}, '0082': {'audit.jsonl': 880802923, 'plan.json': 18646, 'predictions.jsonl': 11583979, 'receipt.json': 843, 'resources.json': 26349, 'sequence-0.sqlite': 6049624064, 'timings.json': 6422}, '0094': {'audit.jsonl': 1159842804, 'plan.json': 18646, 'predictions.jsonl': 148052589, 'receipt.json': 843, 'resources.json': 70092, 'sequence-0.sqlite': 18411069440, 'timings.json': 8260}, '0002': {'audit.jsonl': 4297346314, 'plan.json': 18646, 'predictions.jsonl': 400325700, 'receipt.json': 843, 'resources.json': 52008, 'sequence-0.sqlite': 110880931840, 'timings.json': 19028}, '0010': {'audit.jsonl': 539993840, 'plan.json': 18646, 'predictions.jsonl': 5249501, 'receipt.json': 843, 'resources.json': 21936, 'sequence-0.sqlite': 6011363328, 'timings.json': 5159}, '0023': {'audit.jsonl': 1207968638, 'plan.json': 18646, 'predictions.jsonl': 12833441, 'receipt.json': 843, 'resources.json': 22688, 'sequence-0.sqlite': 8282091520, 'timings.json': 6677}, '0032': {'audit.jsonl': 895751683, 'plan.json': 18646, 'predictions.jsonl': 24500696, 'receipt.json': 843, 'resources.json': 34371, 'sequence-0.sqlite': 5528817664, 'timings.json': 5719}, '0036': {'audit.jsonl': 1546870929, 'plan.json': 18646, 'predictions.jsonl': 10580239, 'receipt.json': 843, 'resources.json': 20074, 'sequence-0.sqlite': 7320137728, 'timings.json': 7365}, '0047': {'audit.jsonl': 870841923, 'plan.json': 18646, 'predictions.jsonl': 19755792, 'receipt.json': 843, 'resources.json': 31776, 'sequence-0.sqlite': 7606198272, 'timings.json': 5771}, '0054': {'audit.jsonl': 1434904992, 'plan.json': 18646, 'predictions.jsonl': 24918642, 'receipt.json': 843, 'resources.json': 32646, 'sequence-0.sqlite': 13002903552, 'timings.json': 8634}, '0060': {'audit.jsonl': 1036585861, 'plan.json': 18646, 'predictions.jsonl': 128663218, 'receipt.json': 843, 'resources.json': 53003, 'sequence-0.sqlite': 17070342144, 'timings.json': 8486}, '0070': {'audit.jsonl': 1081611822, 'plan.json': 18646, 'predictions.jsonl': 41572433, 'receipt.json': 843, 'resources.json': 34679, 'sequence-0.sqlite': 29664174080, 'timings.json': 8266}, '0079': {'audit.jsonl': 586239410, 'plan.json': 18645, 'predictions.jsonl': 9211664, 'receipt.json': 842, 'resources.json': 32099, 'sequence-0.sqlite': 3690360832, 'timings.json': 4088}, '0084': {'audit.jsonl': 310794316, 'plan.json': 18645, 'predictions.jsonl': 8821765, 'receipt.json': 842, 'resources.json': 25872, 'sequence-0.sqlite': 3235098624, 'timings.json': 2436}, '0004': {'audit.jsonl': 1014599662, 'plan.json': 18646, 'predictions.jsonl': 120368822, 'receipt.json': 843, 'resources.json': 47480, 'sequence-0.sqlite': 25767813120, 'timings.json': 8417}, '0016': {'audit.jsonl': 1176484027, 'plan.json': 18646, 'predictions.jsonl': 30976150, 'receipt.json': 843, 'resources.json': 26003, 'sequence-0.sqlite': 9559879680, 'timings.json': 5964}, '0025': {'audit.jsonl': 1547385216, 'plan.json': 18646, 'predictions.jsonl': 32969512, 'receipt.json': 843, 'resources.json': 30402, 'sequence-0.sqlite': 8267362304, 'timings.json': 7169}, '0033': {'audit.jsonl': 1825137963, 'plan.json': 18646, 'predictions.jsonl': 22576072, 'receipt.json': 843, 'resources.json': 23052, 'sequence-0.sqlite': 8573648896, 'timings.json': 7903}, '0037': {'audit.jsonl': 669324436, 'plan.json': 18646, 'predictions.jsonl': 19446569, 'receipt.json': 843, 'resources.json': 34005, 'sequence-0.sqlite': 8152592384, 'timings.json': 4928}, '0048': {'audit.jsonl': 847206402, 'plan.json': 18646, 'predictions.jsonl': 14489891, 'receipt.json': 843, 'resources.json': 39193, 'sequence-0.sqlite': 9173766144, 'timings.json': 6367}, '0055': {'audit.jsonl': 1799428850, 'plan.json': 18646, 'predictions.jsonl': 11837553, 'receipt.json': 843, 'resources.json': 30335, 'sequence-0.sqlite': 9765289984, 'timings.json': 8333}, '0062': {'audit.jsonl': 852682424, 'plan.json': 18646, 'predictions.jsonl': 60129021, 'receipt.json': 843, 'resources.json': 25970, 'sequence-0.sqlite': 21524295680, 'timings.json': 7588}, '0072': {'audit.jsonl': 670431958, 'plan.json': 18646, 'predictions.jsonl': 49665853, 'receipt.json': 843, 'resources.json': 34006, 'sequence-0.sqlite': 12787339264, 'timings.json': 5949}, '0080': {'audit.jsonl': 748725069, 'plan.json': 18646, 'predictions.jsonl': 10969678, 'receipt.json': 843, 'resources.json': 35531, 'sequence-0.sqlite': 8207929344, 'timings.json': 6025}, '0087': {'audit.jsonl': 71757471, 'plan.json': 18645, 'predictions.jsonl': 2407490, 'receipt.json': 842, 'resources.json': 21419, 'sequence-0.sqlite': 366288896, 'timings.json': 819}}, 'ranks': {'rank-0': ['0000', '0005', '0018', '0029', '0034', '0040', '0049', '0056', '0066', '0077', '0081', '0093'], 'rank-1': ['0001', '0008', '0022', '0030', '0035', '0041', '0050', '0057', '0068', '0078', '0082', '0094'], 'rank-2': ['0002', '0010', '0023', '0032', '0036', '0047', '0054', '0060', '0070', '0079', '0084'], 'rank-3': ['0004', '0016', '0025', '0033', '0037', '0048', '0055', '0062', '0072', '0080', '0087']}, 'pins': {'summary.json': '27011e0ba9404485d2c8d99a5a0b7945a0be4c5d0a83275997c3b17d21b96e61', 'receipt.json': '9c33cb5c4127e1a9a949c90696c4d456df3c360708528a3b28500f001157e046', 'exclusive-source-manifest.json': 'ed8154589c23498ec4b40a7084444c80d7330f0f3e080db93f4906b93cb0a337', 'registered.json': 'a44f5d33889a0443eddc155fdefc5976e318123ca5b1f22678840a40afeb65cb', 'replay-rank0.json': '0fe7d3d3bb73fe77c2fb5a73ef19d08f4800a83921d8a1049630996dceef485c', 'replay-rank1.json': 'f6d7e68c2de2a4c5cfeed50a35512702e0f6dfc96311fe7eb5b9b21965c659d8', 'replay-rank2.json': '85b5459f4d158081abf89fac9b4d64aa9bbc46ba4bcac3e705ce85837d133e3b', 'replay-rank3.json': 'c4460943177693ef4409a9f9531349ca916f643a286b5ee2eeb7b8255a210f28'}}

def stable(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns

def main():
    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics", task_name=CONFIG["name"],
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False, output_uri="http://10.100.34.118:8081")
    task.reload()
    from clearml.backend_api.session import Session
    worker = task.data.last_worker
    assert worker in ("10.100.34.18-A100:gpu0,1,2,3", CONFIG["worker"])
    response = Session().send_request(service="workers", action="get_all", json={"last_seen":120})
    response.raise_for_status()
    peers = response.json()["data"]["workers"]
    assert any(w["id"] == worker and (w.get("task") or {}).get("id") == task.id for w in peers)
    assert not any(w["id"].startswith("10.100.34.18-A100:") and w["id"] != worker and w.get("task")
                   and set(w["id"].split(":gpu")[1].split(",")).intersection(worker.split(":gpu")[1].split(",")) for w in peers)

    root = Path("/clearml_agent_cache/rbf-teacher2027-production-" + CONFIG["producer"])
    stamps = {}
    manifest_pins = {}
    out = Path(tempfile.mkdtemp())
    def publish(name, raw):
        p = out / (name + ".json")
        p.write_bytes(raw)
        assert task.upload_artifact(name, artifact_object=p, wait_on_upload=True, retries=0)
    for rank, seqs in CONFIG["ranks"].items():
        rows = {}
        for sid in seqs:
            p = root / rank / sid
            assert p.resolve(strict=True) == p
            assert set(os.listdir(p)) == set(CONFIG["sizes"][sid])
            rows[sid] = {}
            for name, size in sorted(CONFIG["sizes"][sid].items()):
                path = p / name
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as stream:
                    st = os.fstat(fd)
                    assert stat.S_ISREG(st.st_mode) and st.st_size == size
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    assert stable(st) == stable(os.fstat(fd)) == stable(path.lstat())
                stamps[path] = stable(st)
                rows[sid][name] = {"bytes":size,"sha256":digest}
            print("native SHA read complete", rank, sid, len(stamps), "/322", flush=True)
        key = "replay-rank" + rank.split("-")[1]
        expected = CONFIG["pins"][key + ".json"]
        matched = False
        for indent in (2, None, 4):
            for sort_keys in (False,True):
                for ending in ("","\n"):
                    raw = (json.dumps(rows, indent=indent,sort_keys=sort_keys)+ending).encode()
                    if hashlib.sha256(raw).hexdigest()==expected:
                        matched=True
                        break
                if matched:break
            if matched:break
        publish(key, raw if matched else json.dumps(rows,sort_keys=True,indent=2).encode())
        manifest_pins[key] = matched
    assert len(stamps)==322 and all(stable(p.lstat())==st for p,st in stamps.items())
    publish("native-readback-result",json.dumps(dict(task=task.id,producer=CONFIG["producer"],files=len(stamps),bytes=sum(s[2] for s in stamps.values()),rank_manifest_matches=manifest_pins,numerical_acceptance=False)).encode())
    assert all(manifest_pins.values()), "Observed bytes recorded; historical rank binding pending"
    task.close()
if __name__=="__main__":
    main()
