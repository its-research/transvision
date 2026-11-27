"""Check the assigned physical A100s and execute one real calculation on each before sealing."""
import ctypes
import csv
import json
import subprocess
import uuid

EXPECTED_GPU_UUIDS = {
    "GPU-4c2f5864-985f-a768-63f4-8e018a8722fb", "GPU-decfb0b5-3433-6a46-d51f-e3e295928133",
    "GPU-fb345e2e-e231-9037-fbd3-ba0218db9997", "GPU-fca4bf43-c561-4454-5a83-74680cf58784",
}


def cuda_results():
    import torch
    assert torch.cuda.device_count() == 4
    driver = ctypes.CDLL("libcuda.so.1")
    assert driver.cuInit(0) == 0
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None) or driver.cuDeviceGetUuid
    rows = []
    for ordinal in range(4):
        device = ctypes.c_int(-1)
        raw = (ctypes.c_ubyte * 16)()
        assert driver.cuDeviceGet(ctypes.byref(device), ordinal) == 0
        assert get_uuid(ctypes.byref(raw), device) == 0
        observed = torch.tensor([ordinal + 2.], device="cuda:" + str(ordinal)).square().item()
        assert observed == (ordinal + 2) ** 2
        rows.append(dict(ordinal=ordinal, uuid="GPU-" + str(uuid.UUID(bytes=bytes(raw))),
                         name=torch.cuda.get_device_name(ordinal), result=observed))
    assert len({row["uuid"] for row in rows}) == 4
    return rows


def smi(query):
    text = subprocess.run(["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True, timeout=20).stdout
    return [[v.strip() for v in row] for row in csv.reader(text.splitlines()) if row]


if __name__ == "__main__":
    gpus = smi("gpu=uuid,name")
    assert len(gpus) == 4 and {r[0] for r in gpus} == EXPECTED_GPU_UUIDS
    assert all(r[1] == "NVIDIA A100-PCIE-40GB" for r in gpus)
    active = [r for r in smi("compute-apps=gpu_uuid,pid") if r[0] in EXPECTED_GPU_UUIDS]
    assert not active, active
    rows = cuda_results()
    assert {g["uuid"] for g in rows} == EXPECTED_GPU_UUIDS
    print(json.dumps(dict(phase="preparation", gpu_results=rows, cuda_devices=4,
                          assigned_compute_processes=active, physical_uuids=sorted(EXPECTED_GPU_UUIDS))))
