"""Linux software wiring control, no model/dataset/framework execution."""
import hashlib
import json
import platform
from pathlib import Path
from logical_loader_pair import build_logical_loader_pair


def main():
    assert platform.system() == "Linux"
    sampler_calls = []
    loader_calls = []
    worker_calls = []
    collate_calls = []

    def sampler(dataset, batch, world, rank, seed):
        value = dict(dataset=dataset, batch=batch, world=world, rank=rank, seed=seed)
        sampler_calls.append(value)
        return value

    def loader(dataset, **kwargs):
        value = dict(dataset=dataset, **kwargs)
        loader_calls.append(value)
        return value

    def worker(worker_id, num_workers, rank, seed):
        worker_calls.append((worker_id, num_workers, rank, seed))

    def collate(batch, samples_per_gpu):
        collate_calls.append((batch, samples_per_gpu))

    for physical_rank in range(4):
        ranks = (physical_rank, physical_rank + 4)
        datasets = {rank: object() for rank in ranks}
        pair = build_logical_loader_pair(physical_rank, datasets, sampler, loader, collate, worker)
        assert tuple(pair) == ranks
        for rank, value in pair.items():
            assert value["dataset"] is datasets[rank]
            assert value["batch_sampler"] == dict(dataset=datasets[rank], batch=6, world=8, rank=rank, seed=1337)
            assert value["batch_size"] == 1 and value["sampler"] is None
            assert value["pin_memory"] is False and value["num_workers"] == 24
            value["worker_init_fn"](23)
            assert worker_calls[-1] == (23, 24, rank, 1337)
            value["collate_fn"]([rank])
            assert collate_calls[-1] == ([rank], 6)
    assert sorted(row["rank"] for row in sampler_calls) == list(range(8))
    assert len(loader_calls) == 8
    assert sum(row["num_workers"] for row in loader_calls) == 192
    # Constructors must never create iterators, start workers or draw RNG here.
    rejects = 0
    for rank, datasets in [(-1, {}), (4, {}), (True, {}), (0, {0: object()}),
                           (0, {0: None, 4: None}), (0, {0: object(), 1: object()})]:
        try:
            build_logical_loader_pair(rank, datasets, sampler, loader, collate, worker)
        except ValueError:
            rejects += 1
        else:
            raise AssertionError("invalid routing accepted")
    assert rejects == 6
    report = dict(scope="injected callback wiring only", logical_loaders=8,
                  declared_workers=192, rejected_routes=rejects,
                  source_files={}, actual_original_sampler_executed=False,
                  original_RNG_and_batch_bytes_qualified=False,
                  real_four_card_model_qualified=False, Mac_computation=False)
    for name in ["logical_loader_pair.py", "check_logical_loader_pair.py"]:
        data = Path(__file__).resolve().with_name(name).read_bytes()
        report["source_files"][name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    Path("logical-loader-wiring-controls.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
