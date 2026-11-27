"""Prepare the unit 23 and unit 32 independent entry points against their exact source manifests."""
from pathlib import Path
import json
import sys

from prepare_remaining_slots import sha,save,read

BASE={23:'ce719357cbc12d4f78bcbaad7484106586e8c32dc7c8d23b51775dd319edb2ac',
      32:'8abf975303208e0d7537f83467911334d23f8eb408b46d1c28dcd7c0fe27cb68'}


def main():
    work=Path(sys.argv[1]).resolve()
    ref=work/'unit41-event275-materialized-prefix-candidate'
    tested=(ref/'run_unit41_resumed_six_checks_linux.py').read_text()
    assert sha(tested.encode())=='209002650dfdfddcb6cc955b13e7928cf97bab81e2e7a5b8eb9a079391571019'
    adapter=(ref/'join_materialized_unit41.py').read_bytes()
    assert sha(adapter)=='a6c4330bc2a7a037152bbe8e251fec1ab2574ed68e00b92149e1cd295475a227'
    structure=tested[tested.index("            if kind == 'structure':"):tested.index('            run(kind, args)')]
    join=tested[tested.index('        adapter_path='):tested.index("        assert joined['counts']")]
    for unit,expected in BASE.items():
        root=work/f'unit{unit}-four-slot-resume-candidate'
        bound=work.parent/f'rbf-V2V-unit{unit}-static-candidate-preparation-20261110/bound-helper-candidate'
        entry=f'run_complete_unit{unit}_six_checks_linux.py'
        raw=(bound/entry).read_text()
        assert sha(raw.encode())==expected
        ref=read(root/'runtime-source-package-preparation.json')
        assert ref['manifest_sha256']==sha((root/'runtime-overlay-manifest.json').read_bytes())
        old_sha='dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
        assert raw.count(old_sha)==1 and raw.count('            run(kind, args)')==1
        raw=raw.replace(old_sha,ref['manifest_sha256']).replace('            run(kind, args)',structure+'            run(kind, args)')
        old_join='        joined = helper.verify(indexpath, sha(indexpath), ROUTE, ROUTE_SHA)\n'
        assert raw.count(old_join)==1
        raw=raw.replace(old_join,join)
        assert "if kind == 'fresh_state' else" in raw
        compile(raw,entry,'exec')
        save(root/f'run_unit{unit}_resumed_six_checks_linux.py',raw)
        save(root/'join_materialized.py',adapter)
        oracle=work.parent/'rbf-V2V-unit14-static-candidate-preparation-20261110/physical-accounting-event272-candidate-20261112/unit14_physical_structure_oracle_v2.py'
        check=work.parent/'rbf-V2V-unit14-static-candidate-preparation-20261110/physical-accounting-resume273-20261113/run_unit14_physical_structure_check.py'
        oracle_sha=sha(oracle.read_bytes())
        assert oracle_sha=='a1775e94cca0db17d8ca223d73319423bc93280318d83336c29a9f8745fed9af'
        assert sha(check.read_bytes())=='c8a751ec7dabb35bf99fdc8adf9108b02d76237329efb2f51c9e3b9e2f2f5d42'
        facts=dict(base_runner_sha256=expected,resume_runner_sha256=sha(raw.encode()),
                   runtime_overlay_manifest_sha256=ref['manifest_sha256'],accounting_policy='materialized_prefix_records_v1',
                   structure_oracle_sha256=oracle_sha,join_adapter_sha256=sha(adapter),
                   independent_contract_sha256=sha((bound/f'unit{unit}-source-bound-execution-contract-prepared.json').read_bytes()))
        save(root/'resume-independent-runner-binding.json',json.dumps(facts,sort_keys=True,indent=2))
        print(unit,facts['resume_runner_sha256'])


if __name__=='__main__':
    main()
