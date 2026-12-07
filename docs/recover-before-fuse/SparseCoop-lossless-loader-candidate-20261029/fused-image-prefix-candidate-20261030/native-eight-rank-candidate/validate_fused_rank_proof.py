"""Additional strict per-rank prefix evidence; no replacement for original numeric gates."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parent

def validate_fused_rows(result):
    source=json.loads((P/'release-preparation.json').read_bytes())
    expected=source['asset']['members']['fused_prefix.py']['sha256']
    assert hashlib.sha256((P/'fused_prefix.py').read_bytes()).hexdigest()==expected
    contract=json.loads((P/'native-integration-contract.json').read_bytes())
    assert expected==contract['fused_prefix_SHA256']
    rows=[]
    for side in ['vehicle-side','infrastructure-side']:
        assert len(result[side])==8
        seen=set()
        for row in result[side]:
            rank=row['rank'];assert type(rank) is int and rank in range(8) and rank not in seen
            assert row['side']==side and row['passed'] and row['world_size']==8
            seen.add(rank);proof=row['fused_prefix_binding']
            assert proof['kind']=='frozen_Linux_qualified_fused_image_prefix_v1'
            assert proof['source_sha256']==expected
            assert proof['original_source_SHA']=={'loading.py':'4881cda9912b866865649b60dade35f233f7f2a339d8718eed8e597109dd93f9','augment.py':'ba7d980380e459fe9074d9edc5ba721e5fb6a14d7f61c9237bd335ca780b1a2e'}
            assert proof['prior_Linux_pair_task']=='7132a4e2b01c4eb69871ce4d6c983aa8'
            assert proof['prior_complete_Linux_pair_proof_sha256']==contract['complete_frozen_Linux_pair_proof_SHA256']
            assert proof['original_prefix_names']==['LoadMultiViewImageFromFiles','ResizeCropFlipImage']
            assert type(proof['original_transform_count']) is int and proof['original_transform_count']>=2
            assert proof['downstream_transform_count']==proof['original_transform_count']-2
            assert proof['downstream_transform_objects_preserved'] is True
            assert proof['binding_RNG_unchanged'] is True and proof['model_or_optimizer_modified'] is False
            rows.append(dict(side=side,rank=rank,prefix_sha256=expected))
        assert seen==set(range(8))
    return dict(actual_rank_bindings=rows,original_collector_also_required=True,full_training_admitted=False)
