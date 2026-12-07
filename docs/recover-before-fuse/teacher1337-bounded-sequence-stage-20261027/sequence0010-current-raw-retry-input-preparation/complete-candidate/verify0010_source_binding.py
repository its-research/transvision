"""0010 rank6 source binding only; no numerical oracle execution."""
from pathlib import PurePosixPath
import hashlib,json

ARCHIVE='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
RAW='1a42ed6988c9291678eabf8b190cc799327c0efe4e951c47f463554519dd1678'
DECODED='36a488223666ccdce415a3ff59e02a37d6a283d61b0871aaba80cf57ed6521d9'
STORED='04a301ad7e4d173cc98fb6e9009c29ebe160e7180c8bf858740598734c0b7b96'
NAMES={'audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'}

def verify(source, current, storage, sealed):
    assert source['stage']=='source_verified'
    assert source['archive_sha256']==current['archive_SHA']==ARCHIVE
    assert source['archive_bytes']==34284235654
    assert current['inventory_SHA']=='896bf3fe8856cb01a49c334a8b9c767d576b1f49ad60e5907e25489cfc2da101'
    assert current['all7_current_SHA_passed'] is True
    assert hashlib.sha256(json.dumps(current,sort_keys=True,separators=(',',':')).encode()).hexdigest()=='02d26a03781ecc1b1d64092d6a8e37431b5ed40c3f7b0d9be156a98fa9adebf8'
    assert set(source['files'])=={'plan.json','receipt.json','sequence-0.sqlite'}
    members=current['members'];assert len(members)==7
    keyed={PurePosixPath(x['name']).name:x for x in members}
    assert set(keyed)==NAMES
    for name,row in keyed.items():
        assert row['name']=='rank-6/0010/'+name
        if name in source['files']:
            assert row['bytes']==source['files'][name]['bytes']
            assert row['sha256']==source['files'][name]['sha256']
    assert sum(x['bytes'] for x in members)==current['total_bytes']==8027768999
    assert storage['source_sha256']==keyed['sequence-0.sqlite']['sha256']==RAW
    assert storage['source_bytes']==keyed['sequence-0.sqlite']['bytes']==7334916096
    assert storage['output_sha256']==sealed['decoded_sha256']==DECODED
    assert storage['output_bytes']==sealed['decoded_bytes']==1039708160
    assert sealed['stored_sha256']==STORED and sealed['stored_bytes']==264551381
    assert storage['all_witness_raw_bytes_equal'] is True
    assert storage['original_database_byte_identity'] is False
    assert storage['witnesses']==24855 and len(storage['tables'])==374
    return keyed
