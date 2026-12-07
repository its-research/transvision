"""Local transport integrity controls, never numerical or full-source acceptance."""
from pathlib import Path
import copy
import datetime
import gzip
import hashlib
import io
import json
import tarfile
import original_source_batch_member_wire as wire
import stream_original_archive_selected_batch_wire as engine
import single_xz_original_wire_stream as outer

P = Path(__file__).resolve().parent
OUT = P/'original-batch-source-wire-local-control-20261028'
NAMES = ('audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json')
checks = []


def h(raw):
    return hashlib.sha256(raw).hexdigest()


def archive(files, extras=()):
    buf = io.BytesIO()
    dirs = sorted({'rank-9'} | {str(Path(n).parent) for n in files})
    with tarfile.open(fileobj=buf, mode='w') as t:
        for name in dirs:
            item = tarfile.TarInfo(name)
            item.type = tarfile.DIRTYPE
            t.addfile(item)
        for name, raw in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(raw)
            t.addfile(item,io.BytesIO(raw))
        for item, raw in extras:
            t.addfile(item,io.BytesIO(raw))
    encoded = gzip.compress(buf.getvalue(),mtime=0)
    inv = {'archive_bytes':len(encoded),'archive_sha256':h(encoded),
        'unpacked_file_bytes':sum(map(len,files.values())),
        'members':len(files)+len(dirs),
        'files':[{'name':n,'bytes':len(raw),'sha256':h(raw)} for n,raw in sorted(files.items())]}
    return encoded, inv


def fixture(sequences=range(4)):
    return {f'rank-9/{sid:04d}/{n}':f'fixture-only-{sid}-{n}\n'.encode()*5 for sid in sequences for n in NAMES}


def emit(data, inv, sequences):
    sink = io.BytesIO()
    proof = engine.stream_members_to_wire(io.BytesIO(data),inv,sequences,sink)
    return sink.getvalue(),proof


def receive(raw, inv, sequences, label):
    out = OUT/label
    return wire.receive_original_batch_members(io.BytesIO(raw),inv,sequences,out,0,engine.inventory_contract)


def reject(label, callback):
    try:
        callback()
    except (AssertionError,EOFError,ValueError,KeyError,tarfile.TarError,OSError):
        checks.append({'check':label,'rejected':True})
    else:
        raise AssertionError('unsafe control unexpectedly admitted: '+label)


def frames(raw):
    f = io.BytesIO(raw)
    result = []
    while f.tell()<len(raw):
        header = json.loads(f.readline())
        body = f.read(header['bytes']) if header['type']=='file' else b''
        result.append((header,body))
    return result


def rebuild(items):
    sink = bytearray()
    for header, body in items:
        header = copy.deepcopy(header)
        if header['type']=='complete':
            header['preceding_wire_bytes']=len(sink)
            header['preceding_wire_sha256']=h(sink)
        sink.extend(wire._header(header))
        sink.extend(body)
    return bytes(sink)


def main():
    assert not OUT.exists()
    OUT.mkdir()
    original_pins = {
        'original_source_member_wire.py':'a9a580dcab46fb38da014e6274c8ee9f3aae39ed34d01471ed67e43ad3b1abbd',
        'stream_original_archive_selected_sequence_wire.py':'df78358ee5308e837db24d558646230a0c2e28ab3a3eb0f2858aeb1611b328c5',
        'single_xz_original_wire_stream.py':'ca8e1e28efd22ee0a0e8d4e82c89fb2be700611a1bc8bc7b6df48ac67ddb7207'}
    for name,pin in original_pins.items():
        assert h((P/name).read_bytes())==pin
    files = fixture()
    data,inv = archive(files)
    selected = ['0001','0003']
    raw,proof = emit(data,inv,selected)
    result = receive(raw,inv,selected,'positive-two-sequences')
    assert len(result['files'])==14
    assert proof['all_original_file_members_SHA_passed']==28
    assert proof['all_original_directory_members_checked']==5
    for row in result['files']:
        assert Path(row['path']).read_bytes()==files[row['archive_member']]
    assert (OUT/'positive-two-sequences/0001/plan.json').read_bytes()!=(OUT/'positive-two-sequences/0003/plan.json').read_bytes()
    checks.append({'check':'two_sequences_all14_exact_bytes_and_unselected_members_verified','passed':True})
    receive(raw,inv,tuple(selected),'positive-tuple-representation')
    checks.append({'check':'canonical_list_tuple_equivalence','passed':True})
    six_files = fixture(range(6))
    six_data,six_inv = archive(six_files)
    six_raw,six_proof = emit(six_data,six_inv,[f'{x:04d}' for x in range(6)])
    six = receive(six_raw,six_inv,[f'{x:04d}' for x in range(6)],'positive-six-sequences')
    assert len(six['files'])==42 and six_proof['all_original_file_members_SHA_passed']==42
    checks.append({'check':'maximum_six_sequences_all42_exact_files','passed':True})
    for label,ids in [('empty',[]),('single',['0001']),('duplicate',['0001','0001']),
                      ('unsorted',['0003','0001']),('unknown',['0001','0099']),
                      ('too_many',[f'{x:04d}' for x in range(7)]),
                      ('path_escape',['../x','0001'])]:
        reject('selection_'+label,lambda ids=ids:emit(data,inv,ids))
    wrong=copy.deepcopy(inv)
    wrong['files'][0]['sha256']='0'*64
    reject('unselected_member_wrong_SHA',lambda:emit(data,wrong,selected))
    wrong=copy.deepcopy(inv)
    next(r for r in wrong['files'] if r['name']=='rank-9/0001/plan.json')['sha256']='0'*64
    reject('selected_member_wrong_SHA',lambda:emit(data,wrong,selected))
    wrong=copy.deepcopy(inv);wrong['archive_sha256']='0'*64
    reject('whole_archive_wrong_SHA',lambda:emit(data,wrong,selected))
    wrong=copy.deepcopy(inv);wrong['archive_bytes']+=1
    reject('whole_archive_wrong_size',lambda:emit(data,wrong,selected))
    wrong=copy.deepcopy(inv);wrong['unpacked_file_bytes']+=1
    reject('inventory_unpacked_size_wrong',lambda:emit(data,wrong,selected))
    wrong=copy.deepcopy(inv);wrong['files']=[r for r in wrong['files'] if r['name']!='rank-9/0001/plan.json']
    wrong['unpacked_file_bytes']=sum(r['bytes'] for r in wrong['files']);wrong['members']-=1
    reject('incomplete_selected_seven_members',lambda:emit(data,wrong,selected))
    duplicate=tarfile.TarInfo('rank-9/0001/plan.json');duplicate.size=len(files[duplicate.name])
    extra,extra_inv=archive(files,[(duplicate,files[duplicate.name])])
    reject('duplicate_tar_member',lambda:emit(extra,extra_inv,selected))
    escape=tarfile.TarInfo('../escape');escape.size=1
    extra,extra_inv=archive(files,[(escape,b'x')])
    reject('tar_path_escape',lambda:emit(extra,extra_inv,selected))
    link=tarfile.TarInfo('rank-9/0001/link');link.type=tarfile.SYMTYPE;link.linkname='/tmp/escape'
    extra,extra_inv=archive(files,[(link,b'')])
    reject('tar_symlink',lambda:emit(extra,extra_inv,selected))
    reject('truncated_archive',lambda:emit(data[:-8],inv,selected))
    items=frames(raw)
    bad=copy.deepcopy(items);bad[0][0]['sequences']=['0001']
    reject('wire_selection_subset',lambda:receive(rebuild(bad),inv,selected,'bad-subset'))
    bad=copy.deepcopy(items);bad[1][0]['name']='rank-9/0001/../escape'
    reject('wire_member_path_escape',lambda:receive(rebuild(bad),inv,selected,'bad-path'))
    bad=copy.deepcopy(items);bad.insert(2,copy.deepcopy(bad[1]))
    reject('wire_duplicate_member',lambda:receive(rebuild(bad),inv,selected,'bad-duplicate'))
    bad=copy.deepcopy(items);del bad[-2]
    reject('wire_missing_member',lambda:receive(rebuild(bad),inv,selected,'bad-missing'))
    bad=copy.deepcopy(items);body=bad[1][1];bad[1]=(bad[1][0],b'X'+body[1:])
    reject('wire_changed_payload',lambda:receive(rebuild(bad),inv,selected,'bad-payload'))
    reject('wire_trailing_bytes',lambda:receive(raw+b'extra',inv,selected,'bad-tail'))
    reject('wire_truncated',lambda:receive(raw[:-8],inv,selected,'bad-truncated'))
    reject('wire_existing_output',lambda:receive(raw,inv,selected,'positive-two-sequences'))
    reject('wire_oversized_header',lambda:receive(b'X'*(wire.MAX_HEADER+1),inv,selected,'bad-header'))
    # Real source byte ranges are local control payload, not admitted sequence DBs.
    source=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-rank4-sequence0077-source-four-lane-readback-20261028T0320/original0077/sequence-0.sqlite')
    real=fixture()
    ranges=[]
    with source.open('rb') as f:
        for sid,offset in [('0001',0),('0003',64*1024**2)]:
            f.seek(offset);block=f.read(16*1024**2);assert len(block)==16*1024**2
            real[f'rank-9/{sid}/sequence-0.sqlite']=block
            ranges.append({'source':str(source),'offset':offset,'bytes':len(block),'sha256':h(block)})
    original,original_inv=archive(real)
    sink=io.BytesIO();encoder=outer.SingleXZWriter(sink)
    full_proof=engine.stream_members_to_wire(io.BytesIO(original),original_inv,selected,encoder)
    encoded=sink.getvalue();outer_sender=encoder.proof()
    required=sum(r['bytes'] for r in original_inv['files'] if r['name'].split('/')[1] in selected)
    decoder=outer.BoundedSingleXZReader(io.BytesIO(encoded),required+16*wire.MAX_HEADER)
    actual=wire.receive_original_batch_members(decoder,original_inv,selected,OUT/'real-ranges-two-sequences',0,engine.inventory_contract)
    assert decoder.proof()==outer_sender and len(actual['files'])==14
    for row in actual['files']:
        assert Path(row['path']).read_bytes()==real[row['archive_member']]
    checks.append({'check':'real32MiB_source_ranges_two_sequence_single_XZ_exact_readback','passed':True})
    for name,pin in original_pins.items():assert h((P/name).read_bytes())==pin
    result={'at':datetime.datetime.now().astimezone().isoformat(),
        'kind':'local_batch_transport_integrity_controls_only','checks':checks,'checks_passed':len(checks),
        'real_source_ranges':ranges,'real_source_range_bytes':32*1024**2,
        'actual_selected_payload_bytes':required,'encoded_wire_bytes':len(encoded),
        'single_XZ_CRC64_exact_EOF_and_prefix_SHA_passed':True,
        'all_original_fixture_member_SHA_passed':full_proof['all_original_file_members_SHA_passed'],
        'all14_selected_file_SHA_rechecked':True,'same_basenames_separated_by_sequence':True,
        'source_code_pins':{str(P/n):h((P/n).read_bytes()) for n in [
            'original_source_batch_member_wire.py','stream_original_archive_selected_batch_wire.py',
            'check_original_batch_source_wire.py',*original_pins]},
        'Linux_runtime_qualified':False,'real_registered_full_archive_read':False,
        'remote_execution':False,'deployed':False,'numeric_execution':False,
        'teacher_modified':False,'original_files_deleted':False,'full_A_K_complete':False}
    with (OUT/'local-controls-terminal.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
