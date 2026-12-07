"""Small Linux controls for the complete registered archive reader."""
from pathlib import Path
import copy
import hashlib
import io
import json
import sys
import tarfile
import tempfile

import verify_complete_artifact_archive as reader


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def packed(rows):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode='w', format=tarfile.USTAR_FORMAT) as archive:
        for name, raw, kind in rows:
            info = tarfile.TarInfo(name)
            info.type = kind
            if kind in (tarfile.REGTYPE, tarfile.AREGTYPE):
                info.size = len(raw)
                archive.addfile(info, io.BytesIO(raw))
            else:
                info.linkname = 'a.json'
                archive.addfile(info)
    return output.getvalue()


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    rows = [('a.json', b'{"synthetic":true}\n', tarfile.REGTYPE),
            ('nested/full-stream.jsonl', b'line1\nline2\n', tarfile.REGTYPE)]
    raw = packed(rows)
    members = {name:dict(bytes=len(value), sha256=sha(value)) for name,value,_ in rows}
    with tempfile.TemporaryDirectory(prefix='complete-archive-controls-') as folder:
        result = reader.verify(io.BytesIO(raw), len(raw), sha(raw), members,
                               keep={'a.json'}, destination=folder)
        assert result['full_archive_and_every_member_SHA_verified_on_Linux'] is True
        assert (Path(folder)/'a.json').read_bytes() == rows[0][1]
        assert not (Path(folder)/rows[1][0]).exists()
    cases = []
    def add(name, payload, pins=None, length=None, digest=None):
        cases.append((name,payload,members if pins is None else pins,
                      len(payload) if length is None else length,
                      sha(payload) if digest is None else digest))
    add('wrong_registered_SHA',raw,digest='0'*64)
    add('declared_archive_too_short',raw,length=len(raw)-1)
    add('declared_archive_too_long',raw,length=len(raw)+1)
    add('truncated_archive',raw[:550],length=len(raw),digest=sha(raw))
    add('extra_bytes_after_archive',raw+b'x',length=len(raw),digest=sha(raw))
    changed=copy.deepcopy(members);changed['a.json']['sha256']='0'*64
    add('wrong_member_SHA',raw,pins=changed)
    changed=copy.deepcopy(members);changed['a.json']['bytes']+=1
    add('wrong_member_length',raw,pins=changed)
    add('missing_member',packed(rows[:1]))
    add('unexpected_member',packed(rows+[('extra',b'x',tarfile.REGTYPE)]))
    add('duplicate_member',packed(rows+[rows[0]]))
    for kind,label in [(tarfile.SYMTYPE,'symbolic_link'),(tarfile.LNKTYPE,'hard_link'),
                       (tarfile.DIRTYPE,'directory_member')]:
        add(label,packed([('a.json',b'',kind),rows[1]]))
    for name,label in [('../escape','parent_traversal'),('/escape','absolute_path'),
                       ('nested\\escape','backslash_path')]:
        add(label,packed([(name,b'x',tarfile.REGTYPE)]))
    rejected=[]
    for name,payload,pins,length,digest in cases:
        try:
            reader.verify(io.BytesIO(payload),length,digest,pins)
        except (AssertionError,tarfile.TarError,EOFError):
            rejected.append(name)
        else:
            raise AssertionError('negative control accepted: '+name)
    print(json.dumps(dict(passed=True,positive_controls=1,negative_controls=rejected,
          reader_SHA256=sha(Path(reader.__file__).read_bytes()),
          full_archive_and_all_member_SHA_checked=True,
          partial_selection_not_claimed_as_full_readback=True,
          real_teacher_payload_opened=False,numerical_oracle_called=False)))


if __name__ == '__main__':
    main()
