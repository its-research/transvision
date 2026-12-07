"""Keep verified native draw outputs in a transactional per-cohort archive."""

import hashlib
from pathlib import Path
import shutil
import sqlite3
import zlib


def create_archive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb'):
        pass
    connection = sqlite3.connect(path)
    connection.execute('''CREATE TABLE evidence (
        draw INTEGER NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL, payload BLOB NOT NULL,
        PRIMARY KEY (draw, path)) WITHOUT ROWID''')
    return connection


def open_archive(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def read_file(connection, draw, name):
    row = connection.execute('SELECT sha256, payload FROM evidence WHERE draw=? AND path=?',
                             (draw, str(name))).fetchone()
    if row is None:
        raise ValueError(f'missing archived draw {draw} file {name}')
    expected, compressed = row
    raw = zlib.decompress(compressed)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'archived draw {draw} file changed: {name}')
    return raw


def archive_draw(connection, draw, work, snapshot, staging):
    """Publish complete draw evidence before releasing its generated staging directory."""
    input_files = set()
    for slot in staging['copies']:
        role = Path(slot['role'])
        name = role / f"{slot['slot']:04d}.txt"
        source = snapshot / role / f"{slot['original_sequence']:04d}.txt"
        staged = work / name
        if staged.is_symlink() or not staged.samefile(source) or staged.stat().st_mode & 0o222:
            raise ValueError('draw slot no longer points to the read-only snapshot')
        input_files.add(name)
    files = sorted(p for p in work.rglob('*') if p.is_file() and p.relative_to(work) not in input_files)
    if any(p.is_symlink() for p in files):
        raise ValueError('unexpected symbolic link in draw evidence')
    with connection:
        for path in files:
            name = str(path.relative_to(work))
            raw = path.read_bytes()
            connection.execute('INSERT INTO evidence VALUES (?,?,?,?)',
                               (draw,name,hashlib.sha256(raw).hexdigest(),zlib.compress(raw,3)))
        for path in files:
            if read_file(connection,draw,path.relative_to(work)) != path.read_bytes():
                raise ValueError('draw evidence archive readback differs')
    shutil.rmtree(work)
