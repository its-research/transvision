"""Storage-only full witness comparison. Never invokes teacher numerical oracles."""
from pathlib import Path
import datetime, hashlib, importlib.util, json, sqlite3, sys, time, zlib, traceback
HERE = Path(__file__).resolve().parent
STORE = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-original0030-source-bound-lossless-storage-20261028T0932')
DB = STORE / 'sequence0030.compact.sqlite'
DB_SHA = '67a398d76e5838690269cc5515badf759228925ccec6cc26f425c25dd6a67ccf'
READERS = {'original': '56d315746ef08186622898e7bf19723951a87b73c89cfcb1c1f6719cbdf84b10', 'candidate': '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'}

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()

def write(p, d):
    with p.open('x') as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write('\n')

def main():
    out = Path('/output/linux-generated-controls')
    out.mkdir(exist_ok=False)
    readers = {}
    started = time.monotonic()
    cpu_started = time.process_time()
    failure = None
    try:
        for name, pin in READERS.items():
            path = HERE / (name + '_reader.py')
            assert sha(path) == pin
            spec = importlib.util.spec_from_file_location(name + '_independent_transport_control', path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            readers[name] = mod
        fixtures = []
        for i in range(2):
            f = out / ('generated-' + str(i) + '.sqlite')
            db = sqlite3.connect(f)
            db.executescript('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER,payload BLOB);CREATE TABLE priority_witness_chunks(sha TEXT PRIMARY KEY,raw_bytes INTEGER,payload BLOB);')
            raw = b'{"generated_storage_only":[1,2,3]}'
            key = hashlib.sha256(raw).hexdigest()
            db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)', (key, len(raw), zlib.compress(raw) if i == 0 else zlib.compress(b'wrong')))
            db.commit()
            db.close()
            fixtures.append(f)
        for name, mod in readers.items():
            original_decode = mod.decode
            decode_calls = [0]

            def counted_decode(db, key, original_decode=original_decode, decode_calls=decode_calls):
                decode_calls[0] += 1
                return original_decode(db, key)
            mod.decode = counted_decode
            db = mod.connect(fixtures[0], sha(fixtures[0]))
            a = db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?', (key,)).fetchone()[0]
            b = db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?', (key,)).fetchone()[0]
            assert a == b == zlib.compress(raw, 1)
            assert decode_calls[0] == (1 if name == 'candidate' else 2)
            if name == 'candidate':
                assert db.payload_cache_stats()['hits'] == 1
            db.close()
            if name == 'candidate':
                assert db.payload_cache_stats()['stored_bytes'] == 0
            broken = mod.connect(fixtures[1], sha(fixtures[1]))
            rejected = False
            try:
                broken.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?', (key,)).fetchone()
            except sqlite3.OperationalError:
                rejected = True
            finally:
                broken.close()
            assert rejected, 'per-connection isolation and original corruption rejection required'
            mod.decode = original_decode
        write(out / 'generated-controls.json', dict(exact_legacy_bytes=True, cache_hit_avoids_cold_decode=True, corrupt_payload_rejected_by_both=True, cache_does_not_cross_database=True, cache_released_on_close=True, numerical_oracles_executed=False))
        return
    except BaseException:
        failure = traceback.format_exc()
        write(out / 'failure.json', dict(traceback=failure, automatic_retry=False))
        raise
    finally:
        write(out / 'terminal.json', dict(failure=failure, wall_seconds=time.monotonic() - started, CPU_seconds=time.process_time() - cpu_started, source_deleted=False, automatic_retry=False, numerical_oracles_executed=False))
if __name__ == '__main__':
    main()
