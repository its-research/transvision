"""Merge already SHA-bound evidence identities; grants no cohort admission.

The caller must bind and read back the source catalogs and every staged file.
Original roots, expected totals, report bytes and source identities are kept.
"""
import copy
from pathlib import PurePosixPath


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index_records(records):
    sources, destinations = {}, set()
    for row in records:
        require(set(row) == {'source_path', 'relative_path', 'bytes', 'sha256'}, 'record fields')
        source, rel = row['source_path'], row['relative_path']
        require(isinstance(source, str) and source.startswith('/') and '\0' not in source, 'source identity')
        require(isinstance(rel, str), 'destination type')
        path = PurePosixPath(rel)
        require(str(path) == rel and not path.is_absolute() and '..' not in path.parts
                and rel not in ('', '.') and '\\' not in rel, 'unsafe destination')
        require(type(row['bytes']) is int and row['bytes'] >= 0, 'bytes')
        digest = row['sha256']
        require(isinstance(digest, str) and len(digest) == 64
                and all(x in '0123456789abcdef' for x in digest), 'SHA')
        require(source not in sources and rel not in destinations, 'duplicate mapping')
        sources[source] = row
        destinations.add(rel)
    return sources, destinations


def merge_catalog(base, overlay):
    """Return merged catalog and copy mapping, rejecting conflicting identities."""
    require(base['kind'] == overlay['kind'] == 'teacher3407_portable_preserved_evidence_catalog_v1', 'catalog kind')
    known, destinations = index_records(base['files'])
    index_records(overlay['files'])
    require(len(overlay['files']) == 31, 'complete original0056 closure required')
    result = copy.deepcopy(base)
    copies, reused = [], []
    for row in overlay['files']:
        source = row['source_path']
        if source in known:
            require(all(known[source][k] == row[k] for k in ('bytes', 'sha256')), 'conflicting source identity')
            reused.append(source)
            continue
        destination = 'cross0056/' + row['relative_path']
        require(destination not in destinations, 'destination collision')
        item = dict(row, relative_path=destination)
        result['files'].append(item)
        known[source] = item
        destinations.add(destination)
        copies.append({'source_relative_path': row['relative_path'], 'destination_relative_path': destination,
                       'source_path': source, 'bytes': row['bytes'], 'sha256': row['sha256']})
    index_records(result['files'])
    require({k:v for k,v in result.items() if k != 'files'} ==
            {k:v for k,v in base.items() if k != 'files'}, 'non-file admission fields changed')
    return result, copies, reused
