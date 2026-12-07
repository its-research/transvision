"""Build the unit 35 checks from their qualified roundoff and fresh-state programs."""
import json
import re
from pathlib import Path
from join_216_stage import put
from prepare_control_census import ROOT, digest, encoded, save_once
from stage_direct_pair_216 import external

DIR = ROOT/'unit35-216-followup'
BASE = '/run/media/lbin/data/recover-before-fuse/V2V-unit35-acceptance-20261127'
REV = 'ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
DB = 'dc2e3111c97d1e393771bab7121f91ba4b1733beaf155440ee860f20c0afbd01'
ARC = '9c8d0c9f8b4a48f34af3d3e6711d722ffec3281d590d05b203c23b34654804dd'
SOURCE_JOIN = '366b64dead4d2b8bd01a19a90958e12b3bfc8a63d9b06283c256e50f1d9fdffb'
REF80 = ROOT/'unit80-216-followup'


def adapt80(name):
    # Reuse the frozen checks and replace only the case identity and observed counts.
    body=(REF80/name).read_text()
    for old,new in [('cfcaa564cf147a1015cc41c6e42d8a03037cc37e69ad4a9c764a44ea1db4e950',DB),
                    ('60ee7917884205077647f306eb37ec5e259d8e048dba8b7900faba668fe144c3',ARC),
                    ('unit80','unit35'),('frozen_join80','frozen_join35')]:
        body=body.replace(old,new)
    for old,new in [(80,35),(80567,88702),(47936,48000),(22476,19128),(7357882,3107647),
                    (26037,24800),(6710059,2756124),(3407,2027),(200000,0)]:
        body=re.sub(r'\b'+str(old)+r'\b',str(new),body)
    compile(body,name,'exec')
    return body.encode()


def programs():
    ro=(ROOT/'roundoff_216.py').read_text()
    old="(f'unit{n}-prior.json' if n==53 else f'unit{n}-prior.json.gz')"
    assert ro.count(old)==1
    ro=ro.replace(old,"'historical-ci-review.json'")
    launcher=(ROOT/'launch_roundoff_216.py').read_text()
    assert launcher.count('for n in (53,75,78):')==1
    launcher=launcher.replace('for n in (53,75,78):','for n in (35,):')
    return {'roundoff_216.py':ro.encode(),'launch_roundoff_216.py':launcher.encode(),
            'verify_sources.py':adapt80('verify_sources.py'),
            'unit35_fresh_216.py':adapt80('unit80_fresh_216.py'),
            'unit35_join_216.py':adapt80('unit80_join_216.py')}


def stage_programs():
    files=programs()
    for name,body in files.items():
        compile(body,name,'exec')
        put(name,body,remote_root=BASE)
    pins=encoded({n:digest(b) for n,b in files.items()})
    put('program-pins.json',pins,remote_root=BASE)
    save_once(DIR/'program-pins.json',pins)


if __name__=='__main__':
    stage_programs()
