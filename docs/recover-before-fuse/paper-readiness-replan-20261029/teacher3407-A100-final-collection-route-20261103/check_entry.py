"""Linux synthetic controls and existing local package inspection only.

Never calls main/admit/fetch_package, real HTTP/SDK, models or event oracles.
Owned synthetic outputs are retained for audit, including rejection fixtures.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import platform
import tarfile
from unittest.mock import patch

import task_entry as entry


def rejects(call):
    try:
        call()
    except (ValueError, AssertionError):
        return
    raise AssertionError('required rejection was not observed')


def main():
    assert platform.system() == 'Linux'
    root = Path(__file__).parent/'software-control-output'
    assert not root.exists()
    root.mkdir()
    plan = dict(approved=True,scope='teacher3407_A100_original_terminal_collection_and_sixscope_once',
                maximum_attempts=1,automatic_retry=False,source_deletion_allowed=False,
                source_task='18abed2123c14d63ac411ec7ea6ba611',package_bytes=58518202,
                package_sha256='d2c68d9d21132f292eab2dada279b8cf87a08bc9e562e9d09ee2b20a5d1bb4e9',
                semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
                sequences=46,events=7445,factor_rows=223355,targets=5560061)
    entry.validate_plan(plan)
    bad_values = [('approved',False),('maximum_attempts',True),('automatic_retry',True),
                  ('source_deletion_allowed',True),('source_task','other'),('package_sha256','0'*64),
                  ('semantic_ATOL_RTOL',[1e-6,1e-6]),('factor_rows',225177),('sequences',45)]
    for key,value in bad_values:
        altered=copy.deepcopy(plan);altered[key]=value
        rejects(lambda:entry.validate_plan(altered))
    for name in ('', '.', '..', '../outside', '/outside', 'a//b', 'a/../b', 'a\\b'):
        rejects(lambda:entry.safe_name(name))
    assert entry.safe_name('a/b.json').as_posix() == 'a/b.json'
    group_names=list(entry.GROUPS)
    eight='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'
    for selected in group_names:
        rows={name:dict(task=None) for name in [*group_names,eight]}
        rows[selected]['task']={'id':'synthetic-owned'}
        assert entry.validate_worker_ownership(rows,'synthetic-owned',entry.GROUPS[selected],'') == selected
        bad=copy.deepcopy(rows);bad[eight]['task']={'id':'other'}
        rejects(lambda:entry.validate_worker_ownership(bad,'synthetic-owned',entry.GROUPS[selected],''))
        rejects(lambda:entry.validate_worker_ownership(rows,'synthetic-owned',{'wrong-UUID'},''))
        rejects(lambda:entry.validate_worker_ownership(rows,'synthetic-owned',entry.GROUPS[selected],'synthetic-process'))
        bad=copy.deepcopy(rows)
        other=next(name for name in group_names if name!=selected)
        bad[other]['task']={'id':'synthetic-owned'}
        rejects(lambda:entry.validate_worker_ownership(bad,'synthetic-owned',entry.GROUPS[selected],''))
    package=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher3407-A100-final-collection-source-package-preparation-v2-20261103/original-terminal-and-sixscope-sources.tar.gz')
    records=entry.inspect_package(package)
    assert len(records)==731 and sum(row['bytes'] for row in records.values())==138485344
    assert max(row['bytes'] for row in records.values()) <= 64*1024**2
    for role,name in [('collector','collect_optimized_remaining45.py'),('bridge','join_optimized_targets_source_aware_five_scopes_v2.py')]:
        assert records[str(entry.COLLECTOR/name)]['sha256']==entry.PINS[role]
    # Exercise actual materialization using a tiny synthetic member while the
    # real fixed-package identity/manifest checks were exercised separately.
    tiny=root/'synthetic.tar.gz';payload=b'{"synthetic":true}\n'
    with tarfile.open(tiny,'w:gz') as stream:
        member=tarfile.TarInfo('owned/report.json');member.size=len(payload)
        stream.addfile(member,io.BytesIO(payload))
    specs={'owned/report.json':dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())}
    destination=root/'materialized'
    with patch.object(entry,'BASE',destination),patch.object(entry,'inspect_package',return_value=specs):
        assert entry.extract_package(tiny)==specs
        assert (destination/'owned/report.json').read_bytes()==payload
        rejects(lambda:entry.extract_package(tiny))
    bad=copy.deepcopy(specs);bad['owned/report.json']['sha256']='0'*64
    with patch.object(entry,'BASE',root/'wrong-member-preserved'),patch.object(entry,'inspect_package',return_value=bad):
        rejects(lambda:entry.extract_package(tiny))
    out=root/'output';out.mkdir();(out/'report.json').write_bytes(payload)
    workspace=root/'archive-work';workspace.mkdir()
    archive,index=entry.preserve_outputs(out,workspace)
    receipt=json.loads(index.read_bytes())
    assert receipt['archive_sha256']==entry.sha(archive) and receipt['all_member_SHA_readback_passed'] is True
    assert receipt['members']['report.json']['sha256']==hashlib.sha256(payload).hexdigest()
    linked=root/'symlink-result';linked.mkdir();(linked/'alias').symlink_to(out/'report.json')
    rejects(lambda:entry.preserve_outputs(linked,workspace))
    # One owned failing subprocess must run exactly once and retain both logs.
    counter=root/'failure-counter.txt'
    command=[__import__('sys').executable,'-B','-c',
             'from pathlib import Path; p=Path('+repr(str(counter))+'); p.open("a").write(str(1)+chr(10)); raise SystemExit(9)']
    rejects(lambda:entry.run_original(command,workspace,'synthetic-failure'))
    assert counter.read_text()==str(1)+chr(10)
    assert (workspace/'synthetic-failure.stdout').is_file() and (workspace/'synthetic-failure.stderr').is_file()
    result=dict(authority_negative_controls=9,path_negative_controls=8,
                both_physical_groups_and_overlap_rejections_passed=True,
                real_frozen_package_metadata_inspected=True,real_original_sources_materialized=False,
                synthetic_materialization_SHA_and_preservation_passed=True,
                failing_owned_subprocess_not_retried=True,
                real_HTTP_or_SDK_or_model_or_event_or_Task_main_executed=False,
                actual_A100_runtime_qualified=False)
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
