"""Linux source verification and guards for relocating remaining storage work."""
from pathlib import Path
import copy
import datetime
import hashlib
import importlib.util
import json
import sys

ROOT=Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
FILES=ROOT/'storage0001-frozen-inputs'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    assert sha(FILES/'original-six-storage-preparation.json')=='51c8228e99405b9d08ce776f0efe61e3ba32a970f0c4d1ee54753f71f50fcc81'
    assert sha(FILES/'original-source-receipt.json')=='80b6311b5e76a0f307917463e1a180d1ce2764fe332cfd15ad780ed127b3cf67'
    manifest=json.loads((FILES/'original-six-storage-preparation.json').read_bytes())
    row=next(r for r in manifest['entries'] if r['sequence']=='0001')
    assert sha(FILES/'original-preparation.json')==row['preparation']['sha256']
    assert sha(FILES/'original-run-storage-once.py')==row['entry']['sha256']
    prep=json.loads((FILES/'original-preparation.json').read_bytes())
    sources=[]
    for pin in prep['source_pins']:
        f=FILES/Path(pin['path']).name
        assert f.stat().st_size==pin['bytes'] and sha(f)==pin['sha256']
        compile(f.read_bytes(),str(f),'exec')
        sources.append(dict(pin,transport_source=str(f)))
    spec=importlib.util.spec_from_file_location('storage_Linux_adapter',ROOT/'storage0001_linux_adapter.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    _,patch=adapter.adapted_main((FILES/'original-run-storage-once.py').read_bytes())
    source=dict(source_task=adapter.SOURCE_TASK,artifact_key='replay-rank1',archive_bytes=adapter.ARCHIVE_BYTES,
        archive_sha256=adapter.ARCHIVE_SHA,full_archive_SHA_and_exact_EOF_passed=True,all_original_seven_SHA_passed=True,
        all_selected_files_independently_reread_after_extraction=True,registered_source_before_after_unchanged=True,
        Mac_current_files_SHA_checked=False,source_location='current_registered_original_ClearML_archive',
        original_seven={r['archive_member']:dict(bytes=r['bytes'],sha256=r['sha256']) for r in prep['original_files']})
    derived=copy.deepcopy(prep)
    derived.update(python=str(Path(sys.executable).absolute()),source_receipt_format='current_ClearML_original_rank_archive_all_seven_v1',
                   source_receipt=dict(path=str(adapter.BASE/'controls/current-source.json'),bytes=1,sha256='a'*64))
    adapter.validate_metadata(derived,prep,source)
    rejected=[]
    mutations=[('source_task','wrong'),('artifact_key','replay-rank2'),('archive_bytes',1),('archive_sha256','0'*64),
       ('full_archive_SHA_and_exact_EOF_passed',False),('all_original_seven_SHA_passed',False),
       ('all_selected_files_independently_reread_after_extraction',False),('registered_source_before_after_unchanged',False),
       ('Mac_current_files_SHA_checked',True),('source_location','historical_Mac_files'),('original_seven',{})]
    for key,value in mutations:
        bad=copy.deepcopy(source);bad[key]=value
        try:adapter.validate_metadata(derived,prep,bad)
        except (AssertionError,KeyError):rejected.append(key)
        else:raise AssertionError('changed source admitted: '+key)
    for key,value in [('max_storage_output_bytes',42196000769),('free_storage_reserve_bytes',1),('sequence','0002'),('python','/old/Mac/python')]:
        bad=copy.deepcopy(derived);bad[key]=value
        try:adapter.validate_metadata(bad,prep,source)
        except (AssertionError,KeyError):rejected.append(key)
        else:raise AssertionError('changed frozen preparation admitted: '+key)
    old=json.loads((FILES/'old-Mac-attempt-current-metadata.json').read_bytes())
    assert old['old_process_not_present_at_observation'] is True
    assert old['old_process_actual_final_exit_code_unknown'] is True
    assert old['old_source_and_outputs_untouched'] is True
    result=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0001',
        original_preparation_SHA256=sha(FILES/'original-preparation.json'),
        original_wrapper_SHA256=sha(FILES/'original-run-storage-once.py'),
        original_source_receipt_SHA256=sha(FILES/'original-source-receipt.json'),
        adapter_SHA256=sha(ROOT/'storage0001_linux_adapter.py'),frozen_sources=sources,
        source_prefix_patch=patch,positive_source_controls=1,negative_source_controls=rejected,
        original_Mac_partial_attempt_preserved_and_not_inherited=True,
        real_index24_required_before_new_Linux_Task=True,
        no_teacher_payload_read=True,no_storage_attempt_started=True,no_numeric_oracle_called=True)
    with (ROOT/'storage0001-frozen-preparation.json').open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
