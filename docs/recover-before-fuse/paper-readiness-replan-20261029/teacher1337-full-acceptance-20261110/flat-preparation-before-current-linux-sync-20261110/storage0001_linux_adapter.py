"""Replace only the old Mac source-admission prefix, preserving storage logic."""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
import sys

WRAPPER_SHA='3722c5e7e834c70e02232000a382d2f7e680c01eb2a1b0f3a36dc54c4c23bb81'
PREP_SHA='d5956f754fdddee38fa09e6806e8ac388a791075dffd1b418a668ed7da0a80ab'
ARCHIVE_SHA='49916c0eaaa163b8ae93eb98bbee3bcecdebb5bc519b61de593ab9dd55f3ef2f'
ARCHIVE_BYTES=52923689372
SOURCE_TASK='da292c8e4a084b689f8b1daedbc42cbd'
BASE=Path('/Volumes/Data/test/recover-before-fuse')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def adapted_main(raw):
    assert hashlib.sha256(raw).hexdigest()==WRAPPER_SHA
    tree=ast.parse(raw)
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    indices=[i for i,n in enumerate(original.body) if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=='original' for t in n.targets)]
    assert indices==[12]
    changed=copy.deepcopy(original)
    replacement=ast.parse('prep, expected = admitted_linux_source()').body
    changed.body=replacement+changed.body[12:]
    reverse=copy.deepcopy(changed)
    reverse.body=copy.deepcopy(original.body[:12])+reverse.body[len(replacement):]
    assert ast.dump(reverse,include_attributes=False)==ast.dump(original,include_attributes=False)
    assert ast.dump(ast.Module(body=changed.body[1:],type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=original.body[12:],type_ignores=[]),include_attributes=False)
    return changed,dict(original_wrapper_SHA256=WRAPPER_SHA,source_admission_prefix_nodes_replaced=12,
        original_storage_compaction_independent_readback_seal_and_preservation_body_AST_unchanged=True,
        full_main_AST_reverse_equal=True,Mac_source_admission_not_claimed_on_Linux=True)


def validate_metadata(prep,original,source):
    assert original['sequence']=='0001' and original['seed']==1337 and original['source_task']==SOURCE_TASK
    expected=copy.deepcopy(original)
    expected['python']=str(Path(sys.executable).absolute())
    expected['source_receipt']=prep['source_receipt']
    expected['source_receipt_format']='current_ClearML_original_rank_archive_all_seven_v1'
    assert prep==expected
    assert prep['source_receipt']['path'].startswith(str(BASE)+'/')
    assert source['source_task']==SOURCE_TASK and source['artifact_key']=='replay-rank1'
    assert source['archive_bytes']==ARCHIVE_BYTES and source['archive_sha256']==ARCHIVE_SHA
    for key in ['full_archive_SHA_and_exact_EOF_passed','all_original_seven_SHA_passed',
                'all_selected_files_independently_reread_after_extraction','registered_source_before_after_unchanged']:
        assert source[key] is True
    assert source['Mac_current_files_SHA_checked'] is False
    assert source['source_location']=='current_registered_original_ClearML_archive'
    rows={r['archive_member']:r for r in original['original_files']}
    assert len(rows)==7 and source['original_seven']=={
        name:dict(bytes=r['bytes'],sha256=r['sha256']) for name,r in rows.items()}
    assert prep['max_storage_output_bytes']==42196000768 and prep['free_storage_reserve_bytes']==8589934592
    return rows


def run(control):
    assert sys.platform=='linux' and not sys.flags.optimize
    control=Path(control).absolute()
    assert control.is_relative_to(BASE) and not any(p.is_symlink() for p in (control,*control.parents))
    original_path=control/'original-preparation.json'
    assert sha(original_path)==PREP_SHA
    original=json.loads(original_path.read_bytes())
    wrapper=control/'original-run-storage-once.py'
    raw=wrapper.read_bytes()
    fn,patch=adapted_main(raw)
    def admitted():
        prep=json.loads((control/'derived-preparation.json').read_bytes())
        current=Path(prep['source_receipt']['path'])
        assert current.stat().st_size==prep['source_receipt']['bytes'] and sha(current)==prep['source_receipt']['sha256']
        source=json.loads(current.read_bytes())
        rows=validate_metadata(prep,original,source)
        assert sha(wrapper)==prep['entry_sha256']==WRAPPER_SHA
        for pin in prep['source_pins']:
            path=Path(pin['path'])
            assert path.is_relative_to(BASE) and not any(p.is_symlink() for p in (path,*path.parents))
            assert path.stat().st_size==pin['bytes'] and sha(path)==pin['sha256']
        return prep,rows
    spec=importlib.util.spec_from_file_location('frozen_storage_wrapper_source_only',wrapper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    namespace=dict(module.__dict__,admitted_linux_source=admitted)
    # The new task's fresh directory is separate from the preserved old attempt.
    namespace['HERE']=BASE/'output'
    namespace['ATTEMPT']=BASE/'output/attempt-once'
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),
                 '<explicit-registered-source-storage-adapter>','exec'),namespace)
    with (BASE/'output/storage-source-adapter.json').open('x') as stream:
        json.dump(dict(patch,adapter_SHA256=sha(__file__),
             source_download_completed_before_storage_function=True,
             storage_function_source_transfer_false_does_not_claim_no_prior_download=True,
             old_Mac_attempt_not_reused=True),stream,indent=2)
    namespace['main']()


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1])
