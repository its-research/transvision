"""Unqualified full-entry component: explicit new protocol, no import-time work.

Only a source-admitted outer driver may call verify_targets. It still must verify
native producer/model provenance, original factors and complete cohort coverage.
This module does not submit, stop, restart or modify any existing task.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import importlib.util
import json
import platform
import time

ENTRY_SHA='a92fcc7876a8b304b61f3fb0520a2d0bdca58c67fde3409b5c3ad0c874de9f9a'
HELPER_SHA='844490bf54edf7e4ff84f47d505cf1c38086802a670a8c76095637bf5dfc84ac'
READER_SHA='9f5b5c92a074c471a497f781bc3acfcceff8f0274ea22799d2b55f426ba5d491'
JUMPS_SHA='ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956'
NUMERIC_SHA='686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'
TRAJECTORY_SHA='6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b'

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def load(name,path,pin):
    assert sha(path)==pin
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

class RecordingNumeric:
    """Observe real returns; never provide a numerical-result lookup."""
    def __init__(self,original,requests,results,progress):
        self.original=original;self.requests=requests;self.results=results
        self.progress=progress;self.started=0;self.completed=0
        self.aggregate=hashlib.sha256();self.begin=time.monotonic()
        self.cpu_begin=time.process_time();self.last=self.begin
        self.trees=dict(started=0,completed=0)

    def observe(self,force=False):
        now=time.monotonic()
        if force or now-self.last>=15:
            self.progress(dict(stage='single_pass_real_numeric_observation',
                numeric_calls_started=self.started,numeric_calls_completed=self.completed,
                tree_verifications_started=self.trees['started'],tree_verifications_completed=self.trees['completed'],
                wall_seconds=now-self.begin,CPU_seconds=time.process_time()-self.cpu_begin,
                guard_pass_is_not_numerical_acceptance=True))
            self.last=now

    def __call__(self,record,context,config,witness_loader):
        self.started+=1;self.observe()
        result=self.original(record,context,config,witness_loader)
        ordinal=self.completed+1
        request=hashlib.sha256(canonical([record,context,config])).digest()
        material=canonical(dict(ordinal=ordinal,component=record['component'],
            before=record['probe_witness']['before_sha256'],after=record['probe_witness']['after_sha256'],result=result))
        self.requests.write(request);self.results.write(hashlib.sha256(material).digest())
        self.aggregate.update(material);self.aggregate.update(b'\n')
        self.completed=ordinal;self.observe()
        return result

@contextmanager
def scoped_bindings(numeric,derived,recorder):
    tree=numeric.tree_module;original_tree=numeric.RootTree
    original_candidate=numeric.verify_candidate
    assert original_tree is tree.IndependentRootTree and original_candidate is recorder.original
    class RecordedTree(original_tree):
        def _verify(self):
            recorder.trees['started']+=1;recorder.observe()
            result=derived(self)
            recorder.trees['completed']+=1;recorder.observe()
            return result
    for name in ('__init__','ancestor','cut','upper'):
        assert getattr(RecordedTree,name) is getattr(original_tree,name)
    numeric.RootTree=tree.IndependentRootTree=RecordedTree
    numeric.verify_candidate=recorder
    try:
        yield
    finally:
        unchanged=(numeric.RootTree is RecordedTree and tree.IndependentRootTree is RecordedTree
                   and numeric.verify_candidate is recorder)
        numeric.RootTree=tree.IndependentRootTree=original_tree
        numeric.verify_candidate=original_candidate
        assert unchanged,'unexpected scoped binding mutation'

def verify_targets(entry,database,row,*,sequence,configuration,events,expected_labels,output,progress=lambda _:None):
    """Real execution is not authorized by importing or compiling this module."""
    import os
    import resource
    import traceback
    assert platform.system()=='Linux' and not __import__('sys').flags.optimize
    assert type(expected_labels) is int and expected_labels>0 and events
    assert sha(entry.__file__)==ENTRY_SHA
    identity=entry.bind_database(database,row,sequence=sequence,configuration=configuration,events=events)
    trajectory,bind=entry.load_oracles();numeric=trajectory.numeric
    assert sha(numeric.__file__)==NUMERIC_SHA and sha(trajectory.__file__)==TRAJECTORY_SHA
    original=numeric.verify_candidate
    assert original.__name__=='verify_candidate'
    assert Path(original.__code__.co_filename).resolve()==Path(numeric.__file__).resolve()
    here=Path(__file__).resolve().parent
    helper=load('_explicit_single_pass_helper',here/'guarded_single_pass.py',HELPER_SHA)
    reader=load('_explicit_single_pass_reader',here/'single_pass_report_contract.py',READER_SHA)
    jumps=load('_explicit_single_pass_jumps',entry.ROOT/'jumps_once.py',JUMPS_SHA)
    derived,tree_proof=jumps.checked_method(numeric.RootTree._verify)
    assert tree_proof['reverse_transform_full_AST_equals_original'] is True
    assert tree_proof['original_assert_count']==tree_proof['candidate_assert_count']==12
    output=Path(output);assert output.is_absolute() and not output.exists()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    output.mkdir();begin=time.monotonic();cpu=time.process_time()
    request_path=output/'candidate-requests.bin';result_path=output/'candidate-results.bin'
    try:
        with request_path.open('xb') as requests,result_path.open('xb') as results:
            recorder=RecordingNumeric(original,requests,results,progress)
            def frozen_progress(value):
                progress(dict(stage='single_pass_frozen_driver_progress',frozen_driver=value,
                    actual_numeric_calls_completed=recorder.completed,guard_pass_is_not_numerical_acceptance=True))
            with scoped_bindings(numeric,derived,recorder):
                with bind(database,row['sha256'],[(numeric,NUMERIC_SHA),(trajectory,TRAJECTORY_SHA)]) as bridge:
                    result=helper.verify_database(numeric,trajectory,database,row['sha256'],progress=frozen_progress)
                    assert bridge.open_count==2
            assert numeric.verify_candidate is original
            assert recorder.started==recorder.completed==expected_labels
            assert recorder.trees['started']==recorder.trees['completed']
            recorder.observe(force=True)
            requests.flush();results.flush();os.fsync(requests.fileno());os.fsync(results.fileno())
        assert entry.bind_database(database,row,sequence=sequence,configuration=configuration,events=events)==identity
        assert sha(database)==row['sha256']
        assert sha(entry.__file__)==ENTRY_SHA
        assert sha(numeric.__file__)==NUMERIC_SHA and sha(trajectory.__file__)==TRAJECTORY_SHA
        for name,pin in entry.PINS.items():assert sha(entry.ROOT/'independent-storage-v2'/name)==pin
        assert sha(here/'guarded_single_pass.py')==HELPER_SHA and sha(here/'single_pass_report_contract.py')==READER_SHA
        report=dict(phase='candidate',events=len(events),labels=expected_labels,result=result,
            label_result_aggregate_sha256=recorder.aggregate.hexdigest(),requests_SHA256=sha(request_path),results_SHA256=sha(result_path),
            wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,
            process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            tree_rewrite_proof=tree_proof,tree_verification_counters=recorder.trees,
            original_floating_point_source_unchanged=True,formal_same_resource_repeats=False)
        expected=dict(database_sha256=row['sha256'],events=len(events),labels=expected_labels)
        checked=reader.validate(report,expected,request_path.read_bytes(),result_path.read_bytes())
        with (output/'candidate-report.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
        joined=dict(kind='teacher_single_pass_sequence_target_protocol_v1',sequence_id=sequence,
            database_identity=identity,protocol_report=report,protocol_field_and_stream_readback=checked,
            single_pass_source_SHA256=HELPER_SHA,reader_source_SHA256=READER_SHA,
            sequence_executor_source_SHA256=sha(__file__),original_frozen_entry_SHA256=ENTRY_SHA,
            native_source_and_model_provenance_still_required=True,original_factor_parity_still_required=True,
            source_and_full46_six_scope_join_still_required=True,scientific_acceptance=False,
            priority_training_admitted=False,full46_teacher_accepted=False,active_task_switch_authorized=False)
        with (output/'single-pass-protocol.json').open('x') as f:json.dump(joined,f,indent=2,allow_nan=False)
        return joined
    except BaseException:
        with (output/'failure.json').open('x') as f:json.dump(dict(traceback=traceback.format_exc(),automatic_retry=False,
            partial_streams_preserved=True,scientific_acceptance=False),f)
        raise
