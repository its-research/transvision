"""Source-bound first five-scope checks for one of the remaining 45 sequences.

The five original numerical functions are called unchanged. This entry never
calls the slow teacher target/trajectory functions and cannot admit a complete
teacher. It preserves a separate attempt directory and rejects duplicate runs.
"""
from pathlib import Path
import argparse
import datetime
import faulthandler
import importlib.util
import json
import os
import sqlite3
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
V1_SHA = '26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377'
import run_original_five_scopes_once as original


def prepare(sequence):
    assert original.ref(original.__file__)['sha256'] == V1_SHA
    assert sequence != '0087' and len(sequence) == 4 and sequence.isdigit()
    context = original.prepare_contract()
    manifest = original.read_ref(context['manifest'])
    row = next(r for r in manifest['rows'] if r['sequence_id'] == sequence)
    selected = next(r for r in context['request']['sequences'] if r['sequence_id'] == sequence)
    database = next(r for r in row['storage']['members'] if r['path'].endswith('.sqlite'))
    assert selected['database'] == database
    assert selected['source_task'] == row['source_task']
    assert selected['archive_sha256'] == row['archive_sha256']
    assert selected['expected_events'] == row['serialized_counts']['events']
    assert selected['expected_labels'] == row['serialized_counts']['labels']
    archive = original.ref(row['archive_path'])
    assert archive['bytes'] == row['archive_bytes'] and archive['sha256'] == row['archive_sha256']
    reference = original.read_ref(context['target_report'])['original_factors']['reference_binding']
    expected_observations = reference['per_sequence_rows'][sequence]
    assert sum(reference['per_sequence_rows'].values()) == 223355
    context.update(sequence=selected, row=row, archive=archive,
                   expected_observations=expected_observations, per_sequence_factors=reference['per_sequence_rows'])
    return context


def stage_database(context, out):
    # Reuse the byte-reading function's body with only the sequence identity
    # literal versioned. This is an I/O adapter; no numerical oracle changes.
    import ast
    source = Path(original.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'stage_database')
    body = ast.get_source_segment(source, node)
    assert body.count('original-0087.sqlite') == 1 and body.count("== '0087'") == 1
    assert body.count("meta['state']['events'] == 20") == 1
    sequence = context['sequence']['sequence_id']
    body = body.replace('original-0087.sqlite', 'original-' + sequence + '.sqlite')
    body = body.replace("meta['schema'] == SCHEMA and meta['sequence_id'] == '0087'",
        "meta['schema'] in ALLOWED_SCHEMAS and meta['sequence_id'] == SEQUENCE")
    body = body.replace("meta['state']['events'] == 20", "meta['state']['events'] == EXPECTED_EVENTS")
    namespace = dict(vars(original), SEQUENCE=sequence, EXPECTED_EVENTS=context['sequence']['expected_events'],
        ALLOWED_SCHEMAS={original.SCHEMA, 'persistent_exclusive_completion_component_identity_v1',
            'persistent_exclusive_completion_allocation_teacher_v1',
            'persistent_exclusive_completion_learned_allocation_v1',
            'persistent_exclusive_completion_teacher_raw_probe_witness_v1'})
    exec(compile(body, str(Path(__file__).absolute()) + ':byte_reader_identity', 'exec'), namespace)
    return namespace['stage_database'](context, out)


def validate(results, context):
    selected, request = context['sequence'], context['request']
    sequence, events = selected['sequence_id'], selected['expected_events']
    assert tuple(results) == original.ORDER
    for name, result in results.items():
        assert result['events'] == events, name
        if name != 'causal':
            assert result['database_sha256'] == selected['database']['sha256']
            assert result['atol'] == result['rtol'] == 1e-8
    raw, structure, causal, fresh, action = (results[k] for k in original.ORDER)
    assert raw['sequence_id'] == structure['sequence_id'] == fresh['sequence'] == sequence
    assert raw['rows'] == causal['observations'] == context['expected_observations']
    assert raw['complete_original_sequence'] is True and raw['original_sequence_events'] == events
    for key in ('all_203_features_and_world_state_values_bound_to_raw_cache',
                'all_contexts_bound_to_exact_first_arrival_history'):
        assert raw[key] is True
    for key in ('final_model_sha256', 'checkpoint_sha256', 'cache_manifest_sha256'):
        assert raw[key] == request[key]
    for key in ('strict_explicit_residual_partition_pass', 'declared_fixed_support_coverage_pass',
                'all_padded_mass_arithmetic_independently_verified'):
        assert structure[key] is True
    for key in ('raw_observation_bytes_and_scalar_columns_verified',
                'all_cumulative_raw_factor_commit_digests_verified',
                'all_admitted_information_and_arrivals_before_decision', 'no_old_factor_rescore'):
        assert causal[key] is True
    assert fresh['stored_states_and_chosen_outputs_checked'] is True and fresh['states'] > 0
    for key in ('all_selected_actions_raw_support_legal', 'bounded_search_gap_and_shared_budget_verified',
                'action_domain_not_restricted_to_retained_posterior', 'own_selected_state_export_verified'):
        assert action[key] is True


def execute(sequence, out):
    assert sys.flags.optimize == 0 and 'torch' not in sys.modules
    context = prepare(sequence)
    resources = original.resource_admission(out, context['sequence']['database']['bytes'])
    out.mkdir()
    started, wall, cpu, stage = original.now(), time.monotonic(), time.process_time(), 'source_readback'
    native = (out / 'native-failure-stacks.txt').open('x')
    faulthandler.enable(native)
    def progress(value):
        row = dict(at=original.now(), sequence_id=sequence, stage=stage,
            wall_seconds=time.monotonic()-wall, CPU_seconds=time.process_time()-cpu, progress=value)
        with (out/'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    try:
        original.write(out/'attempt-start.json', dict(started=started, pid=os.getpid(), sequence_id=sequence,
            entry=original.ref(__file__), original_IO_entry=original.ref(original.__file__),
            preparation_proofs=context['proofs'], scope=list(original.ORDER),
            selected_sequence=context['sequence'], sources=context['sources'], resource_admission=resources,
            authority='First local missing-five checks under the direct complete A-K human goal; no failed-attempt retry.',
            target_trajectory_rerun=False, remote_task_mutations=False, publication=False, transfer=False,
            automatic_retry=False, numeric_tolerances=[1e-8,1e-8]))
        staged = stage_database(context,out)
        original.write(out/'source-readback.json',staged)
        sources = context['sources']
        sys.path.insert(0,str(Path(sources['runtime_raw_cache203_context']['path']).parent))
        cache = original.load('original_five_scope_final_cache',sources['runtime_raw_cache203_context'])
        original.load('teacher_structure',sources['structure'])
        modules = {
            'structure': original.load('versioned_shared_schema_structure',sources['versioned_structure']),
            'causal': original.load('original_five_scope_causal',sources['causal']),
            'fresh_state': original.load('original_five_scope_fresh',sources['fresh_state']),
            'action': original.load('original_five_scope_action',sources['action']),
        }
        admission = cache.CacheAdmission(3407,Path(context['checkpoint']['path']))
        assert admission.binding == context['cache']['cache_constructor_binding']
        members = {}
        for key, frame_record in admission.frames.items():
            if key[0] == sequence:
                for role in ('metadata','arrays'):
                    item = frame_record['manifest_entry'][role]; relative = Path(item['path'])
                    assert not relative.is_absolute() and '..' not in relative.parts
                    record = original.ref(admission.root/relative)
                    assert record['bytes'] == item['bytes'] and record['sha256'] == item['sha256']
                    members[record['path']] = record
        assert members
        import numpy as np
        original.write(out/'cache-environment-readback.json',dict(binding=admission.binding,
            raw_sequence_members=list(members.values()),raw_member_count=len(members),
            raw_member_bytes=sum(r['bytes'] for r in members.values()),
            all_sequence_cache_member_bytes_read_back=True, original_frame_per_read_SHA_checks_retained=True,
            python=sys.version,executable=sys.executable,numpy_version=np.__version__,
            numpy_config=np.__config__.show(mode='dicts'),original_constructor_inputs=context['cache']['constructor_read_files']))
        database,digest=Path(staged['database']['path']),staged['database']['sha256']
        values,stages={},{}
        numeric_started=original.now()
        for stage in original.ORDER:
            sw,sc,ss=time.monotonic(),time.process_time(),original.now()
            progress({'event':'scope_begin'})
            if stage=='runtime_raw_cache203_context':
                value=cache.verify_database(database,digest,admission,progress=progress)
            elif stage=='structure':
                value=modules[stage].audit_database(database,digest,progress)
            elif stage=='causal':
                value=modules[stage].verify_database(database,digest)
            else:
                value=modules[stage].verify_database(database,digest,progress)
            path=out/(stage+'.json');original.write(path,value);values[stage]=value
            stages[stage]=dict(started=ss,finished=original.now(),wall_seconds=time.monotonic()-sw,
                              CPU_seconds=time.process_time()-sc,report=original.ref(path))
            progress({'event':'scope_end','report':stages[stage]})
        validate(values,context)
        assert original.ref(database)==staged['database'] and 'torch' not in sys.modules
        for record in sources.values():assert original.ref(record['path'])==record
        original.write(out/'completion.json',dict(kind='teacher3407_remaining_sequence_five_scopes_execution_v1',
            started=started,numerical_started=numeric_started,finished=original.now(),
            wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,
            sequence_id=sequence,events=context['sequence']['expected_events'],
            original_observation_rows=context['expected_observations'],stages=stages,scope_order=list(original.ORDER),
            all_five_numeric_checks_passed=True,database=staged['database'],input_archive=context['archive'],
            original_source_task=context['sequence']['source_task'],sources=sources,
            entry=original.ref(__file__),original_IO_entry=original.ref(original.__file__),
            source_readback=original.ref(out/'source-readback.json'),cache_readback=original.ref(out/'cache-environment-readback.json'),
            attempt_start=original.ref(out/'attempt-start.json'),progress=original.ref(out/'progress.jsonl'),
            target_trajectory_factor_joined=False,six_scope_numeric_coverage_for_this_sequence=False,
            full46_teacher_admitted=False,priority_training_admitted=False,paper_readiness=False,
            final_collection_still_required=True,source_headers_rewritten=False,automatic_retry=False))
    except BaseException as error:
        traceback.print_exc()
        original.write(out/'failure.json',dict(started=started,failed=original.now(),sequence_id=sequence,
            stage=stage,error=type(error).__name__,message=str(error),traceback=traceback.format_exc(),
            wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,
            prior_scope_reports_preserved=True,automatic_retry=False,full46_teacher_admitted=False))
        raise
    finally:
        faulthandler.disable();native.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sequence',required=True)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    execute(args.sequence,args.output.absolute())
