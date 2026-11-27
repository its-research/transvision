"""Build portable, source-bound charge-replay inputs for resumed units."""
import ast
import json
from pathlib import Path
from verify_current_ci_prefixes import (
    EVENT_14, EVENT_41, EVENT_53, MIDDLE_77, FINAL_PROOF, FROZEN, PLAN, PREVIOUS, ROOT, SLOT_A, SLOT_B, Registry, checked_members,
    input_files, digest, encoded, literal, pinned,
)
from verify_resumed_runtime_sources import CACHED, load_runtime, resume_entry, validate_runner
from replay_activation_charges import selected_handles

MEMBER = 'transvision/models/event_track_v2x/persistent_forest.py'


def stage(directory, name, raw):
    path = directory/name
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Existing replay input differs: {name}')
    else:
        with path.open('xb') as target:
            target.write(raw)


def historical_inputs(registry, output, plans, original_source):
    route_pin = '5c5e484f3b494db7197bc7d5fb1cabb843d98dc6ad4b98c7b4ab7fa27b887fab'
    routes = pinned(ROOT/'historical-resumed-ci-routes.json',route_pin)
    baseline = pinned(FROZEN/'actual-runtime-manifest.json',PREVIOUS)['sources']
    files, _, _ = load_runtime(registry,35,baseline)
    cached_source = files['candidate/runtime-overlay/'+MEMBER]
    cached_sha = routes['changed_sources'][MEMBER]['after']['sha256']
    original_sha = baseline[MEMBER]['sha256']
    for source,sha in [(original_source,original_sha),(cached_source,cached_sha)]:
        selected_handles(source,sha)
        stage(output,sha+'.py',source)
    for row in routes['units']:
        unit = row['unit']
        case, = [p for p in plans if p['unit'] == unit]
        cold,bridge,resume = row['original'],row['checkpoint'],row['resume']
        assert [case['seed'],case['sequence_id'],case['delay_us']] == row['case']
        assert cold['runtime_sha256'] == PREVIOUS and bridge['runtime_sha256'] == resume['runtime_sha256'] == CACHED
        ordinal = bridge['event']
        assert cold['events'] == ordinal and resume['first_event'] == ordinal+1
        assert resume['last_event']+1 == case['events'] == resume['terminal']['events']
        assert resume['terminal']['factor_rows'] == case['expected_original_factor_rows']
        task = registry.task(resume['task'])
        runner,proof,_,_ = resume_entry(task,unit,registry)
        assert proof['task_id'] == bridge['task'] and digest(runner) == resume['runner_sha256']
        assert "copy = args.output / 'diagnostic-copy.sqlite'" in validate_runner(runner)
        loader = task['script']['diff']
        if unit == 35:
            loader = literal(ast.parse(loader),'SLOT_WORKERS')[unit]
        assert "tar.add(output, arcname='output')" in ast.unparse(ast.parse(loader))
        archive = resume['archive']
        actual, = [a for a in task['execution']['artifacts'] if a['key'] == archive['key']]
        assert (actual['hash'],actual['content_size']) == (archive['sha256'],archive['bytes'])
        intervals = []
        for first,last,cached,ref in [(0,ordinal-1,False,cold['task']),
                (ordinal,ordinal,True,bridge['task']),(ordinal+1,resume['last_event'],True,task['id'])]:
            sha = cached_sha if cached else original_sha
            intervals.append(dict(first=first,last=last,forest_path=sha+'.py',forest_sha256=sha,
                                  config_from_archive=True,cached=cached,source_task=ref))
        db = dict(resume['historical_database'],member='output/diagnostic-copy.sqlite')
        doc = dict(case={k:case[k] for k in ('unit','sequence_id','events','expected_original_factor_rows')},
                   intervals=intervals,database_sha256=db['sha256'],database=db,archive=archive,
                   historical_route_sha256=route_pin)
        raw = encoded(doc)
        stage(output,f'unit{unit}.json',raw)
        print(unit,case['events'],digest(raw))


def main():
    r = Registry()
    final = pinned(ROOT/'current-ten-ci-resume-readback.json',FINAL_PROOF)
    original = pinned(FROZEN/'actual-runtime-manifest.json',PREVIOUS)['sources']
    prefix_bytes = (ROOT/'current-ten-ci-prefix-readback.json').read_bytes()
    prefixes = json.loads(prefix_bytes)
    assert prefixes['final_resume_readback_sha256'] == FINAL_PROOF
    slots = {job:literal(ast.parse(r.task(job)['script']['diff']),'SLOTS') for job in (SLOT_A,SLOT_B)}
    plans = pinned(ROOT/'validation-plan.json',PLAN)['units']
    original_source = (FROZEN/'runtime'/MEMBER).read_bytes()
    assert digest(original_source) == original[MEMBER]['sha256']
    output = ROOT/'resumed-activation-inputs'
    output.mkdir(exist_ok=True)
    historical_inputs(r,output,plans,original_source)
    for unit in (77,53,14,41,5,23,32,50,59,68):
        case, = [x for x in plans if x['unit'] == unit]
        prefix, = [x for x in prefixes['units'] if x['unit'] == unit]
        resume, = [x for x in final['units'] if x['unit'] == unit]
        bridge = prefix['bridge']
        job = bridge['task']
        assert prefix['cold']['runtime_manifest']['sha256'] == PREVIOUS
        assert bridge['first'] == prefix['cold']['events'] and bridge['last']+1 == resume['journal']['first']
        event = bridge['first']
        if job in slots:
            slot = slots[job][unit]
            assert slot['event'] == event
            if unit != 77:
                assert bridge['output_database'] == prefix['checkpoint_history_readback']['checkpoint']
        if job == SLOT_B:
            assert bridge['output_database'] == resume['production']['checkpoint']
        intervals = []
        def bind(first,last,source,cached,receipt):
            expected = digest(source)
            selected_handles(source,expected)
            name = expected+'.py'
            stage(output,name,source)
            intervals.append(dict(first=first,last=last,forest_path=name,forest_sha256=expected,
                                  config_from_archive=True,cached=cached,source_receipt=receipt))
        bind(*prefix['cold']['ordinals'],original_source,False,prefix['cold']['runtime_manifest'])
        cached_pin = pinned(ROOT/'historical-resumed-ci-routes.json',
            '5c5e484f3b494db7197bc7d5fb1cabb843d98dc6ad4b98c7b4ab7fa27b887fab')['changed_sources'][MEMBER]['after']
        if job == SLOT_B:
            checkpoint_ref = slot['package']
            locations = [('candidate/runtime-overlay/','candidate/runtime-overlay-manifest.json')]*2
        elif job == SLOT_A:
            artifact, = [a for a in r.task(slot['source_task'])['execution']['artifacts']
                         if a['hash'] == slot['sha256'] and a['content_size'] == slot['bytes']]
            checkpoint_ref = dict(key=artifact['key'],task=slot['source_task'],bytes=slot['bytes'],sha256=slot['sha256'])
            locations = [(f'candidate{unit}/runtime/',f'candidate{unit}/runtime-manifest.json'),
                         ('candidate/runtime/','candidate/runtime-overlay-manifest.json')]
        elif job == EVENT_14:
            assert unit == 14 and event == 272
            checkpoint_ref = bridge['input_package']
            contract = json.loads(input_files(r,checkpoint_ref)['single-event-contract.json'])
            assert contract['actual_runtime_manifest']['sha256'] == PREVIOUS
            assert contract['runtime_sources'][MEMBER] == original[MEMBER]
            assert contract['accounting_policy'] == 'materialized_prefix_records_v1'
            bind(event,event,original_source,False,checkpoint_ref)
            locations = [('candidate/runtime/','candidate/runtime-manifest.json')]
        elif job == EVENT_53:
            assert unit == 53 and event == 68
            slot = literal(ast.parse(r.task(job)['script']['diff']),'SLOTS')[unit]
            assert slot['base'] == resume['production']['shared_source_package'] and resume['runtime_manifest_sha256'] == CACHED
            assert slot['package'] == bridge['staged_input']
            files, _, _ = load_runtime(r,35,original)
            src = files['candidate/runtime-overlay/'+MEMBER]
            assert digest(src) == cached_pin['sha256']
            bind(event,event,src,True,dict(package=slot['package'],runtime=slot['base']))
            bind(resume['journal']['first'],resume['journal']['last'],src,True,
                 dict(package=resume['package'],runtime=slot['base']))
            locations = []
        else:
            assert job == EVENT_41 and unit == 41 and event == 275
            slot = literal(ast.parse(r.task(job)['script']['diff']),'SLOTS')[unit]
            checkpoint_ref = bridge['resume_package']
            assert (slot['source_task'],slot['sha256'],slot['bytes']) == tuple(checkpoint_ref[k] for k in ('task','sha256','bytes'))
            locations = [('candidate41/runtime/','candidate41/runtime-manifest.json')]*2
        packages = [] if job in (EVENT_14,EVENT_53) else [(checkpoint_ref,event,event)]
        if unit == 77:
            extra = bridge['additional_events']
            assert extra['task'] == MIDDLE_77 and (extra['first'],extra['last']) == (event+1,bridge['last'])
            program = ast.parse(r.task(MIDDLE_77)['script']['diff'])
            middle = literal(program,'PRODUCTION_SOURCES')[unit]
            continuation = literal(program,'CONTINUATIONS')[unit]
            assert continuation['database'] == {k:bridge['output_database'][k] for k in ('bytes','sha256')}
            assert middle['runner_sha256'] == continuation['runner_sha256']
            ref = dict(task=MIDDLE_77,key=middle['name'],bytes=middle['bytes'],sha256=middle['sha256'])
            packages.append((ref,extra['first'],extra['last']))
            locations.insert(1,('candidate/runtime/','candidate/runtime-overlay-manifest.json'))
            locations[-1] = ('candidate/runtime/','candidate/runtime-manifest.json')
        if job != EVENT_53:
            packages.append((resume['package'],resume['journal']['first'],resume['journal']['last']))
        if job in (EVENT_14,EVENT_41):
            actual = resume['production']['production_runtime_receipt']
            body,receipt = r.receipt(actual['task'],actual['key'])
            assert actual == receipt and json.loads(body)['sources'][MEMBER] == original[MEMBER]
        for (ref,first,last),(runtime,manifest) in zip(packages,locations,strict=True):
            _,files,source_manifest = checked_members(r,ref['task'],ref['key'],runtime,manifest,declaration=ref)
            cached = job == SLOT_B
            assert source_manifest[MEMBER] == (cached_pin if cached else original[MEMBER])
            bind(first,last,files[runtime+MEMBER],cached,ref)
        assert [i for x in intervals for i in range(x['first'],x['last']+1)] == list(range(case['events']))
        doc = dict(case={k:case[k] for k in ('unit','sequence_id','events','expected_original_factor_rows')},
                   intervals=intervals,database_sha256=resume['database']['sha256'],database=resume['database'],
                   archive=resume['archive'],prefix_readback_sha256=digest(prefix_bytes),final_readback_sha256=FINAL_PROOF)
        raw = encoded(doc)
        stage(output,f'unit{unit}.json',raw)
        print(unit,case['events'],digest(raw))


if __name__ == '__main__':
    main()
