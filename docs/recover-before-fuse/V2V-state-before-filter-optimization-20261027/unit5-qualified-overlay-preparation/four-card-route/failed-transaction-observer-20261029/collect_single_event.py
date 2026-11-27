"""Collect one diagnostic terminal, verify every registered byte; never rerun it."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.parse import urlsplit
from single_event_common import record, relative_file, require, sha, verify, verify_trace


def inspect(root, contract, original_database):
    layout = json.loads((root/'artifact-layout.json').read_bytes())
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    require(actual == set(layout['archived']) | {'artifact-layout.json'}, 'archive file inventory differs')
    for name,pin in layout['archived'].items():
        verify(relative_file(root,name),pin)
    require(set(layout['identical_original_references']) <= {'diagnostic-copy.sqlite'}, 'unexpected excluded result')
    for name,pin in layout['identical_original_references'].items():
        require({k:pin[k] for k in ('bytes','sha256')} == contract['original_database']
            and pin['source_task'] == contract['source_task']
            and pin['source_artifact'] == contract['failed_archive']['artifact']
            and pin['source_member'] == contract['failed_archive']['member'], 'original DB reference differs')
        verify(original_database, contract['original_database'])
    terminal_path = root/'output/terminal.json'
    result = dict(all_archived_files_full_SHA_readback=True,
                  complete_diagnostic=False, independent_numeric_accepted=False, full81_accepted=False)
    if not terminal_path.is_file():
        result['diagnostic_outcome'] = 'entry_failed_before_runner_terminal'
        return result
    terminal = json.loads(terminal_path.read_bytes())
    require(terminal['contract_sha256'] == contract['_verified_contract_sha256'], 'terminal contract differs')
    files_path = root/'output/files.json'
    require(files_path.is_file(), 'runner file inventory absent')
    files = json.loads(files_path.read_bytes())
    for name,pin in files.items():
        if name in layout['identical_original_references']:
            require(pin == contract['original_database'], 'excluded DB metadata differs')
        else:
            require(layout['archived'].get('output/'+name) == pin, 'runner file SHA differs')
    output_inventory={k.removeprefix('output/') for k in layout['archived'] if k.startswith('output/')}
    require(output_inventory == (set(files)-set(layout['identical_original_references'])) | {'files.json'},
            'runner output inventory differs')
    result['diagnostic_outcome'] = terminal['status']
    result['terminal'] = terminal
    if terminal['status'] != 'expected_capacity_exception_observed':
        return result
    require(terminal['original_source_and_database_unchanged'] is True and
            terminal['event_calls'] == 1 and terminal['event_ordinal'] == 272 and
            terminal['post_transaction_head'] == contract['original_database_head'] and
            terminal['original_budget_unchanged'] is True and terminal['independent_numeric_accepted'] is False,
            'diagnostic scope or preservation differs')
    rows = [json.loads(line) for line in (root/'output/capacity-trace.jsonl').read_bytes().splitlines()]
    measurement = verify_trace(rows,contract['event']['event_id'])
    require(measurement == terminal['observed_capacity'], 'capacity trace summary differs')
    require(measurement['measured_prefix_overflow'] or measurement['measured_frontier_overflow'],
            'no measured capacity overflow')
    result.update(complete_diagnostic=True, measured_capacity=measurement,
                  diagnostic_scope='one failed original transaction; not a fixed or accepted sequence')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('task-id','contract','contract-sha256','original-database','output'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    require(sha(args.contract)==args.contract_sha256,'contract differs')
    contract=json.loads(Path(args.contract).read_bytes());contract['_verified_contract_sha256']=args.contract_sha256
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task=Task.get_task(task_id=args.task_id);task.reload()
    require(str(task.status) in ('completed','failed','stopped'), 'task has not terminated')
    artifact=task.artifacts.get('single-transaction-diagnostic')
    require(artifact is not None, 'diagnostic artifact not registered')
    u=urlsplit(artifact.url)
    require(u.scheme=='http' and u.hostname=='10.100.34.118' and u.port==8081,'artifact destination differs')
    out=Path(args.output).absolute()
    require(not out.exists() and not any(p.is_symlink() for p in (out,*out.parents)), 'new external collection directory required')
    require(str(out).startswith('/Volumes/Data/test/recover-before-fuse/'),'collection must use external disk')
    out.mkdir(parents=True)
    archive=out/'registered-diagnostic.tar.gz';h=hashlib.sha256();size=0
    with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                      stream=True,allow_redirects=False,timeout=(15,120)) as response:
        response.raise_for_status();response.raw.decode_content=False
        with archive.open('xb') as stream:
            for block in iter(lambda:response.raw.read(1048576),b''):
                size+=len(block);h.update(block);stream.write(block)
    require(size==artifact.size and h.hexdigest()==artifact.hash,'registered full artifact SHA differs')
    root=out/'unpacked';root.mkdir();seen=set()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            require(member.isfile() and member.name not in seen,'unsafe or duplicate archive member')
            seen.add(member.name);target=relative_file(root,member.name);target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream:
                __import__('shutil').copyfileobj(tar.extractfile(member),stream,1048576)
            require(target.stat().st_size==member.size,'truncated archive member')
    result=inspect(root,contract,args.original_database)
    result.update(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,platform_status=str(task.status),
                  registered_archive=dict(bytes=size,sha256=h.hexdigest(),url=artifact.url),
                  original_failed_task_modified=False,automatic_retry=False)
    with (out/'single-transaction-complete-readback.json').open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
