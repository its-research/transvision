"""Unactivated0010 source7 stream; specific grant and successful numeric exit required."""
from pathlib import Path
import argparse
import base64
import datetime
import importlib.util
import json
import shlex
import subprocess
HERE = Path(__file__).absolute().parent.parent
PREP = HERE / '0010-original7-remote-stream-source-preparation-20261101.json'
PREP_SHA = '8563160ae7111d8cee91b89c68a9beb5cf8fd8275d0e2413482fa3b5e22a062f'
HELPER_SHA = '93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'
ATTEMPT = HERE / '0010-original7-remote-stream-SHA-first-once'
HOST = 'lbin@10.100.35.112'

def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]

def validate_grant(grant, files):
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == '0010_original7_Mac_to112_stream_SHA_once'
    assert grant['destination'] == HOST and grant['files'] == files and (len(files) == 7)
    assert type(grant['execution_count']) is int and grant['execution_count'] == 1
    assert grant['automatic_retry'] is False
    assert grant['source_data_transfer_authorized'] is True and grant['no_remote_payload_storage'] is True
    assert grant['remote_helper_SHA256'] == HELPER_SHA
    assert grant['condition_amendment'] == 'original_failed_six_checks_plus_completed_factor_repair'
    assert grant['original_container_expected_exit_code'] == 1
    assert grant['factor_repair_report_sha256'] == 'b55ed48cbc3e25aaeca17f6d8b9256737094097fa46e20f15376340fd8b21c5b'
    assert grant['requires_original0010_successful_exit'] is False
    assert grant['old_source7_once_slot_reused'] is True
    assert grant['six_oracles_reexecuted'] is False

def ssh(code, stream):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST, 'python3 -c ' + shlex.quote(code)], stdin=stream, capture_output=True, text=True)
CHECK = '\nimport sys,json,base64,hashlib,subprocess\nfrom pathlib import Path\np=json.load(sys.stdin)\nraw=base64.b64decode(p[\'prep_bytes\'],validate=True)\nassert hashlib.sha256(raw).hexdigest()==\'8563160ae7111d8cee91b89c68a9beb5cf8fd8275d0e2413482fa3b5e22a062f\'\nroot=Path(\'/home/lbin/rbf-original1337-retry0010-jumps-once-20261029\')\ncontract_raw=(root/\'sequence0010-payload-cache-retry-contract.json\').read_bytes()\nassert hashlib.sha256(contract_raw).hexdigest()==\'a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469\'\ncontract=json.loads(contract_raw)\nsource_pin=contract[\'metadata\'][\'current_source_readback\']\nregistered_raw=(root/source_pin[\'name\']).read_bytes()\nassert hashlib.sha256(registered_raw).hexdigest()==source_pin[\'sha256\']==\'655e905f80ff6f2d6c431f895637542d6f703c5c5d712d7f32095f3ba53b6c68\'\nregistered=json.loads(registered_raw);prepared=json.loads(raw)\nexpected={x[\'name\']:(x[\'bytes\'],x[\'sha256\']) for x in registered[\'members\']}\nactual={x[\'archive_member\']:(x[\'bytes\'],x[\'sha256\']) for x in prepared[\'original_files\']}\nassert actual==expected and len(actual)==len(prepared[\'original_files\'])==7\nassert sum(x[\'bytes\'] for x in prepared[\'original_files\'])==prepared[\'total_bytes\']==8027768999\nimport shutil\nmem={line.split(\':\')[0]:int(line.split()[1])*1024 for line in Path(\'/proc/meminfo\').read_text().splitlines()}\nresources={\'MemAvailable\':mem[\'MemAvailable\'],\'free_bytes\':shutil.disk_usage(root).free,\'new_resource_caps\':False}\nassert resources[\'MemAvailable\']>0 and resources[\'free_bytes\']>0\nhelper=base64.b64decode(p[\'helper_bytes\'],validate=True)\nassert hashlib.sha256(helper).hexdigest()==\'93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547\'\nold=p[\'original_inventory\'];cid=old[\'container_identity\'][\'Id\'];state=old[\'state\']\nx=json.loads(subprocess.check_output([\'docker\',\'inspect\',cid],text=True))[0]\nassert x[\'Id\']==cid and x[\'Image\']==\'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb\'\nassert x[\'Name\']==\'/rbf-original1337-retry0010-jumps-once-20261029-numeric\'\nassert \'/job/run_sequence0010_payload_cache_retry.py\' in x[\'Args\'] and x.get(\'RestartCount\',0)==0\nassert x[\'State\']==state\nassert state[\'Status\']==\'exited\' and state[\'Running\'] is False and state[\'ExitCode\']==1 and state[\'OOMKilled\'] is False\nassert old[\'contract_sha256\']==\'a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469\'\nassert old[\'stage_manifest_sha256\']==\'49f39b5609ffea3cf248987f5b4e39bb30b598789395c763a27a7f7b7a5893a1\'\n\ncondition_source=\'"""Read-only original failed0010 + completed factor repair source condition.\\n\\nThis proves the two actual attempts separately. It neither grants the amended\\nsource transfer nor changes the original failed terminal state into success.\\n"""\\nfrom pathlib import Path\\nimport hashlib,json,subprocess,importlib.util\\n\\nOLD=Path(\\\'/home/lbin/rbf-original1337-retry0010-jumps-once-20261029\\\')\\nREPAIR=Path(\\\'/home/lbin/rbf-original1337-0010-factor-origin-repair-once-20261101\\\')\\nIMAGE=\\\'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb\\\'\\nFAILED=\\\'6df35b02d4e69abc70eda246f400688ca1ab4e1a46490eb0455661fdef55bac1\\\'\\n\\ndef sha(path):\\n raw=path.read_bytes();return hashlib.sha256(raw).hexdigest()\\n\\ndef prove():\\n old=json.loads(subprocess.check_output([\\\'docker\\\',\\\'inspect\\\',FAILED],text=True))[0]\\n assert old[\\\'Id\\\']==FAILED and old[\\\'Image\\\']==IMAGE and old[\\\'RestartCount\\\']==0\\n assert old[\\\'State\\\'][\\\'Status\\\']==\\\'exited\\\' and old[\\\'State\\\'][\\\'ExitCode\\\']==1\\n assert old[\\\'State\\\'][\\\'OOMKilled\\\'] is False and old[\\\'State\\\'][\\\'Running\\\'] is False\\n assert old[\\\'State\\\'][\\\'StartedAt\\\']==\\\'2026-10-31T17:27:37.328963459Z\\\'\\n assert old[\\\'State\\\'][\\\'FinishedAt\\\']==\\\'2026-10-31T21:11:01.970633007Z\\\'\\n entry=REPAIR/\\\'factor_only.py\\\';assert sha(entry)==\\\'ed6fb3ab26a711e06d279b553a2ac99d97b3f313700caaa11049369608211135\\\'\\n spec=importlib.util.spec_from_file_location(\\\'unchanged0010_factor_repair_source_only\\\',entry)\\n source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)\\n accept=Path(\\\'/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace/source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py\\\')\\n six=source.six_report_postconditions(OLD,accept)\\n launch_path=REPAIR/\\\'launch.json\\\';assert sha(launch_path)==\\\'14226e4f9948b5657437ac5cf936d64ab8688f48be48e45a81d81fe3c787776c\\\'\\n launch=json.loads(launch_path.read_bytes());assert launch[\\\'actual_docker_launch_exit_code\\\']==0 and launch[\\\'original_failed_container\\\']==FAILED\\n fixed=json.loads(subprocess.check_output([\\\'docker\\\',\\\'inspect\\\',launch[\\\'container_ID\\\']],text=True))[0]\\n assert fixed[\\\'Id\\\']==launch[\\\'container_ID\\\'] and fixed[\\\'Image\\\']==IMAGE and fixed[\\\'RestartCount\\\']==0\\n assert fixed[\\\'State\\\'][\\\'Status\\\']==\\\'exited\\\' and fixed[\\\'State\\\'][\\\'ExitCode\\\']==0 and fixed[\\\'State\\\'][\\\'OOMKilled\\\'] is False\\n assert \\\'/repair/factor_only.py\\\' in fixed[\\\'Args\\\']\\n v=REPAIR/\\\'output/verification\\\'\\n pins={\\\'original-factors.json\\\':\\\'b55ed48cbc3e25aaeca17f6d8b9256737094097fa46e20f15376340fd8b21c5b\\\',\\\'terminal.json\\\':\\\'97560ed096b84d7b5724f7454322214ef6dff723cc393abff64fc42e21d75952\\\',\\\'six-report-reuse-postconditions.json\\\':\\\'a1f631bf5818857451f6c702a27f3b380fbd2935df3308cab06df793d6c842be\\\'}\\n for name,pin in pins.items():assert sha(v/name)==pin\\n report=json.loads((v/\\\'original-factors.json\\\').read_bytes());terminal=json.loads((v/\\\'terminal.json\\\').read_bytes())\\n assert report[\\\'sequence\\\']==\\\'0010\\\' and report[\\\'source_task\\\']==\\\'da292c8e4a084b689f8b1daedbc42cbd\\\'\\n assert report[\\\'original_database_SHA\\\']==\\\'1a42ed6988c9291678eabf8b190cc799327c0efe4e951c47f463554519dd1678\\\'\\n assert report[\\\'factor_report\\\'][\\\'rows\\\']==2003 and report[\\\'factor_report\\\'][\\\'atol\\\']==report[\\\'factor_report\\\'][\\\'rtol\\\']==1e-4\\n assert report[\\\'original_ATOL_RTOL\\\']==[1e-4,1e-4]\\n assert terminal[\\\'status\\\']==\\\'completed\\\' and terminal[\\\'factor_rows\\\']==2003\\n assert terminal[\\\'original_container_still_failed\\\'] is True and terminal[\\\'six_oracles_reexecuted\\\'] is False\\n assert terminal[\\\'original_seven_source_SHA_join_still_required\\\'] is True and terminal[\\\'full_sequence_qualified\\\'] is False\\n return dict(original_failed_container=FAILED,original_exit_code=1,repair_container=fixed[\\\'Id\\\'],repair_exit_code=0,unchanged_six_report_postconditions=six,original_factor_repair_source_and_reports_SHA=pins,factor_rows=2003,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],original_seven_source_transfer_requires_specific_amended_condition_reply=True,source_transfer_started=False,source_seven_SHA_passed=False,full_sequence_qualified=False,new_oracle_model_or_numeric_execution=False)\\n\'\nassert hashlib.sha256(condition_source.encode()).hexdigest()==\'ca4d66d71f92700f2581dc398fa3ff6be7666dc661864d4b5b5dacec5fa3bc00\'\nns={\'__name__\':\'read_only_composite_source_condition\'}\nexec(compile(condition_source,\'composite_condition.py\',\'exec\'),ns)\ncondition=ns[\'prove\']()\nassert not subprocess.check_output([\'docker\',\'ps\',\'-q\'],text=True).split(),\'Hold until active112 containers finish\'\nprint(json.dumps({\'state\':state,\'CID\':cid,\'original_attempt_still_failed\':True,\'six_plus_factor_repair_condition\':condition,\'source_preparation_SHA_passed\':True,\'helper_SHA_passed\':True,\'fresh_resources\':resources}))\n'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--authorization', type=Path, required=True)
    ap.add_argument('--terminal-readback', type=Path, required=True)
    args = ap.parse_args()
    prior = json.loads((HERE / '0016-original7-remote-stream-SHA-first-once/complete-original7-remote-stream-SHA.json').read_bytes())
    assert prior['all7_full_source_SHA_passed_on112'] is True
    assert not (HERE / '0016-original7-remote-stream-SHA-first-once/failure.json').exists()
    prep_raw = PREP.read_bytes()
    prep = json.loads(prep_raw)
    files = prep['original_files']
    assert prep['sequence'] == '0010' and prep['seed'] == 1337 and (len(files) == 7)
    grant_raw = args.authorization.read_bytes()
    validate_grant(json.loads(grant_raw), files)
    readback = args.terminal_readback.absolute()
    assert readback.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not (readback / 'collection-failure.json').exists()
    proof = json.loads((readback / 'terminal-outputs-complete-source-seven-pending.json').read_bytes())
    assert proof['sequence'] == '0010' and proof['all_saved_small_outputs_remote_SHA_passed'] is True
    assert proof['all_manifest_members_and_original_gzip_remote_SHA_passed'] is True
    saved = json.loads((readback / 'saved-small-files-remote-SHA.json').read_bytes())
    assert saved['saved_small_files_streamed_back_to112_SHA_passed'] is True
    inventory = json.loads((readback / 'remote-inventory-and-payload.json').read_bytes())
    before = {}
    for item in files:
        path = Path(item['path'])
        assert path.is_relative_to('/Volumes/Data/test/recover-before-fuse')
        assert not any((p.is_symlink() for p in (path, *path.parents)))
        assert path.is_file() and path.stat().st_size == item['bytes']
        before[str(path)] = identity(path)
    helper_raw = (HERE / 'remote_stdin_sha_readonly.py').read_bytes()
    spec = importlib.util.spec_from_file_location('transport_only0010', HERE / 'collect0010_parser_outputs_via112_once.py')
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    checked = bridge.call(CHECK, dict(prep_bytes=base64.b64encode(prep_raw).decode(), helper_bytes=base64.b64encode(helper_raw).decode(), original_inventory=inventory))
    ATTEMPT.mkdir(exist_ok=False)

    def save(name, value):
        with (ATTEMPT / name).open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
    save('actual-start.json', dict(at=datetime.datetime.now().astimezone().isoformat(), source_identities=before, source_files=files, terminal_readback=str(readback), source_condition_and_failed_plus_repair_evidence=checked, Mac_numeric_or_SHA_work=False))
    (ATTEMPT / 'authorization.json').write_bytes(grant_raw)
    try:
        records = []
        for index, item in enumerate(files):
            path = Path(item['path'])
            assert identity(path) == before[str(path)]
            argv = ['remote_stdin_sha_readonly.py', '--expected-bytes', str(item['bytes']), '--expected-sha256', item['sha256']]
            code = 'import hashlib,sys; s=' + repr(helper_raw.decode()) + '; assert hashlib.sha256(s.encode()).hexdigest()==' + repr(HELPER_SHA) + '; sys.argv=' + repr(argv) + '; exec(compile(s,sys.argv[0],"exec"))'
            with path.open('rb') as source:
                result = ssh(code, source)
            save('stream-' + str(index) + '-exit.json', dict(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr))
            assert result.returncode == 0, 'Retain failure; never retry automatically'
            value = json.loads(result.stdout)
            assert value['bytes'] == item['bytes'] and value['sha256'] == item['sha256']
            assert value['exact_EOF'] is True and value['source_payload_stored'] is False
            assert value['model_or_oracle_executed'] is False
            assert identity(path) == before[str(path)]
            records.append(dict(source=item, remote_readback=value))
        for path, old in before.items():
            assert identity(Path(path)) == old
        save('complete-original7-remote-stream-SHA.json', dict(records=records, all7_full_source_SHA_passed_on112=True, Mac_source_SHA_computation=False, remote_payload_stored=False, source_deleted=False, final_source_target_factor_join_still_required=True, full46_accepted=False, automatic_retry=False))
    except BaseException as exc:
        save('failure.json', dict(error=str(exc), automatic_retry=False))
        raise
if __name__ == '__main__':
    main()
