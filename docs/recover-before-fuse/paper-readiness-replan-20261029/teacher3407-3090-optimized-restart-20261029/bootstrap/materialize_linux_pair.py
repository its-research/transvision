"""Prepare portable Linux qualification sources; never execute an oracle."""
from pathlib import Path
import ast
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
P = HERE.parent.parent
SOURCE = P/'teacher3407-jumps-once-full0087-control/report-contract-repair'
EXPECTED = '81e6420286945664bba9f841147c6fa96de86f12445455c0354097145d0bedae'
CHECKER = '46e0c6cf383e6d9fad9eb0727569cf8c8bd28e39a46ef89ae45c5ea019fb78ce'
ENTRY = HERE.parent/'entry'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def source_node(text, node):
    first=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
    return '\n'.join(text.splitlines()[first-1:node.end_lineno])+'\n'

def materialize():
    original = (SOURCE/'compare_once.py').read_text()
    checker = (SOURCE/'independent_readback.py').read_text()
    assert sha(SOURCE/'compare_once.py') == EXPECTED
    assert sha(SOURCE/'independent_readback.py') == CHECKER
    trees = ast.parse(original)
    keep = ['now','sha','save','emit','sources','load','Counters','observed_functions','run_arm','collect']
    nodes = {n.name:n for n in trees.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    imports = '\n'.join(ast.unparse(n) for n in trees.body if isinstance(n,(ast.Import,ast.ImportFrom)))+'\n'
    start = original.index('ARCHIVE_SHA = ')
    end = original.index('\n\n\ndef now():')
    pins = original[start:end]
    pins = pins.replace("PINS = {", "def configured_pins():\n    return {")
    config = '''
HERE = Path(__file__).resolve().parent
BASE = SOURCE = READER = JUMPS = CONTROLS = REFERENCE = ARCHIVE = READBACK = None
PINS = None

def configure(path, expected):
    global BASE,SOURCE,READER,JUMPS,CONTROLS,REFERENCE,ARCHIVE,READBACK,PINS
    assert sha(path) == expected and not sys.flags.optimize and sys.platform == 'linux'
    value = json.loads(path.read_bytes())
    assert set(value) == {'kind','root','runtime','archive','admission','admission_sha256'}
    assert value['kind'] == 'teacher3407_linux_full0087_pair_configuration_v1'
    BASE=Path(value['root']);runtime=Path(value['runtime']);ARCHIVE=Path(value['archive'])
    assert BASE.is_absolute() and BASE.is_relative_to('/clearml_agent_cache')
    for p in [BASE,runtime,ARCHIVE,HERE]:
        assert not any(x.is_symlink() for x in [p,*p.parents])
    assert runtime.is_relative_to(BASE) and ARCHIVE.is_relative_to(BASE) and HERE.is_relative_to(BASE)
    admission=Path(value['admission']);assert sha(admission)==value['admission_sha256']
    gate=json.loads(admission.read_bytes());assert gate['resource_admission_passed'] and gate['CUDA_disabled']
    assert gate['purpose']=='independent_teacher_numeric'
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:assert os.environ[k]=='1'
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
    import numpy
    assert numpy.__version__=='1.26.4'
    SOURCE=runtime/'independent-storage-v2';READER=SOURCE/'compact_teacher_live_reader.py'
    JUMPS=HERE/'jumps_once.py';CONTROLS=HERE/'jumps_synthetic_controls.json'
    REFERENCE=HERE/'original0087-reference.json';READBACK=HERE/'original0087-byte-readback.json'
    PINS=configured_pins()

def prepare(out):
    assert out.is_absolute() and out.is_relative_to(BASE) and not out.exists()
    assert not any(p.is_symlink() for p in [out,*out.parents])
    sources()
    import psutil
    assert psutil.virtual_memory().available >= 2*1024**3
    assert shutil.disk_usage(out.parent).free >= 2*1024**3
    assert sha(ARCHIVE)==ARCHIVE_SHA and ARCHIVE.stat().st_size==38252385
    prior=json.loads(READBACK.read_bytes())
    assert prior['archive_sha256']==ARCHIVE_SHA and prior['all_members_verified']
    out.mkdir()
    save(out/'attempt.json',dict(at=now(),PID=os.getpid(),entry_SHA=sha(__file__),
        scope='approved once Linux full0087 report-contract-repair paired qualification',
        source_publication=False,remote_execution=True,no_automatic_retry=True,
        no_teacher_or_production_changes=True,semantic_ATOL_RTOL=[1e-8,1e-8],
        disk_free_bytes=shutil.disk_usage(out).free,formal_same_resource_benchmark=False,
        expected_events=20,expected_labels_per_phase=17307))
    members={}
    with tarfile.open(ARCHIVE,'r:gz') as tar:
        for member in tar.getmembers():
            if member.isdir():continue
            assert member.isfile() and member.name in prior['members']
            h,size=hashlib.sha256(),0
            dest=(out/'original0087.sqlite').open('xb') if member.name=='rank-3/0087/sequence-0.sqlite' else None
            try:
                with tar.extractfile(member) as f:
                    for block in iter(lambda:f.read(4*1024**2),b''):
                        h.update(block);size+=len(block)
                        if dest:dest.write(block)
            finally:
                if dest:dest.close()
            assert dict(bytes=size,sha256=h.hexdigest())==prior['members'][member.name]
            assert member.name not in members
            members[member.name]=dict(bytes=size,sha256=h.hexdigest())
    assert set(members)==set(prior['members']) and len(members)==7
    assert sha(out/'original0087.sqlite')==DB_SHA
    save(out/'source-preflight.json',dict(at=now(),archive=str(ARCHIVE),archive_SHA=ARCHIVE_SHA,
        all_seven_original_members_SHA_readback=True,members=members,
        frozen_sources={str(p):s for p,s in PINS.items()},original_database_SHA=DB_SHA))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--config-sha256',required=True)
    p.add_argument('--arm',choices=['baseline','candidate']);a=p.parse_args();out=a.output
    configure(a.config,a.config_sha256)
    try:
        if a.arm:run_arm(out,a.arm)
        else:
            prepare(out)
            for arm in ['baseline','candidate']:
                subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(out),
                    '--config',str(a.config),'--config-sha256',a.config_sha256,'--arm',arm],check=True)
            collect(out)
            emit(complete=True,report=str(out/'complete-paired-control.json'),sha256=sha(out/'complete-paired-control.json'))
    except BaseException as error:
        if out.is_dir():
            path=out/((a.arm+'-' if a.arm else '')+'failure.json')
            if not path.exists():save(path,dict(at=now(),error=repr(error),traceback=traceback.format_exc(),
                automatic_retry=False,original_and_failed_data_preserved=True))
        raise

if __name__=='__main__':main()
'''
    generated = '"""Portable Linux paired control; mathematical loop copied unchanged from approved local source."""\n'+imports
    generated += '\n'.join(source_node(original,nodes[k]) for k in keep)+'\n'+pins+'\n'+config
    out=ENTRY/'linux_full0087_pair.py';out.write_text(generated)
    new_nodes={n.name:n for n in ast.parse(generated).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    for name in keep:
        assert ast.dump(nodes[name],include_attributes=False)==ast.dump(new_nodes[name],include_attributes=False)
    compile(generated,str(out),'exec')
    # Retain the independent readback loop; only the platform/path/source entry binding changes.
    checker=checker.replace("BASE=Path('/Volumes/Data/test/recover-before-fuse')", "BASE=Path('/clearml_agent_cache')")
    checker=checker.replace("ENTRY_SHA='"+EXPECTED+"'", "ENTRY_SHA='"+sha(out)+"'")
    checker=checker.replace("REFERENCE=BASE/'teacher3407-full0087-reference-complete-observation-20261028T0935/readback/output/independent-targets.json'", "REFERENCE=Path(__file__).resolve().with_name('original0087-reference.json')")
    checker=checker.replace("with_name('compare_once.py')", "with_name('linux_full0087_pair.py')")
    checker=checker.replace("approved once local full0087 report-contract-repair paired qualification", "approved once Linux full0087 report-contract-repair paired qualification")
    checker=checker.replace("assert not attempt['source_publication'] and not attempt['remote_execution']", "assert not attempt['source_publication'] and attempt['remote_execution']")
    checker=checker.replace("Linux_or_current_large_sequence_qualification=False", "Linux_or_current_large_sequence_qualification=False, complete_Linux_0087_pair_verified=True")
    checker_out=ENTRY/'linux_full0087_readback.py';checker_out.write_text(checker);compile(checker,str(checker_out),'exec')
    copies={
      SOURCE/'summary_contract.py':'summary_contract.py',
      P/'prefix-jumps-once-candidate/synthetic-controls.json':'jumps_synthetic_controls.json',
      Path('/Volumes/Data/test/recover-before-fuse/teacher3407-full0087-reference-complete-observation-20261028T0935/readback/output/independent-targets.json'):'original0087-reference.json',
      Path('/Volumes/Data/test/recover-before-fuse/teacher3407-hotpath-gpu4-7-20261023/report-name-fix/reuse-report-fix/sealed-sequence-readback/sequence0087/full-sequence-byte-readback.json'):'original0087-byte-readback.json'}
    for source,name in copies.items():
        dest=ENTRY/name
        assert not dest.exists() or dest.read_bytes()==source.read_bytes()
        dest.write_bytes(source.read_bytes())
    pins={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in [out,checker_out]+[ENTRY/n for n in copies.values()]}
    proof=dict(kind='portable_Linux_full0087_pair_preparation_v1',original_entry_sha256=EXPECTED,
        original_collector_sha256=CHECKER,unchanged_AST_functions=keep,files=pins,
        numeric_executed=False,live_tasks_modified=False,scope=dict(events=20,labels=17307,semantic_ATOL_RTOL=[1e-8,1e-8]))
    (HERE/'portable-pair-materialization.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))

if __name__=='__main__':materialize()
