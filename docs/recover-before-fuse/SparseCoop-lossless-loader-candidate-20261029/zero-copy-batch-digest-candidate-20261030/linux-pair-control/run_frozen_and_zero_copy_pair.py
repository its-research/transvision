"""Original Linux64-batch pipeline, independently paired original/candidate fingerprints.

No models, optimizer or192worker claim. Requires a separately approved Linux run.
"""
from pathlib import Path
import hashlib,importlib.util,json,sys,time,datetime,traceback
P=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def paired_digest(old,new,stats):
    def call(value):
        start=old.rng_digest()
        a=old.fingerprint(value);b=new.fingerprint(value)
        if a!=b:raise ValueError('original/candidate complete recursive fingerprint differs')
        if old.rng_digest()!=start:raise ValueError('paired fingerprint consumed RNG')
        encoded=lambda x:json.dumps(x,separators=(',',':'),ensure_ascii=True).encode()
        da=hashlib.sha256(encoded(a)).hexdigest();db=hashlib.sha256(encoded(b)).hexdigest()
        if da!=db:raise ValueError('full fingerprint digest differs')
        stats['calls']+=1
        if isinstance(value,dict) and 'img' in value:stats['complete_batch_calls']+=1
        return db
    return call

def main():
    if sys.flags.optimize:raise RuntimeError('enabled assertions required')
    pins=json.loads((P/'pair-source-pins.json').read_bytes())
    for name,pin in pins.items():
        path=P/name
        if path.stat().st_size!=pin['bytes'] or sha(path)!=pin['sha256']:
            raise ValueError('paired source identity differs: '+name)
    assert pins['frozen_original_boundary.py']['sha256']=='365c31f2f514505f466f9f888ac28039f3f2f39404cb9ad4e953f6c8db23d953'
    old=load('independent_original_pipeline_digest',P/'frozen_original_boundary.py')
    new=load('zero_copy_original_pipeline_control',P/'compare_frozen_pipeline_boundary.py')
    original_digest=new.digest
    stats=dict(calls=0,complete_batch_calls=0)
    new.digest=paired_digest(old,new,stats)
    assert sys.argv.count('--output')==1
    output=Path(sys.argv[sys.argv.index('--output')+1]).absolute()
    code=None;failure=None
    try:
        try:new.main()
        except SystemExit as e:code=e.code
        if code!=0:raise RuntimeError('original full Linux pipeline control failed')
        result=json.loads((output/'boundary-result.json').read_bytes())
        assert result['passed'] and result['batches']==64 and result['samples']==384
        assert stats==dict(calls=256,complete_batch_calls=192)
        assert not result['model_step_run'] and not result['original_192_worker_concurrency_tested']
        for name,pin in pins.items():assert sha(P/name)==pin['sha256']
        (output/'original-vs-zero-copy-pair.json').write_text(json.dumps(dict(
            at=datetime.datetime.now().astimezone().isoformat(),passed=True,
            full_original_pipeline_batches=64,samples=384,fingerprint_comparisons=stats,
            source_pins=pins,all_recursive_fingerprints_and_RNG_equal=True,
            old_digest_source_independently_retained=True,model_step_run=False,
            original192worker_memory_qualified=False,OOM_fixed=False,
            full_training_admitted=False),indent=2)+'\n')
    except BaseException as e:
        failure=dict(error=repr(e),traceback=traceback.format_exc(),comparisons=stats)
        if output.is_dir():(output/'pair-failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        raise
    finally:new.digest=original_digest

if __name__=='__main__':main()
