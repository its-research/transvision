"""Build a distinct attempt around the original unit 77 numerical entry on 216."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path('/run/media/lbin/data/recover-before-fuse/V2V-unit77')
OLD=ROOT/'unit77-bounded-formal-entry-once/unit77_bounded_production_216.py'
BASE_SHA='1895d1a9cd61dbf6e694ac0b78ee5e7dab7b99f4864b1aae577f1a486f943424'


def build():
    directory=Path(__file__).resolve().parent
    original=OLD.read_bytes()
    assert hashlib.sha256(original).hexdigest()==BASE_SHA and sys.platform=='linux'
    text=original.decode()
    hook=directory/'sitecustomize.py'
    with hook.open('x') as f:
        f.write("import os\nif os.environ.get('RBF_STEP_ATTEMPT'):\n    try:\n        from unit77_steps import install\n        install()\n    except BaseException:\n        import traceback\n        traceback.print_exc()\n        os._exit(79)\n")
    logger_pin=hashlib.sha256((directory/'unit77_steps.py').read_bytes()).hexdigest()
    hook_pin=hashlib.sha256(hook.read_bytes()).hexdigest()
    def replace(old,new):
        nonlocal text
        if text.count(old)!=1:
            raise ValueError('Unexpected original site: '+old)
        text=text.replace(old,new)
    replace("'unit77-bounded-production-once'","'unit77-bounded-steps-production-once'")
    replace("'rbf-v2v-unit77-bounded-formal.service'","'rbf-v2v-unit77-bounded-steps.service'")
    replace('    pre=subprocess.check_output',f'''    support=Path(__file__).resolve().parent
    logger=module('unit77_step_reconciliation',support/'unit77_steps.py','{logger_pin}')
    checked(support/'sitecustomize.py','{hook_pin}')
    (OUT/'steps').mkdir()
    cut=cmd.index('--remount-ro')
    cmd[cut:cut]=['--ro-bind',str(support),'/step-support']
    cut=cmd.index('--chdir')
    oracle=harness.AUTH/harness.ENTRY.parent.parent.parent/'V2V-fresh-state-query-cache-candidate-20261027/oracle_query_cache_candidate.py'
    assert checked(tree/oracle.relative_to(harness.AUTH),old.FROZEN_ORACLE_SHA)
    cmd[cut:cut]=['--setenv','PYTHONPATH','/step-support','--setenv','RBF_STEP_ATTEMPT',os.environ['INVOCATION_ID'],'--setenv','RBF_STEP_ORACLE',str(oracle)]
    pre=subprocess.check_output''')
    # The existing invocation/route/input checks remain in force; journal identity
    # is additionally bound to the same service before a terminal pass is possible.
    replace("    return dict(scope='unit77_fresh_state'",'''    steps=logger.summary(OUT/'steps',report)
    assert steps['attempt']==os.environ['INVOCATION_ID']
    steps['log_sha256']={str(p.name):digest(p) for p in sorted((OUT/'steps').glob('rank-*.jsonl'))}
    save('step-readback.json',steps)
    return dict(step_readback_sha256=digest(OUT/'step-readback.json'),scope='unit77_fresh_state' ''')
    target=directory/'formal_with_steps.py'
    compile(text,str(target),'exec')
    with target.open('x') as f:
        f.write(text)
    print(json.dumps(dict(original_sha256=BASE_SHA,logger_sha256=logger_pin,hook_sha256=hook_pin,
          entry_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),scientific_sources_modified=False)))


if __name__=='__main__':
    build()
