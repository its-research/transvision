def download_registered(ref,target):
    p=PINS[ref['task'],ref['key']]
    assert all(ref[k]==p[k] for k in ('bytes','sha256'))
    shutil.copyfile(p['path'],target)
    assert target.stat().st_size==p['bytes'] and sha(target)==p['sha256']
class Task:
    @staticmethod
    def get_task(task_id):
        return SimpleNamespace(id=task_id,artifacts={k:SimpleNamespace(hash=v['sha256'],size=v['bytes']) for (tid,k),v in PINS.items() if tid==task_id})
    @staticmethod
    def upload_artifact(key,value,wait_on_upload):
        p=Path('/result')/(key+('.log' if key.endswith('-log') else '.json'))
        if isinstance(value,dict):p.write_text(json.dumps(value,sort_keys=True))
        else:shutil.copyfile(value,p)
        print('verified output',key,flush=True)
        return True
def proceed():
    root=Path('/work');out=Path('/result');spec=SPECS[0]
    seed=next(x for x in PLAN['items'] if x['name']=='seed1337')
    assert sha('/inputs/seed.tar.gz')==seed['sha256'];extract(Path('/inputs/seed.tar.gz'),root/'seed1337')
    six_stage_inputs(Task,root,SPECS)
    run_semantics(Task,root)
    db=root/'archive.sqlite';dbsha=sha(db);assert dbsha==spec['database']['sha256']
    manifest='c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b'
    v=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
    q=out/'unit26-independent-archive-readback.json'
    case=spec['spec']
    revision=sha('/inputs/reference.json')
    with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as conn:
        table=conn.execute("select type from sqlite_master where name='frozen_member_runs'").fetchone()
        expand=table and conn.execute('select 1 from frozen_member_runs limit 1').fetchone()
    def check(kind):
        target=out/kind
        args=['--database',str(db),'--database-sha256',dbsha,'--output',str(target)]
        if kind=='fresh_state':
            cmd=[root/'historical_fresh_driver.py',*args,'--readback',q,'--manifest',manifest,'--sequence',case['sequence_id'],'--reference',revision,'--review',spec['review_sha256']]
        elif kind=='causal' and expand:
            cmd=[root/'causal_temp_members.py',*args]
        else:cmd=[v/'run_frozen_semantic_check.py','--kind',kind,'--manifest-sha256',manifest,*args]
        with (out/(kind+'.log')).open('x') as f:subprocess.run([sys.executable,'-Bu',*cmd],stdout=f,stderr=subprocess.STDOUT,check=True)
        Task.upload_artifact('unit26-independent-'+kind,target/'result.json',True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(check,('structure','causal','conditional_action_search')))
    check('fresh_state')
    assert sha(db)==dbsha
    pins={}
    for kind,flags in FLAGS.items():
        path=out/f'unit26-independent-{kind}.json';r=json.loads(path.read_bytes());assert all(r.get('result',r)[k] is True for k in flags)
        assert r.get('binding',r)['database_sha256']==dbsha
        pins[kind]=dict(sha256=sha(path),bytes=path.stat().st_size)
    proof=dict(unit=26,reference_sha256=revision,archive=spec['archive'],producer=spec['producer'],database_sha256=dbsha,
        events=case['events'],factor_rows=case['expected_original_factor_rows'],reports=pins,review_sha256=spec['review_sha256'],readback_sha256=sha(q),case_acceptance_verified=True)
    f=out/'unit26-six-join.json';f.write_text(json.dumps(proof,sort_keys=True));(out/'terminal.json').write_text(json.dumps(dict(status='passed',sha256=sha(f))))
if __name__=='__main__':proceed()
