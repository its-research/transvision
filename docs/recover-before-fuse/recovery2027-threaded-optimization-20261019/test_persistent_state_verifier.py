"""Regression checks using completed, SHA-read-back synthetic fixtures only."""
import datetime,json,pathlib,shutil,sqlite3,tempfile
from verify_paired_replay_outputs import compare_all_tables,sha

ROOT=pathlib.Path(__file__).resolve().parent
def ro(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)

def run():
    folder=ROOT/'combined-synthetic-readback';pairs=[];cases=[]
    for p in sorted(folder.glob('*-base.sqlite')):
        q=p.with_name(p.name.replace('-base.sqlite','-candidate.sqlite'))
        before=[sha(p),sha(q)];a,b=ro(p),ro(q)
        try:counts=compare_all_tables(a,b)
        finally:a.close();b.close()
        assert before==[sha(p),sha(q)]
        pairs.append({'baseline':p.name,'tables':len(counts),'rows':sum(counts.values())})
    assert len(pairs)==28
    p=folder/'t1-w4-b100-base.sqlite';before=sha(p)
    mutations=[
        ('component_state',"UPDATE pc3_states SET payload=CAST('tampered' AS BLOB) WHERE h=(SELECT min(h) FROM pc3_states)"),
        ('prefix',"UPDATE prefixes SET sha='tampered' WHERE h=(SELECT min(h) FROM prefixes)"),
        ('component_control',"UPDATE component_control SET value=CAST('tampered' AS BLOB) WHERE k=(SELECT min(k) FROM component_control)"),
        ('missing_event','DELETE FROM events WHERE ordinal=(SELECT min(ordinal) FROM events)'),
        ('extra_table','CREATE TABLE unexpected(v TEXT)')]
    with tempfile.TemporaryDirectory(prefix='rbf-state-verifier-') as tmp:
        for name,sql in mutations:
            q=pathlib.Path(tmp)/(name+'.sqlite');shutil.copyfile(p,q)
            c=sqlite3.connect(q);c.execute(sql);changed=c.total_changes;c.commit();c.close()
            assert changed or name=='extra_table',(name,'mutation changed no rows')
            a,b=ro(p),ro(q)
            try:
                try:compare_all_tables(a,b)
                except AssertionError as e:cases.append({'case':name,'rejected':True,'reason':str(e)})
                else:raise RuntimeError('mutation accepted: '+name)
            finally:a.close();b.close()
    assert sha(p)==before
    out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'passed':True,
         'verifier_sha256':sha(ROOT/'verify_paired_replay_outputs.py'),
         'equal_database_pairs':pairs,'mutation_cases':cases,
         'scope':'completed synthetic fixtures; no live database accessed; not real replay acceptance'}
    (ROOT/'persistent-state-verifier-validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'passed':True,'equal_pairs':len(pairs),'mutation_cases':cases}))

if __name__=='__main__':run()
