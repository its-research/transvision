import json,pathlib,hashlib,sqlite3,datetime
b=pathlib.Path('/Users/lbin/transvision/docs/recover-before-fuse/resource-cost-independent-20261011');timing=json.loads((b/'six-cohort-original-full-timing-readback.json').read_bytes());out=[]
for cohort in timing['cohorts']:
 checks=[]
 for entry in cohort['timing_bindings']:
  p=pathlib.Path(entry['receipt_path']);raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==entry['receipt_sha256'];r=json.loads(raw);res=(p.parent/'resources.json').read_bytes();assert hashlib.sha256(res).hexdigest()==r['files']['resources.json'];resources=json.loads(res);seq=entry['sequence'];spec=r['databases'][seq];db=p.parent/spec['path'];record=resources['databases'][seq]
  with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as c:
   size=c.execute('pragma page_size').fetchone()[0];pages=c.execute('pragma page_count').fetchone()[0];free=c.execute('pragma freelist_count').fetchone()[0]
   actual={n:v for n,v in c.execute('select name,sum(pgsize) from dbstat group by name')}
  expected={x['name']:x['allocated_bytes'] for x in record['table_page_inventory']};assert actual==expected;assert (size,pages,free,db.stat().st_size)==(record['page_size'],record['allocated_pages'],record['free_pages'],record['file_bytes']);checks.append({'sequence':seq,'file_bytes':db.stat().st_size,'dbstat_inventory_matches':True,'table_count':len(actual),'resources_sha256':hashlib.sha256(res).hexdigest()})
 row={'method':cohort['method'],'seed':cohort['seed'],'sequences':len(checks),'total_database_disk_bytes':sum(x['file_bytes'] for x in checks),'checks':checks};out.append(row);print(cohort['method'],cohort['seed'],'verified',flush=True)
result={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cohorts':out,'independent_SQLite_page_and_dbstat_readback':True,'database_content_SHA_rehashed_this_turn':False,'disk_bytes_are_RAM_estimate':False,'isolated_peak_total_memory_verified':False,'same_resources_verified':False,'formal_I_accepted':False};(b/'six-cohort-SQLite-storage-independent-readback.json').write_text(json.dumps(result,indent=2))
