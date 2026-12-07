"""Build unit 26 from registered independent verifier sources, using 216 for computation."""
import ast,base64,gzip,hashlib,io,json,os,shutil,subprocess,sys,tarfile,tempfile,textwrap
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request
from urllib.parse import urlsplit,urlunsplit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from join_216_stage import SSH
from prepare_control_census import ROOT,metadata_for,digest,encoded,save_once
from collect_revised_coverage import CoverageReader
from prepare_direct_ci_batches import CATALOG,CATALOG_SHA,verify_result
from prepare_same_sequence_ci_controls import assignments
from start_revised_structure_causal import replace_once
from start_revised_raw_factors import PARENT,POOLS
from collect_verified_coverage import FILES
from collect_revised_unit_receipts import FLAGS
c=CoverageReader();n=26
base='/run/media/lbin/data/recover-before-fuse/V2V-unit26-optimized-20261127-r2'
out=base+'/acceptance'
local=ROOT/'ssh216-join-readbacks/unit26';local.mkdir(exist_ok=True)
def get(name):return subprocess.check_output([*SSH,'cat '+base+'/'+name])
def send(file,dest):
    with Path(file).open('rb') as f:subprocess.run([*SSH,'cat > '+dest+'.part && mv '+dest+'.part '+dest],stdin=f,check=True)
subprocess.run([*SSH,'mkdir -p '+out+'/{inputs,work,Volumes,Users,result}'],check=True)
for name in ('terminal.json','unit26-terminal.json','preflight.json','direct-ci-worker-admission.json','unit26-direct-ci-review.json.gz'):
    save_once(local/name,get('result/'+name))
review_sha=digest((local/'unit26-direct-ci-review.json.gz').read_bytes())
w=json.loads(gzip.decompress((local/'unit26-direct-ci-review.json.gz').read_bytes()))
row=next(x for x in json.loads(CATALOG.read_bytes())['units'] if x['unit']==n)
assert digest(CATALOG.read_bytes())==CATALOG_SHA
verify_result(row,w['review'])
term=json.loads((local/'unit26-terminal.json').read_bytes());top=json.loads((local/'terminal.json').read_bytes())
assert top['status']==term['status']=='passed' and term['report_sha256']==review_sha
assert top['terminals']['26']==digest((local/'unit26-terminal.json').read_bytes())
pre=json.loads((local/'preflight.json').read_bytes())
assert term['preflight_sha256']==digest((local/'preflight.json').read_bytes()) and pre['runner_sha256']==digest(get('inputs/run.py')) and pre['rank_sha256']==digest(get('inputs/rank.py'))
assert w['admission_sha256']==pre['admission_sha256']==digest((local/'direct-ci-worker-admission.json').read_bytes()) and not w['review']['requires_roundoff_review'] and not w['review']['requires_recursive_candidate_replay']
review_task={'id':w['task']}
gen=(ROOT/'prepare_missing_historical_raw.py').read_text()
exec('if True:\n'+gen[gen.index('    case={'):gen.index('    if n==52:')])
def function(s,name):
 return next(ast.get_source_segment(s,node) for node in ast.parse(s).body if getattr(node,'name',None)==name)
const=assignments(source,{'REFERENCE','PLAN','SPECS'})
seed=next(r for r in const['PLAN']['items'] if r['name']=='seed1337')
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(const['REFERENCE']))) as ar:
 binding=json.load(ar.extractfile(next(m for m in ar if 'seed1337/input-binding.json' in m.name)))
scorer=binding['scorer_output_archive']
pins={}
def attach(t,k,path):
 a=metadata_for(c.get_task(t),k);pins[(t,k)]=dict(path=path,bytes=a['content_size'],sha256=a['hash'])
 return a
attach(row['producer'],row['archive']['key'],'/inputs/unit26.tar.gz')
seal=attach(row['producer'],row['seal']['key'],'/inputs/seal.json')
a=attach(binding['producer_task'],'qualification-outputs','/inputs/scorer.tar.gz')
assert a['hash']==scorer['sha256']
with tempfile.TemporaryDirectory() as td:
 t=Path(td)
 for name,body in [('seal.json',c.read_artifact(seal)),('spec.json',encoded(row)),('reference.json',(ROOT/'project-acceptance-reference.json').read_bytes())]:
  (t/name).write_bytes(body);send(t/name,out+'/inputs/'+name)
 path=Path(scorer['path']);assert path.stat().st_size==scorer['bytes'];send(path,out+'/inputs/scorer.tar.gz')
 url=urlsplit(seed['url']);assert url.hostname=='10.100.34.118'
 with c.opener.open(Request(urlunsplit(('http',urlsplit(FILES).netloc,url.path,'','')),headers={'Authorization':c.authorization}),timeout=90) as response,(t/'seed.tar.gz').open('wb') as f:shutil.copyfileobj(response,f)
 assert digest((t/'seed.tar.gz').read_bytes())==seed['sha256']
 send(t/'seed.tar.gz',out+'/inputs/seed.tar.gz')
raw=function(source,'six_stage_inputs').replace('                ckdir,scorer,binding=inputs', "                os.link(dbfile,root/'archive.sqlite')\n                ckdir,scorer,binding=inputs")
sem=c.get_task('a4110e57cb674a069c5e3712de356c50')['script']['diff']
init=function(sem,'run_semantics').split('    from threading import Lock')[0]
const.update(assignments(sem,{'ORACLES','CAUSAL_ADAPTER','CAUSAL_ADAPTER_SHA'}))
s='from pathlib import Path\nimport os,sys,subprocess,tempfile,shutil,tarfile,json,hashlib,gzip,sqlite3\nfrom types import SimpleNamespace\nfrom concurrent.futures import ThreadPoolExecutor\n'
s+='\n'.join(k+'='+repr(v) for k,v in const.items())+'\nPINS='+repr(pins)+'\nFLAGS='+repr(FLAGS)+'\n'
s+='\n'.join([function(source,'sha'),function(source,'extract'),raw,init])+'\n'
s+=(Path(__file__).parent/'worker.py').read_text()
compile(s,'unit26.py','exec')
with tempfile.TemporaryDirectory() as t:
 f=Path(t)/'unit26.py';f.write_text(s);send(f,out+'/inputs/unit26.py');save_once(local/'program-sha256',digest(f.read_bytes()).encode())
launch=get('inputs/launch.py').decode()
prefix=launch[:launch.index("cmd+=['--ro-bind'")]
prefix=prefix.replace("base=Path(__file__).resolve().parent.parent","base=Path(__file__).resolve().parents[2]").replace("assert phase in ('admit','run')","assert phase=='acceptance'").replace("'Volumes','result'","'Volumes','Users','work','result'")
prefix+="""
a=base/'acceptance'
for name in ('Volumes','Users','work','result'):cmd+=['--bind',str(a/name),'/'+name]
cmd+=['--ro-bind',str(a/'inputs'),'/inputs','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run','--remount-ro','/','--clearenv']
for k,v in dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',MALLOC_ARENA_MAX='2',QUARTET_RANK_AS=str(4*1024**3)).items():cmd+=['--setenv',k,v]
cmd+=['--chdir','/work','/usr/bin/python3.12','-Bu','/inputs/unit26.py']
with (a/'result/run.log').open('xb') as f:sys.exit(subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode)
"""
with tempfile.TemporaryDirectory() as t:
 f=Path(t)/'launch.py';f.write_text(prefix);send(f,out+'/inputs/launch.py')
subprocess.run([*SSH,f'ln -f {base}/inputs/unit26.tar.gz {out}/inputs/unit26.tar.gz && systemd-run --user --unit=rbf-v2v-unit26-six --property=MemoryMax=24G /usr/bin/python3 {out}/inputs/launch.py acceptance'],check=True)
