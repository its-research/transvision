"""Read frozen reports on Linux and disclose exact field differences without recomputation."""
import hashlib,json,math,re,sys
from pathlib import Path
from urllib.parse import urlsplit
import requests
from clearml import Task
from clearml.backend_api.session import Session
SOURCE='6d85e7a9b9b5432aad6ecb5befb9b770'
ENTRY_SHA='1a96d33d6ad072bf2185fcd6510c37f7967588a28581d206f3320660e7f523cc'
SEQS=('0025','0033','0016','0018')
HOSTS={'10.100.34.118:8081','10.100.35.118:8081'}
TIMINGS={f'/independent_report/{k}/elapsed_seconds' for k in ('structure','action','targets')}
def differences(a,b,path=''):
    if type(a)!=type(b):return [dict(path=path,kind='type',baseline=a,optimized=b)]
    if isinstance(a,dict):
        rows=[]
        for k in sorted(a.keys()|b.keys()):
            p=path+'/'+k.replace('~','~0').replace('/','~1')
            if k not in a or k not in b:rows.append(dict(path=p,kind='missing',baseline_present=k in a,optimized_present=k in b,baseline=a.get(k),optimized=b.get(k)))
            else:rows.extend(differences(a[k],b[k],p))
        return rows
    if isinstance(a,list):
        rows=[]
        if len(a)!=len(b):rows.append(dict(path=path,kind='length',baseline=len(a),optimized=len(b)))
        for i in range(min(len(a),len(b))):rows.extend(differences(a[i],b[i],path+'/'+str(i)))
        return rows
    return [] if a==b else [dict(path=path,kind='value',baseline=a,optimized=b)]
def main():
    assert sys.platform=='linux' and __debug__
    assert differences({'x':1},{'x':2})==[dict(path='/x',kind='value',baseline=1,optimized=2)]
    assert differences({'x':1},{'x':1})==[]
    assert differences([1],[1,2])[0]['kind']=='length'
    assert differences({'x':1},{})[0]['kind']=='missing'
    assert differences(1,1.0)[0]['kind']=='type'
    job=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher2027 four reports exact field diff Linux once 20261129',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
    source=Task.get_task(task_id=SOURCE);assert str(source.status)=='failed'
    assert source.data.last_worker=='ubuntu26-2:gpu4,5,6,7'
    assert hashlib.sha256(source.data.script.diff.encode()).hexdigest()==ENTRY_SHA
    keys=[f'{v}-{s}-{k}' for s in SEQS for v in ('baseline','optimized') for k in ('report','usage')]+['quartet-comparison-failure']
    regs={k:(source.artifacts[k].url,source.artifacts[k].size,source.artifacts[k].hash) for k in keys}
    session=Session();host=urlsplit(session.get_files_server_host()).netloc;assert host in HOSTS
    root=Path('/clearml_agent_cache')/('teacher2027-report-diff-'+job.id);root.mkdir()
    payloads={};proof=[]
    with requests.Session() as http:
        http.trust_env=False
        for k,(url,size,sha) in regs.items():
            uri=urlsplit(url);assert uri.scheme=='http' and uri.netloc in HOSTS and not(uri.query or uri.fragment)
            assert type(size)==int and 0<size<16*1024**2 and re.fullmatch('[0-9a-f]{64}',sha)
            path=root/(k+'.json');h=hashlib.sha256();count=0
            with http.get(uri._replace(netloc=host).geturl(),headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,90)) as response:
                assert response.status_code==200
                with path.open('xb') as out:
                    for block in response.iter_content(1024**2):
                        count+=len(block);assert count<=size;h.update(block);out.write(block)
            assert count==size and h.hexdigest()==sha
            payloads[k]=json.loads(path.read_bytes());row=dict(key=k,bytes=size,sha256=sha,complete_eof=True);proof.append(row);print(json.dumps(row),flush=True)
    source.reload();assert str(source.status)=='failed'
    assert all((source.artifacts[k].url,source.artifacts[k].size,source.artifacts[k].hash)==r for k,r in regs.items())
    comparisons={}
    for sid in SEQS:
        a=payloads[f'baseline-{sid}-report'];b=payloads[f'optimized-{sid}-report']
        for v in ('baseline','optimized'):assert payloads[f'{v}-{sid}-usage']['exit_code']==0
        rows=differences(a,b);semantic=[r for r in rows if r['path'] not in TIMINGS]
        comparisons[sid]=dict(all_differences=rows,differences_excluding_three_timing_fields=semantic,equal_excluding_three_timing_fields=not semantic)
        print(json.dumps(dict(sequence=sid,comparison=comparisons[sid]),allow_nan=False),flush=True)
    result=dict(task=job.id,source=SOURCE,source_status='failed',full_sha_readbacks=proof,comparisons=comparisons,source_failure=payloads['quartet-comparison-failure'],numerical_recomputed=False,acceptance_changed=False,automatic_retry=False)
    output=root/'field-diff.json';output.write_text(json.dumps(result,indent=2,allow_nan=False))
    assert job.upload_artifact('field-diff',artifact_object=output,wait_on_upload=True,retries=0)
    print(json.dumps(dict(stage='readback_and_diff_complete',files=len(proof),report_sha256=hashlib.sha256(output.read_bytes()).hexdigest())),flush=True)
    job.close()
if __name__=='__main__':main()
