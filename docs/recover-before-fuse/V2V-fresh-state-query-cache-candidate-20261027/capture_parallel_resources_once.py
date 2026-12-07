import datetime,hashlib,json,re,shutil,socket,subprocess,time
from pathlib import Path
import numpy
from blas_readonly import inspect_numpy_blas
P=Path(__file__).resolve().parent
f=P/'parallel-full-control-resource-admission.json';assert not f.exists()
def sample():
 v=subprocess.check_output(['/usr/bin/vm_stat'],text=True);m=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);swap=subprocess.check_output(['/usr/sbin/sysctl','vm.swapusage'],text=True)
 return {'at':datetime.datetime.now().astimezone().isoformat(),'memory_free_percentage':int(re.search(r'free percentage:\s*(\d+)%',m).group(1)),'swapouts':int(re.search(r'Swapouts:\s*(\d+)',v).group(1)),'swap_used_bytes':int(float(re.search(r'used\s*=\s*([\d.]+)M',swap).group(1))*1024**2),'disk_free_bytes':shutil.disk_usage(P).free}
before=sample();time.sleep(30);after=sample();pools=inspect_numpy_blas(numpy);prep=json.loads((P/'preparation.json').read_text());r={'at':after['at'],'host':socket.gethostname(),'before':before,'after':after,'swapout_delta':after['swapouts']-before['swapouts'],'swap_used_growth_bytes':after['swap_used_bytes']-before['swap_used_bytes'],'NumPy_version':numpy.__version__,'BLAS':pools,'candidate_sha256':prep['candidate_sha256'],'single_thread_only_no_model_no_GPU':True,'physical_capacity_sample_not_permanent_reservation':True,'original_processes_untouched':True};r['admitted']=min(before['memory_free_percentage'],after['memory_free_percentage'])>=40 and r['swapout_delta']==0 and r['swap_used_growth_bytes']<=1048576 and after['disk_free_bytes']>=2*1024**3;f.write_text(json.dumps(r,indent=2));print(json.dumps(r))
