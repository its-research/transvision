import errno,hashlib,json,os,socket,subprocess,sys
from pathlib import Path
def check():
    results={}
    for name,family,kind in [('tcp4',socket.AF_INET,socket.SOCK_STREAM),('tcp6',socket.AF_INET6,socket.SOCK_STREAM),('udp',socket.AF_INET,socket.SOCK_DGRAM),('unix',socket.AF_UNIX,socket.SOCK_STREAM),('netlink',socket.AF_NETLINK,socket.SOCK_RAW)]:
        try:
            sock=socket.socket(family,kind)
        except OSError as e:
            assert e.errno==errno.EPERM,(name,e)
            results[name]=e.errno
        else:
            sock.close()
            raise RuntimeError('socket available '+name)
    return results
if sys.argv[1]=='descendant':
    print(json.dumps(check()));sys.exit(0)
if sys.argv[1]=='negative':
    check();sys.exit(37)
base=Path(sys.argv[2])
denied=check()
child=subprocess.run([sys.executable,'-IB',__file__,'descendant'],capture_output=True,text=True,check=True)
assert json.loads(child.stdout)==denied
import numpy as np
assert np.array_equal(np.eye(2) @ np.ones(2),np.ones(2))
import torch
assert torch.cuda.device_count()==4
for i in range(4):
    assert torch.tensor([2.],device='cuda:'+str(i)).square().item()==4.
witness=os.urandom(1024)
(base/'witness.bin').write_bytes(witness)
print(json.dumps(dict(denied=denied,descendant_ok=True,cuda_devices=4,sha256=hashlib.sha256(witness).hexdigest())))
