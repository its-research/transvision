from pathlib import Path
import json,os,socket,sys
assert os.getuid()==65534
path=Path('/test/synthetic-logical-input/value.txt')
assert path.read_bytes()==b'original synthetic input\n'
try:
    with path.open('ab') as stream:stream.write(b'forbidden')
except PermissionError:pass
else:raise AssertionError('input mutation permitted')
try:socket.socket(socket.AF_INET,socket.SOCK_STREAM)
except PermissionError:pass
else:raise AssertionError('network socket permitted')
code=int(sys.argv[1])
with Path('/output/synthetic-child-'+str(code)+'.json').open('x') as stream:
    json.dump({'uid':os.getuid(),'requested_exit':code,'real_teacher_payload_opened':False},stream)
sys.exit(code)
