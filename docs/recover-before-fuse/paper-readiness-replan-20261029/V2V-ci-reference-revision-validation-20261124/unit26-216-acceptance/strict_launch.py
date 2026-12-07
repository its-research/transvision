from pathlib import Path
import os,sys,subprocess
base=Path(__file__).resolve().parents[1]
disk=base.parents[1]
fs=disk/'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
authority=disk/'V2V-unit77-acceptance-join-20261127/authority'
control='/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/nominal-path-fix/collected-20261026T102258/complete-unit-0000/replay/sequence-0.sqlite'
cmd=['bwrap','--unshare-all','--die-with-parent']
for item in fs.iterdir():
    if item.name in {'dev','proc','tmp','run','result','Volumes','work','inputs'}:continue
    cmd+=['--symlink',os.readlink(item),'/'+item.name] if item.is_symlink() else ['--ro-bind',str(item),'/'+item.name]
for src,dst in [(base/'inputs','/inputs'),(base/'work','/work'),(authority,'/Volumes/Data/test/recover-before-fuse'),(disk/'V2V-unit77/unit0-historical-source-once/sequence-0.sqlite',control)]:
    cmd+=['--ro-bind',str(src),dst]
cmd+=['--bind',str(base/'result'),'/result','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run','--remount-ro','/','--clearenv','--setenv','PATH','/usr/bin:/bin','--setenv','HOME','/tmp','--setenv','OPENBLAS_NUM_THREADS','1','--chdir','/result','/usr/bin/python3.12','-Bu','/inputs/strict.py']
sys.exit(subprocess.run(cmd).returncode)
