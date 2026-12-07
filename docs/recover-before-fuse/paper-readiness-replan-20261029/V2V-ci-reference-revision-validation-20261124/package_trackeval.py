import json,tarfile
from pathlib import Path
from package_native_recovery import OUT
D=Path(__file__).resolve().parent
runtime=OUT.parent/'runtimes/original-sidecar-evaluation-py310-20261028/lib/python3.10/site-packages/trackeval'
meta={}
with tarfile.open(OUT/'trackeval-nine.tar.gz','x:gz',compresslevel=1) as tar:
    tar.add(runtime,arcname='trackeval')
    tar.add(D/'evaluate_native_trackeval.py',arcname='evaluate.py')
    for g in range(9):
        b=OUT/f'cohort{g}/formal';r=json.loads((b/'report.json').read_text());files={}
        seq=(b/'AB3DMOT/scripts/KITTI/v2v4real_val_evaluate_tracking.seqmap.val').read_text().splitlines()
        frames={f.split()[0]:int(f.split()[3])+1 for f in seq}
        for role,rel in [('gt','AB3DMOT/scripts/KITTI/v2v4real_val_label'),('pred','AB3DMOT/results/v2v4real/rbf_vehicle/data_0')]:
            for sid in frames:
                key=f'{rel}/{sid}.txt';name=f'{role}/{sid}.txt'
                files[name]=r['artifacts'][key]
                tar.add(b/key,arcname=f'cohort{g}/{name}')
        meta[str(g)]=dict(files=files,frames=frames)
    f=OUT/'trackeval-inputs.json';f.write_text(json.dumps(meta));tar.add(f,arcname='inputs.json')
print('packaged')
