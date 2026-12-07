"""No-network deployment refusal controls; no credentials or real assets."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from launch_rank2_range_binding_scan_ssh112 import DEPLOY,JOB,SUPERVISOR


class Controls(unittest.TestCase):
    def test_embedded_programs_compile(self):
        for name,source in (('deploy',DEPLOY),('job',JOB),('supervisor',SUPERVISOR)):
            compile(source,name,'exec')

    def fixture(self,root,sha=None):
        prior=root/'prior';prior.mkdir()
        (prior/'output').mkdir()
        (prior/'supervisor-terminal.json').write_text('{"returncode":0}')
        inv={'task_id':'synthetic','status':'completed',
             'ranks':[{'rank':n} for n in (1,2,3,4,5,7)]}
        raw=json.dumps(inv).encode();(prior/'output/inventory.json').write_bytes(raw)
        return {'root':str(root/'must-not-be-created'),'contract':{
            'task_id':'synthetic','resource_contract':{
                'min_disk_free_reserve_bytes':8*1024**3,'min_MemAvailable_bytes':8*1024**3},
            'predecessor':{'PID':2147483647,'remote_root':str(prior),
                'inventory_sha256':sha or hashlib.sha256(raw).hexdigest()}}}

    def test_live_predecessor_refused_before_any_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root)
            with patch('json.load',return_value=p),patch('os.sched_getaffinity',return_value={0,1,2},create=True),\
                    patch.object(Path,'exists',lambda self:str(self).startswith('/proc/')):
                with self.assertRaisesRegex(AssertionError,'predecessor still active'):
                    exec(DEPLOY,{})
            self.assertFalse((root/'must-not-be-created').exists())

    def test_tampered_predecessor_inventory_refused_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root,'0'*64)
            with patch('json.load',return_value=p),patch('os.sched_getaffinity',return_value={0,1,2},create=True):
                with self.assertRaises(AssertionError):exec(DEPLOY,{})
            self.assertFalse((root/'must-not-be-created').exists())

    def test_overlapping_CPU_range_refused_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root);original=Path.read_text
            def read_text(path,*args,**kwargs):
                if str(path)=='/proc/meminfo':return 'MemAvailable: 16777216 kB\n'
                return original(path,*args,**kwargs)
            def command(args,**kwargs):
                if args[:2]==['docker','ps']:return SimpleNamespace(stdout='synthetic-container\n')
                return SimpleNamespace(stdout=json.dumps([{'HostConfig':{'CpusetCpus':'0-3'}}]))
            with patch('json.load',return_value=p),patch('os.sched_getaffinity',return_value={0,1,2},create=True),\
                    patch.object(Path,'read_text',read_text),\
                    patch('shutil.disk_usage',return_value=SimpleNamespace(free=64*1024**3)),\
                    patch('subprocess.run',side_effect=command):
                with self.assertRaisesRegex(AssertionError,'CPU2 occupied'):exec(DEPLOY,{})
            self.assertFalse((root/'must-not-be-created').exists())


if __name__=='__main__':unittest.main()
