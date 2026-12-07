import json,subprocess,sys,tempfile,unittest
from pathlib import Path
from shared_storage_lease_candidate import lease
HERE=Path(__file__).resolve().parent
class LeaseControls(unittest.TestCase):
    def test_live_contention_and_verified_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with lease(slot,attempt='a',container_name='a') as state:
                code="from shared_storage_lease_candidate import lease\nfrom pathlib import Path\nwith lease(Path(__import__('sys').argv[1]),attempt='b',container_name='b'):pass"
                r=subprocess.run([sys.executable,'-c',code,str(slot)],cwd=HERE,capture_output=True)
                self.assertNotEqual(r.returncode,0)
                self.assertEqual(json.loads((slot/'active.json').read_text())['attempt'],'a')
                state['terminal_container_confirmed']=True
            self.assertFalse((slot/'active.json').exists())
            self.assertEqual(len(list(slot.glob('released-*.json'))),1)
            with lease(slot,attempt='b',container_name='b') as state:state['terminal_container_confirmed']=True

    def test_exception_keeps_occupancy(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with self.assertRaises(ValueError):
                with lease(slot,attempt='a',container_name='a'):raise ValueError('failed supervisor')
            with self.assertRaises(RuntimeError):
                with lease(slot,attempt='b',container_name='b'):self.fail('must not enter')
            self.assertTrue((slot/'active.json').exists())

    def test_unproven_terminal_keeps_occupancy(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with self.assertRaises(RuntimeError):
                with lease(slot,attempt='a',container_name='a'):pass
            self.assertTrue((slot/'active.json').exists())

    def test_abrupt_process_exit_keeps_occupancy(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            code="from shared_storage_lease_candidate import lease\nimport os,sys\nwith lease(sys.argv[1],attempt='a',container_name='a'):os._exit(7)"
            r=subprocess.run([sys.executable,'-c',code,str(slot)],cwd=HERE)
            self.assertEqual(r.returncode,7)
            with self.assertRaises(RuntimeError):
                with lease(slot,attempt='b',container_name='b'):self.fail('must not enter')
if __name__=='__main__':unittest.main(verbosity=2)
