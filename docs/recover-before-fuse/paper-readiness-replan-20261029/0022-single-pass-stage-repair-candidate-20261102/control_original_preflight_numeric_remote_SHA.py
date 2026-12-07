"""Use original controller; delegate its metadata SHA helper to112, no Mac hashes."""
from pathlib import Path
import importlib.util,sys
D=Path(__file__).absolute().parent
P=D.parent/'teacher1337-rank1-portable-full-entry-preparation-20261031/sequence0022'
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
 assert len(sys.argv)>1 and sys.argv[1] in ['preflight','numeric']
 original=load('original_0022_controller',P/'control_first0022_once.py')
 transport=load('authorized_0022_remote_SHA_transport',D/'control_first0022_single_pass_stage_once.py')
 # Same full-byte SHA results, computed only by112; original authorization,
 # manifest, frozen receiver, container launch and once markers remain original.
 original.sha=transport.sha
 original.main()
if __name__=='__main__':main()
