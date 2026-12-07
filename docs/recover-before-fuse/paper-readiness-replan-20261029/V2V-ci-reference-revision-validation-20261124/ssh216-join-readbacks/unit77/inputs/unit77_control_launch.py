"""Use the frozen 216 launcher with the direct, uncached control as its entry."""
from pathlib import Path
from hashlib import sha256
source=Path(__file__).with_name('unit77_launch_216.py').read_text()
from json import loads
assert sha256(source.encode()).hexdigest()==loads(Path(__file__).with_name('stage.json').read_bytes())['files']['unit77_launch_216.py']
anchor="'unit77_revision_216.py'"
assert source.count(anchor)==1
scope={'__name__':'unit77_control_launcher','__file__':__file__}
slot="'index','charges','ci','join'"
assert source.count(slot)==1
source=source.replace(slot,slot+",'control'").replace(anchor,"'unit77_control_216.py'")
exec(compile(source,__file__,'exec'),scope)
scope['run']('control')
