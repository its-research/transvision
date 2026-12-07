"""Source admission only; no pipeline/model qualification. Pins filled on112."""
import ast
import hashlib
import importlib
import inspect
from pathlib import Path
PINS = {'worker.py': 'b26d4ac14046f126fed233350527a3b6c03603099214cf1c53fa7dd75ab2a222', 'dataloader.py': '5c02829ff307f03d3fc25437487c1ab9395df879bac57eaaeb9be7032d8acf2e', 'fetch.py': '46c5024297c8c3b65d9665a6f5af537195b8bb8a6f9af84fb2f7195ab1ab76c2'}
VERSION = '1.13.0+cu116'


def check_source_bytes(sources, version):
    assert version == VERSION, 'do not substitute another installed Torch version'
    assert len(PINS) == 3 and set(sources) == set(PINS)
    for name, raw in sources.items():
        assert hashlib.sha256(raw).hexdigest() == PINS[name], 'Torch source differs: ' + name
    tree = ast.parse(sources['worker.py'])
    loop = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_worker_loop')
    init = [n.lineno for n in ast.walk(loop) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'init_fn']
    fetch = [n.lineno for n in ast.walk(loop) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'create_fetcher']
    info = [n.lineno for n in ast.walk(loop) if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == '_worker_info' for x in n.targets)]
    assert len(init) == len(info) == 1 and fetch and info[0] < init[0] < min(fetch)
    return dict(Torch_version=version, source_pins=PINS, worker_info_before_initializer=True,
                initializer_before_factory=True, numerical_or_pipeline_qualified=False)


def require_original_torch_sources(torch):
    worker = importlib.import_module('torch.utils.data._utils.worker')
    loader = importlib.import_module('torch.utils.data.dataloader')
    fetch = importlib.import_module('torch.utils.data._utils.fetch')
    sources = {n: Path(m.__file__).read_bytes() for n, m in [('worker.py', worker), ('dataloader.py', loader), ('fetch.py', fetch)]}
    result = check_source_bytes(sources, torch.__version__)
    assert torch.utils.data._DatasetKind is loader._DatasetKind
    assert inspect.getsourcefile(loader._DatasetKind.create_fetcher) == loader.__file__
    assert tuple(inspect.signature(loader._DatasetKind.create_fetcher).parameters) == ('kind', 'dataset', 'auto_collation', 'collate_fn', 'drop_last')
    return result
