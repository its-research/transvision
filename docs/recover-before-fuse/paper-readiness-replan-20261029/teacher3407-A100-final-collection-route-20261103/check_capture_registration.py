"""Linux synthetic registration controls; no SDK, network, or actual artifacts."""
import copy
import importlib.util
import json
from pathlib import Path
import platform
import sys
import types


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Fake:
    def __init__(self, identity, artifacts, script, parameters, image):
        self.id = identity
        self.artifacts = artifacts
        self.status = 'completed'
        self.data = types.SimpleNamespace(script=types.SimpleNamespace(diff=script))
        self.data.to_dict = lambda: dict(container=dict(image=image))
        self.parameters = parameters
        self.reload_count = 0
    def reload(self):
        self.reload_count += 1
    def get_parameters(self):
        return copy.deepcopy(self.parameters)


def main():
    need(platform.system() == 'Linux' and not sys.flags.optimize, 'Linux only')
    need(len(sys.argv) == 2, 'fresh output directory')
    output = Path(sys.argv[1])
    need(not output.exists(), 'retain previous controls')
    output.mkdir()
    module = load('registration_candidate', 'capture_registration.py')
    real_wrapper = load('wrapper_candidate', 'task_entry.py')
    package_sha = real_wrapper.PACKAGE_SHA
    source_sha = module.hashlib.sha256(b'synthetic-source').hexdigest()
    entry_sha = module.hashlib.sha256(b'synthetic-entry').hexdigest()
    wrapper = types.SimpleNamespace(SOURCE='synthetic-source', IMAGE='synthetic-image',
        PINS=dict(target_script=source_sha), PACKAGE_BYTES=real_wrapper.PACKAGE_BYTES,
        PACKAGE_SHA=package_sha)
    def validate(plan):
        need(plan == dict(entry_sha256=entry_sha, publication_task='synthetic-publication'), 'synthetic exact plan')
    wrapper.validate_plan = validate
    def artifact(sha='1'*64, size=1, url='http://10.100.34.118:8081/synthetic'):
        return types.SimpleNamespace(hash=sha, size=size, url=url)
    outputs = ('result.json', 'resources.json', 'complete-final-collection-evidence.tar.gz',
        'complete-final-collection-evidence-index.json', 'terminal-remaining45-collection.json',
        'source-aware-six-scope-optimized-target-full46-join-v2.json',
        'collector.stdout', 'collector.stderr', 'sixscope.stdout', 'sixscope.stderr')
    def fixtures():
        collection = Fake('synthetic-collection', {n: artifact() for n in outputs},
            'synthetic-entry', {'General/collection': json.dumps(dict(entry_sha256=entry_sha,
             publication_task='synthetic-publication'))}, 'synthetic-image')
        source = Fake('synthetic-source', {'source-output': artifact()}, 'synthetic-source', {}, 'synthetic-image')
        publication = Fake('synthetic-publication', {'original-terminal-and-sixscope-sources':
            artifact(package_sha, wrapper.PACKAGE_BYTES)}, '', {}, 'irrelevant')
        return collection, source, publication
    def run(items):
        return module.capture(*items, wrapper, entry_sha, 'synthetic-publication')
    good = fixtures()
    bound = run(good)
    need(bound['source_task'] == 'synthetic-source' and len(bound['artifacts']) == len(outputs), 'positive identity')
    rejected = []
    def reject(label, alter):
        items = fixtures()
        alter(*items)
        try:
            run(items)
        except (ValueError, KeyError):
            rejected.append(label)
        else:
            raise ValueError('accepted tamper '+label)
    reject('collection in progress', lambda c,s,p: setattr(c,'status','in_progress'))
    reject('source failed', lambda c,s,p: setattr(s,'status','failed'))
    reject('publication failed', lambda c,s,p: setattr(p,'status','failed'))
    reject('source identity', lambda c,s,p: setattr(s,'id','other'))
    reject('publication identity', lambda c,s,p: setattr(p,'id','other'))
    reject('source script', lambda c,s,p: setattr(s.data.script,'diff','changed'))
    reject('entry script', lambda c,s,p: setattr(c.data.script,'diff','changed'))
    reject('image', lambda c,s,p: setattr(c.data,'to_dict',lambda:dict(container=dict(image='other'))))
    reject('mandatory output', lambda c,s,p: c.artifacts.pop('result.json'))
    reject('registered hash', lambda c,s,p: setattr(c.artifacts['result.json'],'hash','not-a-sha'))
    reject('registered bool size', lambda c,s,p: setattr(c.artifacts['result.json'],'size',True))
    reject('registered missing size', lambda c,s,p: setattr(c.artifacts['result.json'],'size',None))
    reject('registered origin', lambda c,s,p: setattr(c.artifacts['result.json'],'url','http://unapproved/asset'))
    reject('source package SHA', lambda c,s,p: setattr(p.artifacts['original-terminal-and-sixscope-sources'],'hash','2'*64))
    reject('source package size', lambda c,s,p: setattr(p.artifacts['original-terminal-and-sixscope-sources'],'size',1))
    def change_plan(c,s,p):
        c.parameters['General/collection'] = json.dumps(dict(entry_sha256=entry_sha, publication_task='other'))
    reject('plan publication', change_plan)
    result = dict(positive_controls=1, rejected=rejected, synthetic_only=True,
                  real_SDK_called=False, artifact_downloaded=False, actual_A100_runtime_qualified=False)
    with (output/'registration-controls.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(positive=1, rejected=len(rejected), synthetic_only=True)))


if __name__ == '__main__':
    main()
