"""Route per-sequence artifact publication through the single ClearML owner.

Each rank has a dedicated duplex connection. The parent owns the actual Task
and serializes SDK writes. A successful upload is acknowledged only after the
SDK has completed it. Failed uploads propagate to the original sequence entry.
"""
import hashlib
import json
from pathlib import Path
import threading

class SequenceTask:
    def __init__(self, task_id, sequence, plan, connection):
        self.id = task_id
        self.sequence = sequence
        self.plan = plan
        self.connection = connection
        self.ordinal = 0

    def get_parameters(self):
        encoded = json.dumps(self.plan, sort_keys=True, separators=(',', ':'), allow_nan=False)
        return {'General/plan': encoded,
                'General/plan_SHA256': hashlib.sha256(encoded.encode()).hexdigest()}

    def upload_artifact(self, name, artifact_object, **options):
        path = Path(artifact_object).absolute()
        assert path.is_file() and not path.is_symlink()
        self.ordinal += 1
        request = dict(ordinal=self.ordinal, sequence=self.sequence,
                       name=self.sequence + '/' + name, path=str(path), options=options)
        self.connection.send(request)
        reply = self.connection.recv()
        assert reply['ordinal'] == self.ordinal
        if not reply['success']:
            raise RuntimeError('ClearML artifact upload failed: ' + reply['error'])
        return True

    def close(self):
        # The parent closes the single shared task after all ranks terminate.
        pass

class ArtifactOwner:
    def __init__(self, task, receipt_directory):
        self.task = task
        self.receipt_directory = Path(receipt_directory)
        self.lock = threading.Lock()

    def serve(self, sequence, connection, allowed_root):
        expected = 1
        root = Path(allowed_root).resolve(strict=True)
        try:
            while True:
                try:
                    request = connection.recv()
                except EOFError:
                    return
                reply = dict(ordinal=request.get('ordinal'), success=False)
                try:
                    assert request['sequence'] == sequence
                    assert request['ordinal'] == expected
                    assert request['name'].startswith(sequence + '/')
                    path = Path(request['path'])
                    assert path.resolve(strict=True).is_relative_to(root)
                    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
                    options = request['options']
                    assert set(options) <= {'delete_after_upload', 'wait_on_upload', 'retries'}
                    assert options.get('delete_after_upload', False) is False
                    with self.lock:
                        success = self.task.upload_artifact(
                            request['name'], artifact_object=str(path),
                            delete_after_upload=False, wait_on_upload=True, retries=0)
                        assert success
                        receipt = dict(sequence=sequence, ordinal=expected, artifact_key=request['name'],
                                       path=str(path), upload_completed=True)
                        destination = self.receipt_directory / (sequence + '-' + str(expected) + '.json')
                        with destination.open('x') as stream:
                            json.dump(receipt, stream, indent=2)
                    reply['success'] = True
                except Exception as error:
                    reply['error'] = str(error)
                connection.send(reply)
                expected += 1
        finally:
            connection.close()
