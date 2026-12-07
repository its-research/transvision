"""Unpublished guarded image-prefix fusion; no native qualification claim.

For uint8 images and an active augmentation, the original loader's full-size
float32 conversion is immediately undone by the original resize's uint8 cast.
Run those same frozen methods with only that temporary conversion omitted.
No model, optimizer, RNG, sampler, batch, worker or prefetch change.
"""
import copy
import hashlib
from pathlib import Path
import numpy as np

SOURCE_SHA = {'loading.py': '4881cda9912b866865649b60dade35f233f7f2a339d8718eed8e597109dd93f9', 'augment.py': 'ba7d980380e459fe9074d9edc5ba721e5fb6a14d7f61c9237bd335ca780b1a2e'}

class SourceBoundFusedImagePrefix:
    def __init__(self, loader, resize):
        if type(loader).__name__ != 'LoadMultiViewImageFromFiles' or type(resize).__name__ != 'ResizeCropFlipImage':
            raise ValueError('frozen original prefix types required')
        for obj, name in ((loader, 'loading.py'), (resize, 'augment.py')):
            fn = type(obj).__call__
            path = Path(fn.__code__.co_filename)
            if path.name != name or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA[name]:
                raise ValueError('frozen source identity differs')
        self.loader, self.resize = loader, resize

    def __call__(self, results):
        # Preserve the exact original no-augmentation and unconverted routes.
        if not self.loader.to_float32 or results.get('aug_config') is None:
            return self.resize(self.loader(results))
        reader = copy.copy(self.loader)
        reader.to_float32 = False
        loaded = reader(results)
        if (not loaded['img'] or any(type(x) is not np.ndarray or x.dtype != np.uint8 for x in loaded['img'])):
            raise ValueError('fusion admits only original uint8 decoder output')
        # The same original resize/crop/flip/matrix methods execute unchanged.
        return self.resize(loaded)
