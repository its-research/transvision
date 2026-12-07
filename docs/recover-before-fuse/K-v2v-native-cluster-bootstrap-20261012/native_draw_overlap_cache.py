"""Reuse typed native IoUs for stable sequence detections across matching states."""
from collections import Counter

import numpy as np


class NativeDrawOverlapCache:
    def __init__(self, native, original):
        self.native = native
        self.original_iou = native.iou
        self.truth_positions = {}
        self.tracker_positions = []
        self.shapes = {}
        self.tables = {}
        self.counts = Counter()
        for slot, (truth, tracker) in enumerate(zip(original.groundtruth, original.tracker, strict=True)):
            detections = []
            for frame, (gt_frame, pred_frame) in enumerate(zip(truth, tracker, strict=True)):
                frame_key = slot, frame
                self.shapes[frame_key] = len(gt_frame), len(pred_frame)
                self.truth_positions.update((id(box), (frame_key, row)) for row, box in enumerate(gt_frame))
                detections.extend((frame_key, column) for column in range(len(pred_frame)))
            self.tracker_positions.append(detections)

    def compute(self, slot, indexed_tracks, compute, item):
        positions = self.tracker_positions[slot]
        copies = {id(box): positions[index] for index, box in indexed_tracks}

        def overlap(truth, prediction, metric='giou_3d'):
            if metric != 'iou_3d':
                raise ValueError('the native draw cache requires the fixed 3D IoU metric')
            frame, row = self.truth_positions[id(truth)]
            prediction_frame, column = copies[id(prediction)]
            if prediction_frame != frame:
                raise ValueError('native evaluator compared boxes from different sequence frames')
            if frame not in self.tables:
                shape = self.shapes[frame]
                values = np.empty(shape, dtype=np.float64)
                tags = np.zeros(shape, dtype=np.uint8)
                self.tables[frame] = values, tags
                self.counts['matrix_bytes'] += values.nbytes + tags.nbytes
            values, tags = self.tables[frame]
            tag = tags[row, column]
            if tag:
                self.counts['hits'] += 1
                value = values[row, column]
                return value if tag == 2 else float(value)
            value = self.original_iou(truth, prediction, metric=metric)
            if type(value) not in (float, np.float64):
                raise TypeError('unexpected native 3D IoU precision')
            values[row, column] = value
            tags[row, column] = 2 if type(value) is np.float64 else 1
            self.counts['original_calls'] += 1
            return value

        self.native.iou = overlap
        try:
            return compute(item, -np.inf)
        finally:
            self.native.iou = self.original_iou
