"""Linux diagnostic sidecar. One exclusive output file per sequence and event."""

import json
import os
import sys
import time


def clock():
    return time.perf_counter_ns(), time.thread_time_ns()


def elapsed(start):
    wall, cpu = clock()
    return wall - start[0], cpu - start[1]


class Calls:
    def __init__(self):
        self.calls = self.wall = self.cpu = 0

    def call(self, function, *args):
        start = clock()
        try:
            return function(*args)
        finally:
            wall, cpu = elapsed(start)
            self.calls += 1
            self.wall += wall
            self.cpu += cpu

    def row(self):
        return dict(calls=self.calls, wall_ns=self.wall, thread_cpu_ns=self.cpu)


def measure_candidate(function, record, context, config, witness):
    reads = Calls()

    def read(key):
        return reads.call(witness, key)

    start = clock()
    result = function(record, context, config, read)
    wall, cpu = elapsed(start)
    return result, dict(worker_pid=os.getpid(), verify_wall_ns=wall,
                        verify_thread_cpu_ns=cpu, witness=reads.row(),
                        recompute_wall_ns=wall - reads.wall,
                        recompute_thread_cpu_ns=cpu - reads.cpu)


class EventTiming:
    def __init__(self, sequence, ordinal, path):
        if sys.platform != "linux" or type(ordinal) is not int or ordinal < 0:
            raise ValueError("Linux and a nonnegative database event ordinal required")
        self.sequence = sequence
        self.ordinal = ordinal
        self.selections = 0
        self.stream = open(path, "x", encoding="utf-8", buffering=1)

    def emit(self, kind, **fields):
        self.stream.write(json.dumps(dict(kind=kind, sequence=self.sequence,
                                          ordinal=self.ordinal, **fields),
                                     allow_nan=False) + "\n")

    def begin(self, count):
        number = self.selections
        self.selections += 1
        self.emit("selection_start", selection=number, expected_candidates=count)
        return number

    def __enter__(self):
        self.emit("diagnostic_start")
        return self

    def __exit__(self, exc_type, value, tb):
        try:
            self.emit("diagnostic_end", selections=self.selections,
                      driver_returned=exc_type is None)
        finally:
            self.stream.close()
