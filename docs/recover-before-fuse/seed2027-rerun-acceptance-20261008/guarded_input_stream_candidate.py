"""Deliver a bounded pipe stream after independent guard admission."""
import os
import select
import time


def send_stream(source_fd, destination_fd, expected_bytes, deadline):
    if type(expected_bytes) is not int or not 0 <= expected_bytes <= 128*1024**2:
        raise ValueError('explicit payload bound required')
    old_source = os.get_blocking(source_fd)
    old_destination = os.get_blocking(destination_fd)
    os.set_blocking(source_fd, False)
    os.set_blocking(destination_fd, False)
    count = 0
    try:
        while True:
            left = deadline - time.time()
            if left <= 0 or not select.select([source_fd], [], [], left)[0]:
                raise TimeoutError('guarded source deadline')
            try:
                block = os.read(source_fd, min(1024**2, expected_bytes-count+1))
            except BlockingIOError:
                continue
            if not block:
                if count != expected_bytes:
                    raise ValueError('truncated payload stream')
                return count
            if count+len(block) > expected_bytes:
                raise ValueError('payload exceeds admitted bytes')
            offset = 0
            while offset < len(block):
                left = deadline - time.time()
                if left <= 0 or not select.select([], [destination_fd], [], left)[1]:
                    raise TimeoutError('guarded destination deadline')
                try:
                    offset += os.write(destination_fd, block[offset:])
                except BlockingIOError:
                    continue
            count += len(block)
    finally:
        os.set_blocking(source_fd, old_source)
        os.set_blocking(destination_fd, old_destination)
