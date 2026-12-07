"""Candidate page-window change after the unchanged full source-SHA pass.

No source data, integrity check, cache cap or index bound changes. This is not a
deployment entry point and grants no original-member acceptance.
"""
from range_sqlite_candidate import GzipMemberPages


class PhaseWindowPages(GzipMemberPages):
    def __init__(self, *args, random_window_bytes=64*1024, **kwargs):
        super().__init__(*args, **kwargs)
        if (type(random_window_bytes) is not int or
                not 4096 <= random_window_bytes <= self.window or
                random_window_bytes & (random_window_bytes-1)):
            raise ValueError('smaller power-of-two random read window required')
        self.full_sha_window_bytes = self.window
        self.random_window_bytes = random_window_bytes

    def _clear_pages(self):
        self.cache.clear()
        self.cache_bytes = 0

    def verify_sha256(self, expected):
        with self.lock:
            # A second full verification must also use the original geometry.
            # Never reinterpret cache keys under another window size.
            self._clear_pages()
            self.window = self.full_sha_window_bytes
            result = super().verify_sha256(expected)
            self._clear_pages()
            self.window = self.random_window_bytes
            return result
