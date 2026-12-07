"""Observe full-SHA reads without replacing the frozen hash or page algorithms."""
import time
from periodic_storage_eta_candidate import PeriodicStage


class SHAETAObserver:
    eta_clock = staticmethod(time.monotonic)
    eta_wall_clock = staticmethod(time.time)
    eta_emit = staticmethod(lambda report: None)
    eta_interval = 30

    def verify_sha256(self, expected):
        if getattr(self, '_sha_eta', None) is not None:
            raise ValueError('nested SHA observation')
        self._sha_offset = 0
        self._sha_reporter = PeriodicStage('original_member_full_SHA', self.eta_emit,
                                 total=self.size, unit='verified_input_bytes',
                                 clock=self.eta_clock, wall_clock=self.eta_wall_clock,
                                 interval=self.eta_interval)
        self._sha_eta = self._sha_reporter.eta
        try:
            with self._sha_reporter:
                result = super().verify_sha256(expected)
                if self._sha_offset != self.size or result != expected:
                    raise ValueError('observed full SHA coverage differs')
            return result
        except BaseException:
            self.verified = False
            if hasattr(self, 'cache_ready'):
                self.cache_ready = False
            raise
        finally:
            self._sha_eta = None

    def read_at(self, offset, amount):
        data = super().read_at(offset, amount)
        eta = getattr(self, '_sha_eta', None)
        if eta is not None:
            if offset != self._sha_offset or len(data) != amount:
                raise ValueError('SHA observer requires exact sequential full reads')
            self._sha_offset += len(data)
            self._sha_reporter.advance(self._sha_offset)
        return data
