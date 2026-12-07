"""Exact count rendezvous for a candidate four-card/eight-stream adapter.

No model, framework, dataset, GPU, networking or Task operations. A future
runtime must prove each recorded count and source token against its own forward.
This table is not an admitted SparseCoop training implementation.
"""
from fractions import Fraction


class LogicalCountTable:
    SITES = frozenset(('detection_positive_count', 'denoising_valid_count'))

    def __init__(self, optimizer_step):
        if type(optimizer_step) is not int or optimizer_step < 0:
            raise ValueError('explicit nonnegative optimizer step')
        self.optimizer_step = optimizer_step
        self._tokens = {}
        self._records = {}
        self._means = None

    @staticmethod
    def logical_rank(physical_rank, micro_index):
        if type(physical_rank) is not int or not 0 <= physical_rank < 4:
            raise ValueError('four physical ranks')
        if type(micro_index) is not int or micro_index not in (0, 1):
            raise ValueError('two logical streams per physical rank')
        return physical_rank + 4 * micro_index

    def register_stream(self, physical_rank, micro_index, source_batch_sha256):
        if self._means is not None:
            raise ValueError('sealed counts')
        rank = self.logical_rank(physical_rank, micro_index)
        if rank in self._tokens:
            raise ValueError('duplicate stream')
        if (type(source_batch_sha256) is not str or len(source_batch_sha256) != 64
                or any(c not in '0123456789abcdef' for c in source_batch_sha256)):
            raise ValueError('complete source batch SHA identity')
        self._tokens[rank] = source_batch_sha256
        self._records[rank] = []
        return rank

    def record(self, rank, site, local_count):
        if self._means is not None or type(rank) is not int or rank not in self._tokens:
            raise ValueError('registered unsealed logical stream')
        if site not in self.SITES:
            raise ValueError('explicit original collective site')
        if type(local_count) is not int or not 0 <= local_count <= 2**24:
            raise ValueError('nonnegative integer count exactly representable as FP32')
        self._records[rank].append((site, local_count))

    def seal(self):
        if self._means is not None:
            raise ValueError('single sealing')
        if set(self._tokens) != set(range(8)):
            raise ValueError('all eight logical streams required')
        sites = tuple(site for site, _ in self._records[0])
        if not sites:
            raise ValueError('no original collectives observed')
        if any(tuple(site for site, _ in self._records[r]) != sites for r in range(8)):
            raise ValueError('original collective order/count must agree across streams')
        means = []
        for index, site in enumerate(sites):
            total = sum(self._records[r][index][1] for r in range(8))
            if total > 2**24:
                raise ValueError('FP32 integer accumulation not established; no truncation')
            means.append((site, Fraction(total, 8)))
        self._means = tuple(means)

    def verify_replay(self, optimizer_step, rank, source_batch_sha256, call_index, site, observed_count):
        if self._means is None or type(optimizer_step) is not int or optimizer_step != self.optimizer_step:
            raise ValueError('sealed same optimizer step required')
        if type(rank) is not int or rank not in self._tokens or source_batch_sha256 != self._tokens[rank]:
            raise ValueError('same logical rank/source batch required')
        if type(call_index) is not int or not 0 <= call_index < len(self._means):
            raise ValueError('observed original call index')
        if type(observed_count) is not int or self._records[rank][call_index] != (site, observed_count):
            raise ValueError('actual forward count or collective identity differs')
        return self._means[call_index][1]

    def denominator(self, *args):
        # Both original loss sites clamp reduce_mean(...),1.0 at their call site.
        return max(Fraction(1), self.verify_replay(*args))
