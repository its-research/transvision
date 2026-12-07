"""Observe successful source page reads without inventing SQLite work totals."""
from periodic_storage_eta_candidate import PeriodicStage

class ReadStage:
    def __init__(self, pages, stage, emit, **kwargs):
        self.pages=pages
        self.periodic=PeriodicStage(stage,emit,unit='source_read_bytes_including_repeats',**kwargs)
        self.completed=0
    def __enter__(self):
        self.original=self.pages.read_at
        self.had_override='read_at' in self.pages.__dict__
        self.override=self.pages.__dict__.get('read_at')
        self.periodic.__enter__()
        def observed(offset,length):
            value=self.original(offset,length)
            self.completed+=len(value)
            self.periodic.advance(self.completed)
            return value
        self.pages.read_at=observed
        return self
    def __exit__(self,*error):
        if self.had_override:self.pages.read_at=self.override
        else:del self.pages.read_at
        return self.periodic.__exit__(*error)
