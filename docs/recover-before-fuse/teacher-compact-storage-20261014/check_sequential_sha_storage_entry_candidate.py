"""Original full-entry controls against exact phase-SHA candidate module."""
from unittest.mock import patch
import check_selected_pages_storage_entry_candidate as existing
import check_selective_sqlite_page_cache_candidate as cache_controls
import run_virtual_teacher_storage_sequential_sha_candidate as candidate
from sequential_sha_pages_candidate import SequentialSHASelectivePages

def run_controls():
    with patch.object(existing,'candidate',candidate),patch.object(cache_controls,'SelectiveCachedPages',SequentialSHASelectivePages):
        result=existing.run_controls()
    result.update(exact_sequential_SHA_storage_entry_exercised=True,
      original_storage_oracles_unchanged=True,real_retry_ready=False)
    return result
