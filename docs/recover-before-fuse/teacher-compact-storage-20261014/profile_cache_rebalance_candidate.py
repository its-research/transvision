from profile_cache_rebalance_indexed_candidate import run_profile as indexed
from profile_cache_rebalance_manytable_candidate import run_profile as manytable

def profile():
    return {'status':'completed','scope':'two synthetic SQLite layouts only; no real data or network latency',
      'layouts':{'indexed':indexed(),'manytable':manytable()},'aggregate_payload_cache_cap_bytes':128*1024**2,
      'scientific_acceptance':False,'original_member_retried':False,'real_retry_ready':False}
