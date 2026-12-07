from profile_clustered_sha_manytable_candidate import run_profile as manytable
from profile_clustered_sha_delay_candidate import run_profile as delayed

def profile():
    return {'status':'completed','layouts':{'manytable':manytable(),'indexed_modeled_transfer':delayed()},
      'scientific_acceptance':False,'real_input_retried':False,'actual_network_measured':False,'real_retry_ready':False}
