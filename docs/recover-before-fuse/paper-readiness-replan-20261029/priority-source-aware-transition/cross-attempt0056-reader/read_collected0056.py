"""Strict evidence reader for the one admitted cross-attempt0056 receipt.

Returns original five report values; never manufactures legacy receipts,
executes an oracle, or admits a full cohort/training manifest.
"""
import hashlib
import json
from pathlib import Path

RECEIPT_SHA = 'f00e0ee953f7effdeabd33d3ec57dcf1534a47f11f1523ef055ba265ec799d64'
COLLECTOR_SHA = '9bc06fe960e216b6a0a138cf683b2f66d7a1f38e5c4d62817e8d0df24a2db46f'
RELEASE_SHA = 'cdfd5c1d3e0ba739bf52972277b7a24016843788649e70e9720bd5d34a19e7b0'
ORDER = ('runtime_raw_cache203_context','structure','causal','fresh_state','action')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read_raw(record):
    path = Path(record['path']).absolute()
    require(not any(p.is_symlink() for p in (path,*path.parents)), 'symlink')
    raw = path.read_bytes()
    require(len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==record['sha256'], 'file identity')
    return raw

def read_json(record):
    return json.loads(read_raw(record))

def read0056(receipt_ref, context, read=read_json, raw=read_raw):
    require(receipt_ref['sha256']==RECEIPT_SHA, 'only admitted actual0056 receipt')
    receipt = read(receipt_ref)
    require(receipt['kind']=='teacher3407_0056_cross_attempt_five_scope_readback_v1', 'receipt kind')
    require(context['sequence']['sequence_id']==receipt['sequence_id']=='0056', 'sequence')
    require(receipt['original_source_task']==context['sequence']['source_task']=='832a23d19dec4ddab3aa07963e5f6b27', 'producer')
    require(receipt['archive']==context['archive'], 'archive')
    require(all(receipt['database'][k]==context['sequence']['database'][k] for k in ('bytes','sha256')), 'database')
    require(receipt['events']==context['sequence']['expected_events']==188, 'events')
    require(receipt['original_semantic_ATOL_RTOL']==[1e-8,1e-8], 'tolerances')
    require(receipt['all_five_numeric_checks_completed_and_read_back'] and receipt['original_scope_headers_unchanged'], 'five checks')
    require(receipt['cross_attempt_report_join'] and not receipt['target_trajectory_factor_joined'], 'explicit cross-attempt scope')
    require(not receipt['full46_teacher_admitted'] and not receipt['priority_training_admitted'], 'cohort scope')
    require(receipt['collector']['sha256']==COLLECTOR_SHA, 'collector')
    raw(receipt['collector'])
    completion, terminal = read(receipt['completion']), read(receipt['process_exit'])
    require(completion['release']['sha256']==RELEASE_SHA, 'release')
    read(completion['release'])
    require(terminal['exit_code']==0 and terminal['signal'] is None, 'terminal')
    require(completion['database']==receipt['database'] and completion['original_source_task']==receipt['original_source_task'], 'execution inputs')
    require(completion['sources']==context['sources'], 'frozen source identities')
    for record in completion['sources'].values():
        raw(record)
    require(completion['all_five_report_values_passed'] and completion['executed_scopes']==['fresh_state','action'], 'execution scopes')
    require(set(receipt['reused_original_reports'])==set(ORDER[:3]) and set(receipt['new_scope_reports'])==set(ORDER[3:]), 'report partition')
    require(completion['reused_original_reports']==receipt['reused_original_reports'], 'old report identities')
    for record in receipt['complete_attempt_files']:
        raw(record)
    reports = dict(receipt['reused_original_reports'],**receipt['new_scope_reports'])
    values = {name:read(reports[name]) for name in ORDER}
    for name in ORDER[3:]:
        require(completion['stages'][name]['report']==reports[name], 'new report identity')
    return values, reports
